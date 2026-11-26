# Why the image frame breaks OpenCV (what we know so far)

**Status: open.** We have a solid *observation* and several things *ruled out*, but the *mechanism* is not proven. This page separates the three on purpose. In the final report, only claim what's in sections 1–3.

## 1. The observation
Frozen baseline: OpenCV default + `CORNER_REFINE_SUBPIX`, `synthetic_v1` (200 images, 1200 markers). Recall 0.963 (44 misses).

We define the relative edge distance as
$$\text{edge\_rel} = \frac{\text{distance from the nearest label corner to the image frame (px)}}{\text{marker side (px)}}$$

| edge_rel | n | recall |
|---|---|---|
| 0.17–0.33 | 39 | 0.44 |
| 0.33–0.5 | 95 | 0.77 |
| 0.5+ | 1066 | **1.000** |

- **All 44 misses** have edge_rel < 0.5.
- **0 misses in 1066** further away. By the rule of three, the true miss rate there is likely below $3/1066 \approx 0.3\%$.
- edge_rel separates the misses more cleanly than distance in px. The zone of risk seems to **scale with marker size**. For example, `00088_id15` was missed **51 px** from the frame, but its side is 193 px.

## 2. What the padding experiment showed
We padded every image with 100 px of the same grey (128) on all sides, ran the detector, and shifted the corners back.

| run | recall | corner error (median) |
|---|---|---|
| pad 0 | 0.963 | 0.2524 px |
| pad 100 | **1.000** | 0.2525 px |

The marker pixels, their tilt and their size were **identical** in both runs, and all 44 misses came back. So the misses are caused by **where the marker sits in the image**, not by how it looks.

## 3. What we've ruled out, and why

| suspect | why it's out |
|---|---|
| **Tilt / perspective alone** | Padding kept the tilt identical and recovered everything. |
| **`minDistanceToBorder` (3 px)** | No label corner came within 5 px of the frame. |
| **A clipped white quiet zone** | Grey padding can't add back missing *white* pixels, yet it fixed every miss. |
| **"Too small"** | Small markers away from the frame are always found. The same small marker is found once padded (e.g. `00154_id41`, side 19 px). |
| **Subpixel refinement dragging corners off** | That would leave an accepted detection that matches no label, i.e. a false positive. Precision is 1.000, so there were none. Also, 23 misses never even became candidates, which happens before refinement. |

## 4. A gap in our own experiment
Padding changed **two things at once**:
1. the distance from each marker to the frame
2. the image size: $640 \times 480 \to 840 \times 680$

Some OpenCV parameters are relative to image size, for example
$$P_{\min} = \texttt{minMarkerPerimeterRate} \cdot \max(W,H) = 0.03 \cdot 640 = 19.2 \;\to\; 0.03 \cdot 840 = 25.2 \text{ px}$$
That one would make padding **worse**, not better, so it can't explain the result. But we haven't checked every size-relative parameter. The claim "the frame is the cause" needs one more control (E1 below).

## 5. The puzzle: theory says there should be no difference
Here's the default pipeline as we understand it (from the OpenCV 4.7+ docs):

1. **Adaptive threshold** with windows $k \in \{3, 13, 23\}$. OpenCV computes the local mean with `BORDER_REPLICATE`: outside the image, it repeats the edge pixels. Our frame pixels are plain background grey 128. Replicating them gives 128, which is **exactly what our padding added**. So the thresholded image should be **identical** inside the original area, with or without padding. Also, the window reaches at most $\lfloor 23/2 \rfloor = 11$ px, but we have misses 20–51 px from the frame.
2. **Contours** (`findContours`) treat the outside as 0. The background thresholds to 0 too, so again there should be no difference.
3. **Polygon fit and decoding** only look at the contour and the pixels inside the quad. Neither sees the frame.

**Prediction from theory:** padding changes nothing. **Measurement:** padding fixes 44 markers.

When theory and measurement disagree, one of our assumptions is wrong. The most likely candidates:
- **Version.** The venv has **opencv-python 5.1**, while our pipeline description comes from the 4.7+ docs. Defaults or internal steps may have changed.
- **A step we haven't identified** that depends on image size, absolute position, or a region that grows with marker size. That would fit edge_rel separating the misses better than px.
- **Two mechanisms, not one.** 23 misses failed at the candidate stage and 21 at decoding. Small near-frame markers mostly fail as candidates, larger ones at decoding. The counts are small, so this is only a lead.

## 6. Experiments that would settle it (cheapest first)

| # | experiment | what each outcome means |
|---|---|---|
| E0 | Print every field of `cv2.aruco.DetectorParameters()` in our installed version and look for anything border-, image-size- or pyramid-related. | Finds version differences in 2 minutes. |
| E1 | **One-sided pad.** Pad only the side *away* from each missed marker (size changes, distance stays the same), then only the *near* side. | Far-side pad fixes it → image size. Near-side pad fixes it → frame distance. |
| E2 | **Stage diff.** Run each stage ourselves on padded vs unpadded images: `adaptiveThreshold` with the same k and C, then `findContours`, then `approxPolyDP`. Crop around each miss and find the **first stage whose output differs**. | Locates the mechanism directly. Section 5 predicts no difference at stage 1. |
| E3 | For the 21 decode failures: corner error of the rejected quad, and the bits read vs the true bits. | Big corner error → bad quad geometry (a contour problem). Small error but wrong bits → the sampling or decoding step. |

## 7. Why this matters for the project
- **Real cameras crop markers all the time:** markers entering the view, or a robot driving past a marker. If OpenCV is unreliable within about half a side of the frame, that's a real limitation, and a fair place for a CNN to be compared.
- **Our CNN will have its own frame effect.** Conv layers use **zero padding**, so pixels near the frame see artificial black, and a black border is exactly what an ArUco marker looks like. We must report our detector in the **same edge_rel bins**, not just overall.
- **What to write in the report now:**
  - "On synthetic data, OpenCV misses markers whose nearest corner is within about 0.5 side lengths of the image frame (recall 0.44–0.77 vs 1.000 elsewhere)."
  - "Padding the image recovers all of them."
  - "The mechanism is under investigation."

  Nothing stronger until E1/E2 are done.

## 8. Check questions
1. Padding changed two things at once. Which two, and which experiment separates them?
2. Why can't a clipped white quiet zone explain the misses, given the padding result?
3. Why does precision = 1.000 rule out "subpixel refinement dragged the corners away"?
4. Adaptive thresholding uses `BORDER_REPLICATE`. Why does that predict identical thresholded images with and without grey padding on our data?
5. Our CNN's convolutions use zero padding. Why might it also struggle near the frame, and how will we check?
