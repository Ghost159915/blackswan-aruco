# Running and diagnosing the OpenCV baseline

## 1. What a baseline is
One **fixed** detector, with **fixed** settings, on one **fixed** dataset, and its numbers written down. Every later method is added as a **new row** and compared against it. The baseline itself never changes.

Three different activities, kept apart:
1. **Measure** the baseline (one run, numbers frozen).
2. **Diagnose** it: *why* are markers missed? Experiments that explain the number without changing it.
3. **Improve** on it: a new method, reported as a new row.

Trap: tuning OpenCV until it scores 100% on these exact images = **overfitting to the test set**. The baseline would stop being honest.

## 2. The frozen baseline
OpenCV ArUco, `DICT_4X4_50`, default parameters + `CORNER_REFINE_SUBPIX`, on `data/synthetic_v1` (seed 0, 200 images, 1200 markers), final level.

| precision | recall | median err | p95 err | median err / side | mean offset | perimeter ratio |
|---|---|---|---|---|---|---|
| 1.000 | **0.963** (1156 / 1200) | 0.25 px | 0.64 px | 0.006 | (0.001, 0.000) px | 0.992 |

Standard error of recall:
$$SE = \sqrt{\frac{p(1-p)}{n}} = \sqrt{\frac{0.963 \cdot 0.037}{1200}} \approx 0.005$$
so the true recall is about 95.2–97.4%.

- No false positives: no misread ids at all.
- No systematic shift. The perimeter ratio of 0.992 hints at a slight inward shrink (a lead, not chased yet).

## 3. Stratifying: recall per bin
One overall number hides *where* failures happen. Put every **label** into a bin by some property and compute recall per bin:
$$\text{recall}_{\text{bin}} = \frac{\text{found in bin}}{\text{labels in bin}}$$
Always print **n** next to every bin. A bin of 15 has $SE \approx 0.13$ and can't support a conclusion.
"± 0.000" when a bin has no misses does **not** mean certainty. **Rule of three:** 0 misses in $n$ means the true miss rate is likely below $3/n$.

| property | bin | n | recall |
|---|---|---|---|
| side (px) | 0–40 / 40–80 / 80+ | 612 / 381 / 207 | 0.964 / 0.966 / 0.957 |
| edge distance (px) | 5–10 / 10–20 / 20+ | 18 / 69 / 1113 | 0.28 / 0.75 / 0.987 |
| edge / side | 0.17–0.33 / 0.33–0.5 / 0.5+ | 39 / 95 / 1066 | 0.44 / 0.77 / **1.000** |

- **Size alone doesn't matter.** The bins differ by less than 1 SE.
- **Distance to the frame matters.** All 44 misses have their nearest corner less than half a side from the image edge.
- Relative distance (edge / side) splits more cleanly than pixels, so the effect **scales with marker size**.

## 4. Confounding and how we broke it
Near-edge markers are also the most rotated and jittered (that's how a corner gets close to the frame). So "edge" and "tilt" were **confounded**.

**Controlled experiment:** pad every image with 100 px of the same grey (128), detect, then subtract the pad from the corners. The marker pixels and tilt stay identical; only the distance to the frame changes.

| run | recall | 0.17–0.33 | 0.33–0.5 |
|---|---|---|---|
| pad 0 | 0.963 | 0.44 | 0.77 |
| pad 100 | **1.000** | 1.00 | 1.00 |

All 44 came back, and corner error didn't change (0.2524 vs 0.2525 px). **The cause is the image frame, not tilt.**

The 3 px `minDistanceToBorder` rule was also ruled out, because no marker came within 5 px of the edge.

## 5. Which stage fails: candidate vs final
OpenCV runs in two stages:
1. **Candidates:** threshold, contours, convex 4-sided shapes.
2. **Decoding:** warp the inside to a square, read the bits, look up the id.

Rejected candidates are the third return value of `detectMarkers`. Scoring them at candidate level (id ignored, `score = 0` so real detections match first) separates the two stages:

| level | recall | misses |
|---|---|---|
| candidate | 0.981 | 23 never became candidates |
| final | 0.963 | +21 were candidates but failed decoding |

Sanity check: the candidate-level p95 error only rose from 0.64 to 0.67 px, so junk quads were **not** matched to labels. (Rejected quads skip subpixel refinement, so they're slightly rougher.)

Lead, not conclusion: near the edge, small markers mostly fail at the **candidate** stage and larger ones at **decoding**. The counts are small.

## 6. Looking at misses
`outputs/misses/`: one enlarged crop per final miss.
- green = label, red = rejected candidate, yellow = accepted detection
- dark blue = outside the image, so the frame is visible
- `INTER_NEAREST` upscaling keeps pixels sharp. Drawn points use $(x + 0.5)\cdot s$ (half-pixel convention) so outlines aren't shifted.

Example `00154_id41_edge8_side19`: a clean marker with a full quiet zone and no red quad, so the candidate stage failed. It is **not** "too small": the same marker is found with padding, and small markers away from the edge are always found.

## 7. Bug found along the way
Size counts were 612 / 381 / 207, but log-uniform sampling predicts about 360 / 360 / 480. Cause: `find_free_spot` redraws the **size** on every collision, and big markers collide more, so they get swapped for small ones. Fix in v2: keep the size and only redraw the position. **v1 stays untouched** so this baseline stays reproducible.

## 8. Known limitation (open)
OpenCV loses markers within about half a side length of the image frame. Padding the image fixes it on synthetic data. The mechanism (which internal step reacts to the frame) is still unknown. This is the place to compare our own detector against OpenCV.

## 9. Code
`scripts/04_run_baseline.py`
| piece | job |
|---|---|
| `PAD`, `KEEP_REJECTED` | 0 / False = the frozen baseline; change them only for diagnosis |
| `detect_padded` | grey pad, detect, shift corners back by `pad` |
| `label_records` | per-label `side`, `edge`, `edge_rel`, `found` |
| `recall_by_bin` | n, recall ± SE, misses per bin |
| `save_miss_crops`, `draw_miss`, `to_crop` | crops of every miss |

`src/detectors/opencv_aruco.py` gained `keep_rejected`: rejected quads are returned with `id = -1` and `score = 0.0`.

## 10. Check questions
1. Why print n next to every bin's recall?
2. Near-edge recall was low. Why couldn't we blame the edge straight away, and what experiment settled it?
3. How does candidate-level scoring tell you which stage of OpenCV failed?
4. Why give rejected candidates score 0 rather than 1?
5. Why is tuning OpenCV until it hits 100% on v1 a bad idea?
