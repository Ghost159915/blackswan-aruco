# ArUco markers and the OpenCV detection pipeline

## 1. The marker
A 4x4 ArUco marker is a $6 \times 6$ grid of cells:
- outer ring: always black (the **border**)
- inner $4 \times 4$: 16 data bits
- surrounded by a **white quiet zone**, needed so the border stands out from the background

The **dictionary** `DICT_4X4_50` contains 50 bit patterns chosen to be far apart in Hamming distance, including under rotation. This gives:
1. **Error correction**: a few misread bits still map to the nearest valid code
2. **Orientation**: only one of the 4 rotations matches, so the corner order is consistent (needed for pose)

### Why decoding is such a strong false-positive filter
There are $2^{16} = 65{,}536$ possible bit patterns but only $50 \times 4 = 200$ valid ones (including rotations):
$$P(\text{random pattern is valid}) \approx \frac{200}{65536} \approx 0.3\%$$
(before error correction, which raises it somewhat).
OpenCV **drops** candidates that fail decoding. They are never output (available only as `rejectedImgPoints`).

**Consequence for evaluation:** a detection-only network has no such filter. Compare fairly at two levels:
- **candidate level**: network detections vs OpenCV candidates (accepted + rejected)
- **final level**: network + decoding vs full OpenCV

## 2. OpenCV pipeline (`cv2.aruco.ArucoDetector`, OpenCV ≥ 4.7)

### Step 1: grayscale

### Step 2: adaptive threshold at several window sizes
$$\text{dark}(x,y) \iff I(x,y) < \mu_{k \times k}(x,y) - C$$
Defaults: $k \in \{3, 13, 23\}$ (`adaptiveThreshWinSizeMin=3`, `Max=23`, `Step=10`), $C = 7$ (`adaptiveThreshConstant`).

**Worked example (shadow):** sunlit black ≈ 40, white ≈ 200; shadowed black ≈ 15, white ≈ 70.
- Global threshold at 100: shadowed white (70) becomes "dark", the border merges with the bits, and the shape is lost.
- Adaptive, $13\times13$ window in the shadow: $\mu \approx (15+70)/2 = 42.5$, threshold $= 35.5$. Black 15 → dark ✓, white 70 → light ✓.

**Why several windows:** a $3 \times 3$ window fully inside a black cell has $\mu \approx I$, so $I < I - 7$ is false and the pixel is labelled *light*. Large black areas go hollow. Different window sizes suit different marker scales; each extra one costs compute.

### Step 3: contours + perimeter filter
$$P_{\min} = \texttt{minMarkerPerimeterRate} \cdot \max(W, H) = 0.03 \cdot 640 = 19.2\text{ px}$$
(side ≈ 5 px for a 640×480 image; in practice decoding fails well before this).

### Step 4: polygon approximation
`approxPolyDP` with $\varepsilon = 0.03 \cdot \text{perimeter}$. Keep **convex, 4-vertex** polygons not too close to the image border (3 px) and with corners not too close together. Merge near-duplicates (inner and outer edges of the border).

### Step 5: unwarp and decode
- Homography $H \in \mathbb{R}^{3\times3}$, defined up to scale, so **8 DOF**:
$$\begin{bmatrix}u \\ v \\ w\end{bmatrix} = H \begin{bmatrix}x \\ y \\ 1\end{bmatrix}, \quad (x', y') = (u/w,\ v/w)$$
  Each corner correspondence gives 2 equations, so **4 corners determine $H$ exactly**.
- Warp to $6 \times 4 = 24$ px square (`perspectiveRemovePixelPerCell=4`), Otsu threshold
- Sample cell centres, ignoring 13% margin (`perspectiveRemoveIgnoredMarginPerCell=0.13`)
- Border check: ≤ 35% wrong border bits (`maxErroneousBitsInBorderRate=0.35`)
- Dictionary lookup with error correction (`errorCorrectionRate=0.6`)
- No match → rejected

### Step 6 (optional): corner refinement
`CORNER_REFINE_NONE / SUBPIX / CONTOUR / APRILTAG`

## 3. Failure modes
The whole pipeline depends on **one closed, clean quadrilateral contour of the black border** after thresholding. That makes it all-or-nothing:

| Condition | What breaks |
|---|---|
| Occlusion of border (finger, cable) | contour not closed → no candidate at all |
| Specular highlight across border | same |
| Motion / defocus blur | border merges with inner black bits → not a quad |
| Small marker | too few px per cell → bits misread → decode rejects |
| Steep perspective | cells compressed → bits misread |
| Strong shadow edge across marker | threshold splits the marker |

**Where a CNN could help:** it uses overall appearance rather than one closed curve, so it may tolerate partial borders, blur and odd lighting. **What it costs:** no built-in decoding filter (more false positives) and speed that depends on network size.

## 4. Check questions
1. A thin white scratch crosses one side of a marker's black border. Which OpenCV step fails, and what does the detector output?
2. Why does adaptive thresholding handle a shadow that global thresholding can't? Give one case where adaptive thresholding *also* misbehaves.
3. Why is comparing a detection-only CNN with full OpenCV detection on precision unfair, and how can the comparison be made fair?
