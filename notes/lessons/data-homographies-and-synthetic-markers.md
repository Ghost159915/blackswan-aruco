# Data, homographies and synthetic markers

## 1. Data sources
| Use | Source | Why |
|---|---|---|
| Training | **Synthetic**: markers composited onto real photos | unlimited, exact labels, controllable difficulty |
| Backgrounds | everyday photos (e.g. COCO val2017, ~5k images) | realistic clutter, including marker-like distractors |
| Testing | held-out synthetic; public real sets (e.g. DeepArUco++ Shadow-ArUco, **dictionary to verify**); own photos later | synthetic = controlled robustness curves; real = final verdict |

To check a dataset's dictionary, run OpenCV with `DICT_4X4_50` and see if markers decode. If not, it's still usable for detection-only evaluation.

## 2. Homography
**Intuition:** a flat plane seen by a camera from any angle maps to the image by a single $3\times3$ matrix. Fix where 4 corners go and every other point is determined.

$$
\begin{bmatrix}u\\v\\w\end{bmatrix} = H\begin{bmatrix}x\\y\\1\end{bmatrix},\qquad x' = \frac{u}{w},\quad y' = \frac{v}{w}
$$

- 9 entries, defined up to scale, so **8 DOF**
- each point correspondence gives 2 equations, so **4 points determine $H$** (`cv2.getPerspectiveTransform`)
- the division by $w$ creates perspective; if the bottom row is $(0,0,1)$ the map is affine (parallelograms only)

### Worked example
$$H = \begin{bmatrix}1&0&0\\0&1&0\\0.002&0&1\end{bmatrix} \Rightarrow w = 1 + 0.002x$$

| source | $w$ | image |
|---|---|---|
| (0, 0) | 1.0 | (0, 0) |
| (100, 0) | 1.2 | (83.3, 0) |
| (100, 100) | 1.2 | (83.3, 83.3) |
| (0, 100) | 1.0 | (0, 100) |

The right edge shrinks from 100 to 83.3: the square appears to turn away on the right.

## 3. Synthetic sample recipe
1. background photo → 640×480
2. random ID in 0-49 → `cv2.aruco.generateImageMarker`, add white quiet zone
3. choose 4 target corners (size, position, tilt)
4. $H$ = `getPerspectiveTransform(src, dst)` → `warpPerspective` + mask composite
5. **labels = the chosen corners** (exact)
6. photometric/geometric difficulty: blur, noise, lighting gradient, shadow, occlusion, JPEG

## 4. Pitfalls
1. **Corner convention:** OpenCV returns the outer corners of the black border, clockwise from the marker's own top-left. Labels must match exactly; verify by running OpenCV on synthetic images.
2. **Half-pixel offset:** pixel centres are at integer coordinates, so an $S$-pixel image spans $[-0.5,\ S-0.5]$. Wrong convention gives a systematic ~0.5 px corner bias.
3. **Aliasing / sim-to-real gap:** heavy downscaling with bilinear warp gives jagged edges that real optics never produce. Render near target size or pre-blur.

## 5. Experiment: does the half-pixel convention matter? (`scripts/01_homography_check.py`)
Setup: marker ID 7, 200 px + 40 px quiet zone, warped to a known quad on a 640×480 grey canvas, OpenCV with `CORNER_REFINE_SUBPIX`. Error = distance between our label and OpenCV's corner.

| run | `HALF_PIXEL` | mean error | pattern of error vectors |
|---|---|---|---|
| baseline | 0.5 | 0.20 px | all point **inwards** (~0.2 px shrink) |
| exp 1 | 0.0 | 0.74 px | all point **up-left** (~0.5 px shift) |

Prediction for exp 1 was 0.6-0.9 px; measured 0.74 px. Expected size: $\sqrt{0.5^2+0.5^2}\approx0.71$ px on top of the baseline.

### Reading error vectors, not just distances
For each corner compute the error vector $\mathbf{d} = \mathbf{p}_{\text{opencv}} - \mathbf{p}_{\text{label}} = (d_x, d_y)$ (image $y$ points **down**). The mean distance $\frac{1}{4}\sum\lVert\mathbf{d}_i\rVert$ hides the cause; the pattern of the four arrows reveals it:

| pattern | arrows | typical cause |
|---|---|---|
| shift | all parallel | coordinate convention / offset bug |
| resize | all towards or away from centre | inner vs outer border edge, scale bug |
| rotation | all circulating | corner ordering bug |

The mean signed offset $\bar{\mathbf{d}} = \frac{1}{N}\sum \mathbf{d}_i$ isolates a pure shift. A shift adds the same vector at every corner, so it survives averaging, while shrink/rotation patterns cancel out.

### Baseline is a bias, not noise
Even with the correct convention, OpenCV's corners sit ~0.2 px **inside** ours at all four corners. Likely cause (hypothesis): bilinear warping rounds the sharp corner, which pulls sub-pixel refinement inwards. Consequence: OpenCV has its own small systematic bias, so "agreement with OpenCV" is not the same as "agreement with ground truth". Evaluate against our labels.

## 6. Check questions
1. With the $H$ in section 2, where does the point (50, 100) map to?
2. Why do we compute labels from the chosen corners instead of running OpenCV on the synthetic image and using its output as the label?
3. If our labels were systematically 0.5 px off, which metrics would be affected and which wouldn't?
4. A model's error vectors are (+0.3, +0.3), (−0.3, +0.3), (−0.3, −0.3), (+0.3, −0.3) for TL, TR, BR, BL. What is its mean signed offset, and what kind of error is it?
