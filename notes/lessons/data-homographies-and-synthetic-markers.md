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

### Refactor check
The three helpers (`render_marker`, `border_corners`, `paste_warped`) were moved into `src/data/synthetic.py`, with `HALF_PIXEL` turned into a `half_pixel=0.5` parameter. Rerunning script 01 still gave **0.20 px**, which shows the move changed nothing. A result of 0.74 px would have meant the 0.5 got lost on the way. Knowing what a bug looks like in the output is what makes a before/after rerun a real test.

## 6. The generator (`src/data/synthetic.py`)

### Random size: log-uniform
$$\text{side} = \exp\big(U(\ln s_{\min},\ \ln s_{\max})\big)$$

Every doubling of size gets the same share. Between 20 and 200 px:

| distribution | share under 40 px |
|---|---|
| uniform | $\frac{40-20}{200-20} \approx 11\%$ |
| log-uniform | $\frac{\ln 2}{\ln 10} \approx 30\%$ |

Small markers are the hard case, so we want plenty of them. It also matches the physics: apparent size $\propto 1/\text{distance}$, so halving the size is the same as doubling the distance.

### Random corners: square → rotate → jitter → move
1. Square centred at the origin, corners TL, TR, BR, BL.
2. **Rotate** by $\theta \sim U(-\pi, \pi)$:
$$R = \begin{bmatrix}\cos\theta & -\sin\theta\\ \sin\theta & \cos\theta\end{bmatrix},\qquad \text{corners} \leftarrow \text{square}\,R^\top$$
   After rotation, "TL" means the **marker's own** top-left, which can be anywhere in the image. This is correct, because OpenCV decodes the pattern and reports corners in the marker's own order too. In the preview image, the red dot (corner 0) points different ways, but it's always the same corner of the pattern.
3. **Jitter** each corner independently by up to $\pm 0.15\cdot\text{side}$. This is a cheap stand-in for perspective tilt: any convex quadrilateral is a homography of a square, so it's a pose some real camera could see. Above about 0.35, corners can cross and give a bow-tie shape, which no camera can produce.
4. **Move** to a random centre with one full side of margin. The farthest corner is at most $\approx 0.71\,s + 0.21\,s \approx 0.92\,s$ from the centre, so the marker always stays on the canvas.

### Placing several markers: circles + rejection sampling
- Overlap test uses **bounding circles**, not quadrilaterals. The radius is the farthest corner's distance from the centre $\times\ \frac{8}{6}$, because the quiet zone adds 1 cell per side (6 cells becomes 8).
- Two markers don't overlap if $\lVert c_1 - c_2\rVert \ge r_1 + r_2$. This is conservative, since it sometimes rejects spots that would have fit.
- **Rejection sampling:** pick a random pose, discard it if it overlaps, retry up to 50 times, and skip the marker if no spot is found.
- IDs are drawn with `replace=False`, so no duplicate IDs appear in one image.

### Render near the final size
`size_px` = `side` rounded up to whole cells (a multiple of 6). Warping a 200 px marker down to 20 px with bilinear sampling skips pixels and causes aliasing. Rendering close to the target size keeps the warp near 1:1, which gives soft, realistic edges.

### Seeds
`np.random.default_rng(0)` gives the same numbers every run. A different seed gives different numbers. No seed means a fresh seed from the operating system, so the run can't be repeated. **The seed alone doesn't define the dataset:** the code and its parameters (e.g. `max_jitter`) matter too. That's why the dataset's `meta` block records them.

## 7. Saving a dataset (`scripts/03_make_dataset.py`)
- 200 images × 6 markers, giving 1200 markers in `data/synthetic_v1/`. This folder is git-ignored, because generated data can always be recreated.
- **PNG, not JPEG:** JPEG is lossy and smears exactly the edges the corners are measured from.
- One `labels.json` holding `{"meta": {...}, "images": {filename: [{"corners", "id"}, ...]}}`. Corners are saved via `.tolist()`, because JSON can't hold NumPy arrays.

## 8. How big should a test set be?
Each marker is found or missed, like a coin flip, so a measured recall $p$ over $n$ markers has standard error
$$\text{se} = \sqrt{\frac{p(1-p)}{n}},\qquad \text{95\% range} \approx p \pm 2\,\text{se}$$

| markers $n$ | se ($p = 0.9$) | 95% range |
|---|---|---|
| 10 | 0.095 | ±19% |
| 100 | 0.030 | ±6% |
| 1000 | 0.0095 | ±2% |
| 1200 (all) | 0.0087 | ±1.7% |
| 360 (small only) | 0.016 | ±3.2% |

- The error shrinks with $\sqrt{n}$: 10× more data gives only about 3× tighter error bars.
- What matters is $n$ **per group you report**. If a fraction $f$ of markers falls in the group, you need $n_{\text{group}}/f$ in total (1000 small markers at $f = 0.2$ means 5000 overall).
- More data reduces **random** error, but not **bias**. A huge clean set just measures a misleadingly easy score more precisely.
- Go bigger when you split results into narrow groups, when comparing two close detectors, and for training data (where variety helps generalisation, which is a different reason).

## 9. Sim-to-real gap
99% on clean synthetic images is a best case, not a prediction. Real cameras add blur, noise, JPEG artefacts, uneven lighting and glare, lens distortion, and busy backgrounds with marker-like distractors. The plan to close the gap:
1. Get the pipeline working on clean data (failures here mean bugs, not hard images).
2. Add one difficulty at a time (blur, then noise, then lighting) and measure after each.
3. Check on a small real labelled set (even 50 photos) to see if the synthetic numbers mean anything.

## 10. Check questions
1. With the $H$ in section 2, where does the point (50, 100) map to?
2. Why do we compute labels from the chosen corners instead of running OpenCV on the synthetic image and using its output as the label?
3. If our labels were systematically 0.5 px off, which metrics would be affected and which wouldn't?
4. A model's error vectors are (+0.3, +0.3), (−0.3, +0.3), (−0.3, −0.3), (+0.3, −0.3) for TL, TR, BR, BL. What is its mean signed offset, and what kind of error is it?
5. With uniform sizes between 20 and 200 px, what share of markers would be under 40 px? Why is log-uniform better here?
6. You change `max_jitter` from 0.15 to 0.25 and keep `SEED = 0`. Is the dataset the same? What should be recorded alongside the seed?
7. You want recall on tiny markers to within ±2% and 1 in 5 markers is tiny. Roughly how many markers do you need in total?
