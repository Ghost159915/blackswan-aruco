# Code review: src/data/synthetic.py

_Kept by Ghost. Each time you finish typing changes to this file, a new entry is added at the bottom._

## 2026-11-22 14:59 · Placing several markers on one synthetic image

_First review · explained by Claude Opus 5.5_

### What this code does
This session turns `synthetic.py` from "generate one random pose" into "generate a whole labelled image." `make_image` takes a random generator and an ArUco dictionary and returns a grey 640×480 canvas with up to `n_markers` non-overlapping, rotated, tilted markers, plus a list of labels, each with the 4 true corners and the marker ID. The `__main__` block draws those labels back onto the image and saves a preview so you can check by eye that the labels line up with the pixels. This is the first output of the generator you can actually look at.

### How it fits together
The top half of the file holds the pieces from earlier steps. `render_marker`, `border_corners` and `paste_warped` came out of script 01 in the refactor, and `sample_side` and `random_corners` came from the random-pose step. This session adds the layer that combines them. It uses the same render, homography and paste pipeline that script 01 checked to 0.20 px, now repeated per marker at random poses.

Next comes a script that calls `make_image` N times, saves the images and writes one labels JSON. Then you wrap OpenCV's detector to output the same `{"corners", "id"}` format and run `evaluate` for the baseline recall numbers. The label format chosen here is the contract that later code depends on.

### Walkthrough

**Line 4**
`CELLS = 6` names the marker's size in grid cells: a 4×4 data grid plus one black border cell on each side. It replaces a magic number that would otherwise show up in three places: the footprint scaling, rounding sizes to whole cells, and the quiet-zone width. If you ever switch to a 5×5 dictionary, this is the one line to change, along with the hard-coded `50` on line 76.

**Lines 49-52: `footprint_radius`**
This returns the radius of a circle around a marker, including its white quiet zone. `corners.mean(axis=0)` averages the 4 rows of the (4, 2) array to get the centre as a (2,) point. `corners - centre` broadcasts that point across all 4 rows. `np.linalg.norm(..., axis=1)` gives each corner's distance from the centre, and `.max()` takes the farthest one. Multiplying by `(CELLS + 2) / CELLS` = 8/6 accounts for the quiet zone, which adds one cell on each side. For a tilted quad this scaling is approximate, since a homography doesn't scale outward exactly evenly. The circle is already generous, though, so it errs on the safe side.

**Lines 55-61: `overlaps`**
This is a circle-vs-circle test. Two circles are disjoint exactly when the distance between their centres is at least the sum of their radii, so `gap < radius + footprint_radius(other)` means "touching or overlapping." It's a conservative stand-in for a true polygon intersection test. It never lets two markers touch, but it sometimes rejects placements that would have fit. That costs a retry, not correctness. The loop returns `True` at the first collision, so it only checks every placed marker when the spot is free.

**Lines 64-70: `find_free_spot`**
This is rejection sampling: propose a random size and pose, keep it if it fits, otherwise try again, giving up after `max_tries`. Returning `None` instead of raising an error lets the caller decide what "full" means. One side effect matters for your statistics: the size is re-drawn on every try. On a crowded canvas, big markers get rejected more often than small ones, so the sizes you actually get lean smaller than the log-uniform distribution you sample from. With 6 markers on 640×480 the effect is mild. If you later crank `n_markers` up, check the size histogram of the placed markers, not just the sampler.

**Lines 73-79: `make_image` setup**
`np.full((canvas_h, canvas_w), 128, dtype=np.uint8)` makes a mid-grey single-channel image. NumPy shapes are (rows, cols), so height comes first. `rng.choice(50, size=n_markers, replace=False)` draws distinct IDs from 0-49, matching `DICT_4X4_50`, so no ID appears twice in an image. Line 77 rebuilds the list of placed corner arrays from `labels` each time. That way `labels` stays the single source of truth for what's on the canvas. The `continue` skips a marker if no spot was found, which is why you can end up with fewer than you asked for.

**Lines 80-87: render and paste one marker**
`size_px = CELLS * max(2, ceil(side / CELLS))` rounds the target side up to a whole number of cells, so every bit is an integer number of pixels and the edges are crisp, with a floor of 12 px. `quiet_px = size_px // CELLS` makes the quiet zone exactly one cell. The labels still say `side`, not `size_px`, and that's not a problem. The homography on line 85 maps the rendered patch's outer border corners (`border_corners`, with its half-pixel offset) onto the exact float `corners`, so the warp absorbs the small rounding difference. Rendering near the final size just keeps the scale factor close to 1, which avoids the aliasing you'd get from shrinking a large render 10×. `getPerspectiveTransform` requires `float32`, hence the `.astype`. `int(marker_id)` converts NumPy's `int64` to a plain Python `int`. OpenCV wants that, and so will `json.dump` later.

**Lines 91-102: preview**
The seed is fixed, so the preview is the same every run. The image is converted to 3-channel BGR so coloured outlines can be drawn on it. OpenCV colours are (B, G, R), so `(0, 255, 0)` is green and `(0, 0, 255)` is red. `polylines` needs `int32` points, and `True` closes the shape back to the first corner. The filled circle (`-1` thickness) marks `pts[0]`, the marker's own TL, so you can check visually that corner order follows the marker's rotation, not the image axes. Two practical notes:
- `cv2.imwrite` uses a relative path and returns `False` without raising an error if `outputs/` doesn't exist. Run from the project root.
- `random_corners` keeps the black marker inside the canvas, but the white quiet zone (about 1.23·side from the centre at worst) can get clipped at an edge. That's harmless for now, but worth knowing if a marker near the border looks odd.

### Check yourself
1. Labels store the sampled `corners`, but the patch is rendered at `size_px`, which can be several pixels bigger than `side`. Why doesn't that mismatch make the labels wrong?
2. If you asked for `n_markers=30` on the same canvas, how would you expect the size distribution of the *placed* markers to differ from what `sample_side` produces, and why?
3. The overlap test can reject two markers that wouldn't actually touch. Why is that acceptable here, when a test that *missed* a real overlap would not be?
