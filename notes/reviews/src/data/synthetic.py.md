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

---

## 2026-11-24 12:43 · Fixed size bias in find_free_spot

_Changes (+2 / −1 lines) · explained by Claude Sonnet 5.5_

### What changed
`find_free_spot` now draws the marker's size once, before the retry loop, and only redraws the position when a spot collides. Before, every retry also drew a new size, so big markers that collided were quietly replaced by smaller ones. That is why v1 had 612/381/207 markers instead of about 360/360/480. A marker that can't find a spot in 50 tries is now skipped instead of shrinking.

### Walkthrough of the changes

**Lines 65-66**
The new comment and the `sample_side` call moved up from inside the loop. Each call to `find_free_spot` now means "place one marker of this size somewhere." The size is decided first, and the loop only searches positions.

This removes the selection bias mentioned in the first review's note on `find_free_spot`. A large marker has a big footprint (`footprint_radius`, lines 49-52), so it collides more often. Under the old code, a collision threw away the whole draw, size included. A small marker collides rarely, so its draw usually survived. Each draw was fair, but the filter wasn't, so the survivors skewed small. Now a collision discards only the position, and the size stays at whatever was drawn.

**Line 67**
The `for` loop is unchanged, but the removed line `side = sample_side(...)` used to be its first statement. Inside the loop, `side` is now a constant, and only `random_corners(rng, side, ...)` on line 68 varies. The rest of the function (the `overlaps` check, returning `(side, corners)`, returning `None` after `max_tries`) is untouched. `make_image` needed no changes, because it still gets `(side, corners)` or `None`.

Two consequences:
- **Large markers can still be under-represented.** The bias is gone from the retry, but not from the failure case. A big marker on a crowded canvas can use all 50 tries and return `None`, and `make_image` then skips it (line 80). So the share of large markers can still fall below the sampler's target, though it should be closer than v1.
- **The same seed no longer reproduces v1.** The first try of every marker draws the same random numbers as before. After a collision, though, the old code drew a new size and the new code doesn't, so the random stream diverges. Images with collisions will differ, and those are the ones that matter. Treat `synthetic_v2` as a new dataset, not a patched v1.

### How it fits now
`make_image` still calls `find_free_spot` once per marker ID, but the sizes it places now follow the log-uniform sampler much more closely, with losses only when a marker truly can't fit. That makes the next step meaningful: point the dataset script at `synthetic_v2` and count the small, medium and large markers to see how close it gets to 30/30/40.

### Check yourself
1. Why does keeping the size fixed during retries stop the bias, even though the position search still rejects large markers more often than small ones?
2. Even with this fix, the placed size mix could still miss the 30/30/40 target. Which line causes that, and which sizes would you expect to lose out?

---

## 2026-11-24 12:59 · Sizes drawn up front, placed largest first

_Changes (+8 / −8 lines) · explained by Claude Sonnet 5.5_

### What changed
Sizes are now drawn for the whole image before any marker is placed, sorted from largest to smallest, and placed in that order. `find_free_spot` no longer draws a size. It receives one and returns only the corners. The reason is that the previous fix removed the redraw bias but left a second filter. When placement order was random, a large marker often arrived after small ones had taken its narrow centre band and ran out of tries. That left only 265 of the 480 expected large markers in v2 (981 markers in total, with a 37/36/27 split instead of 30/30/40).

### Walkthrough of the changes

**Lines 64-69: `find_free_spot`**
The signature is now `(rng, side, placed, canvas_w, canvas_h, max_tries=50)`. `side` is an input, and `min_px` and `max_px` are gone because the function no longer samples anything. The comment and `sample_side` call from the last entry were removed, since the size is decided by the caller.

The function now has one job: find a position for a marker of a given size. It returns `corners` on success and `None` after `max_tries` failures. Before, it returned `(side, corners)`, but `side` is already known to the caller, so returning it would be redundant. The search loop and the `overlaps` check are the same as before.

**Lines 75-77: drawing IDs and sizes up front**
`ids` is the same ID draw as in the first version, now pulled out of the `for` statement into a variable. `sides` is new: it draws `n_markers` sizes from `sample_side` using a generator expression, and `sorted(..., reverse=True)` puts them in descending order. `sorted` accepts any iterable and always returns a list, so the generator is fine here.

Drawing every size first and only then ordering them keeps the size distribution exactly what the sampler produces. Only the order changes, so no size is favoured or dropped by the draw itself.

Placing the biggest first works because a large marker has a big footprint (`footprint_radius`) and a small range of valid centres (`random_corners` keeps the centre at least a full side from each edge). That makes it the hardest to fit. On an empty canvas it essentially always fits. Small markers have small footprints and a wide range of centres, so they can usually fill the leftover space. This is a standard greedy heuristic for packing: do the most constrained item first.

**Lines 78-81: the loop**
`zip(ids, sides)` pairs the first ID with the biggest size, the second ID with the second biggest, and so on. Because the IDs come from a random draw without replacement, the pairing between ID and size is still arbitrary, and a marker's ID says nothing about its size.

`corners = find_free_spot(...)` replaces the old `spot = ...` plus the `side, corners = spot` unpacking, which is why that line was deleted. The `is None` test now checks `corners` directly, and the `continue` still skips a marker that can't be placed. The `placed` list passed in is rebuilt from `labels` on each call, as before.

The rest of `make_image` (render, warp, paste, label) is unchanged, because it already used `side` and `corners` as plain variables.

### How it fits now
`make_image` now works in two phases. It first decides what to place: IDs and sizes, with sizes sorted descending. Then it decides where, one marker at a time, each time looking for a free spot among the already placed ones. Skips can still happen when large markers share a band that is too narrow for two of them. Next, rerun `03_make_dataset.py` to see how much of the 30/30/40 split this recovers, then decide whether the remaining loss is a generator bug or just a limit of a 640×480 canvas.

### Check yourself
1. Why does sorting the sizes before placement leave the size distribution unchanged but still reduce the number of skipped large markers? What would be different if you had sorted the IDs instead?
2. Even with largest-first placement, two markers near side 200 can't both fit on this canvas. Which line sets how much room a large marker's centre has, and what would you expect to happen to the size split if the canvas were bigger?
