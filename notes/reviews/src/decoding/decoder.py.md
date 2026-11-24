# Code review: src/decoding/decoder.py

_Kept by Ghost. Each time you finish typing changes to this file, a new entry is added at the bottom._

## 2026-11-24 13:50 · Reference bit patterns for the ArUco 4×4 dictionary

_First review · explained by Claude Opus 5.5_

### What this code does
This file builds the "known patterns" table the decoder will compare markers against. It asks OpenCV for each of the 50 markers in `DICT_4X4_50`, pulls out the 4×4 grid of inner bits, and stores every pattern in all four rotations. The result is one boolean array of shape `(50, 4, 4, 4)`: id × rotation × row × column. It's the first piece of step 1 (the decoder), and it doesn't need a network.

### How it fits together
In the plan, the network will eventually produce four corners per marker, and plain code reads the marker from those corners. Reading means: warp the quad to a flat 6×6 grid with a homography, threshold the inner 4×4 cells into bits, then find the closest entry in this `reference` table. Because the table already holds every rotation, the comparison is one array operation. The best match gives three things at once:
- the **id**
- the **rotation**, which tells you which detected corner is the marker's real top-left
- the **number of mismatched bits**, which serves as a confidence score

The next steps are the warp-and-read function, then the oracle test using true corners from the v2 labels. After that comes the noise test, which shows how accurate the network's corners need to be.

### Walkthrough
**Lines 1-4**
These are the imports and one constant. `CELLS = 6` describes the marker's layout as a grid: 4 data cells across plus one black border cell on each side. Naming it makes the meaning of "6" explicit in both places it matters: the image size and the border slicing.

**Lines 7-13**
`dictionary_bits` loops over ids 0-49 and calls `cv2.aruco.generateImageMarker(dictionary, marker_id, CELLS)`, which renders the marker as a square image `CELLS` pixels wide. At exactly 6 px, each pixel is one cell, so there's no resampling or averaging and the pixels *are* the bits. The image is `uint8` with values 0 (black) or 255 (white).
- `image[1:-1, 1:-1]` drops the first and last row and column, which removes the border and leaves a 4×4 array.
- `> 127` turns it into booleans, with white = True.

Stacking the 50 results with `np.array` gives shape `(50, 4, 4)` and dtype `bool`.

Two details to keep in mind:
- `n_ids=50` is hard-coded to match `DICT_4X4_50`. A different dictionary would need a different count.
- `generateImageMarker` is the OpenCV ≥ 4.7 name. Older versions call it `drawMarker`.

**Lines 16-18**
`all_rotations` takes the `(n_ids, 4, 4)` array and makes four rotated copies with `np.rot90(bits, k, axes=(1, 2))` for k = 0, 1, 2, 3.
- The `axes=(1, 2)` argument is the important part. Axis 0 is the id, so you rotate only the two grid axes. If you rotated axes 0 and 1, you'd scramble ids with rows.
- `np.rot90` turns from the first axis toward the second, which is counterclockwise as the grid prints. So `reference[i, k]` is marker `i` turned k quarter turns counterclockwise.
- `np.stack(..., axis=1)` inserts the rotation as a new axis 1, giving `(n_ids, 4, 4, 4)`. Putting rotation next to id means "best match over everything" becomes a search over the first two axes.

**Lines 21-26**
This block only runs when you execute the file directly, not when another module imports `all_rotations`. It loads the predefined dictionary, builds the table, and prints its shape plus marker 0's unrotated grid. `.astype(int)` is just for readable 0/1 output instead of `True/False`. This is a cheap sanity check: compare the printed grid to a picture of marker 0 before trusting the table.

### Check yourself
1. If `CELLS` were changed to 60, what would `image[1:-1, 1:-1]` return, and why would the table then be wrong even though the code still runs?
2. You read 16 bits from a warped marker as a `(4, 4)` boolean array `observed`. What shape does `(reference != observed).sum(axis=(2, 3))` have, and what do the row and column of its smallest value tell you?
3. Suppose some marker's pattern looked identical after a quarter turn. What would go wrong when you use the best-matching rotation to decide which detected corner is the marker's top-left?

---

## 2026-11-24 14:11 · Added unwarp to flatten a tilted marker

_Changes (+22 / −0 lines) · explained by Claude Opus 5.5_

### What changed
The file can now take a marker in a photo and flatten it into a straight, upright square. That's the step right before reading its bits. The new `unwarp` function uses a homography to map the marker's 4 corners onto a 48×48 square, 8 pixels per cell. The test at the bottom now also loads the first v2 image, flattens its first marker using the perfect corners from `labels.json`, and saves an enlarged copy to `outputs/unwarped.png` so you can check it by eye.

### Walkthrough of the changes
**Line 1**
`import json` is for reading `labels.json` in the test block. Only the test needs it. `unwarp` itself doesn't touch files.

**Line 7**
`CELL_PX = 8` sets how many pixels each cell gets in the flat square. With `CELLS = 6`, the square is 48×48. This is a trade-off:
- Each cell needs a few pixels, so that later we can read the middle of the cell and skip its blurry edges.
- More pixels than the marker really has in the photo doesn't add information. A 20 px marker stretched to 48 px is just the same detail spread out.

It's a named constant, and also a default argument on line 24, so you can try other values later without editing the function.

**Line 25**
`size = CELLS * cell_px` is the width of the flat square: 6 cells × 8 px = 48.

**Lines 26-28**
These lines build the 4 target corners: where we want the marker's corners to land in the flat picture.

The **half-pixel rule** works like this. OpenCV treats a pixel's *centre* as sitting on whole numbers, so pixel 0 covers the strip from −0.5 to +0.5. The outer edge of a 48-pixel-wide picture is therefore at −0.5 on one side and 47.5 (`size - 0.5`) on the other, not at 0 and 48. The labels from the generator use the same rule for the marker's outer border (that's what the comment about `border_corners` refers to). Because both sides use the same rule, the marker's black border lands exactly on the edge of the flat picture. If they didn't match, you'd get a thin slice of grey background on one side, or a bit of the border cut off on the other.

The order of `flat` matters: top-left, top-right, bottom-right, bottom-left. That's clockwise on screen, because y grows downward in images. It has to match the order of the corners in the labels, which start at the marker's own top-left. This is why the question at the end of the conversation (what if the labels started at top-right?) matters.

**Line 29**
`cv2.getPerspectiveTransform(src, dst)` takes exactly 4 point pairs and returns `H`, a 3×3 **homography** matrix. A homography is the maths for "the same flat surface seen from a different angle". It can tilt, shrink, stretch and add perspective, and it always keeps straight lines straight. Four point pairs are exactly enough to pin it down.

`np.asarray(..., dtype=np.float32)` is needed for two reasons. The corners come out of JSON as plain Python lists. OpenCV also insists on a float32 array of shape (4, 2) here and raises an error for anything else.

**Line 30**
`cv2.warpPerspective` builds the flat picture. For each of the 48×48 output pixels, it works *backwards* through `H`: "which point in the photo lands here?" It then samples the photo at that point. That point usually falls between pixels, so `INTER_LINEAR` blends the 4 nearest photo pixels, weighted by distance. This is **bilinear interpolation**.

Working backwards guarantees every output pixel gets exactly one value. Pushing photo pixels forward would leave holes.

The output is a 48×48 grayscale image. Grayscale is enough, because reading bits only needs brightness.

**Lines 40-42**
These lines load the labels and pick the first image.
- `images` is a dict mapping file name to that image's list of markers.
- `next(iter(images.items()))` takes the first entry without building a full list. Python dicts keep the order they were written in, so this is always the same image.
- `labels[0]` is the first marker in that image.

**Line 43**
`IMREAD_GRAYSCALE` loads the image as a single-channel picture, which matches what `unwarp` expects. Note that `imread` doesn't raise an error on a bad path. It returns `None`, and the crash then happens later inside `unwarp`. If you ever see an odd error there, check the path first.

**Line 44**
This flattens the marker using its **true** corners. It's the first small version of the oracle test from the plan: if the picture looks wrong even with perfect corners, the bug is in `unwarp`, not in any future network.

**Lines 45-48**
These lines enlarge the picture 6× (48 → 288 px) so it's easy to look at, then save it.
- `INTER_NEAREST` copies each pixel into a 6×6 block instead of blending neighbours. You see exactly what the reader will see, with no extra smoothing.
- `cv2.imwrite` also fails quietly: it returns `False` if the `outputs/` folder doesn't exist. Both paths are relative, so run the script from the repo root.

### How it fits now
The file now covers two of the three parts of reading a marker:
- the answer key (`all_rotations(dictionary_bits(...))`)
- the flattening step (`unwarp`)

What's missing is the step in between: cutting the 48×48 square into the 6×6 grid, deciding black or white for each inner cell, and comparing those 16 bits against `reference` in all 4 rotations to get the id and how many bits disagree. After that comes the full oracle test over every marker in v2, then the noise test.

### Check yourself
1. Suppose the label corners marked the inner 4×4 data area instead of the outer black border. What would `outputs/unwarped.png` look like, and why would cutting it into 6 cells then give wrong bits?
2. A marker that's only 20 px wide in the photo still comes out 48 px wide. Where do the extra pixels come from, and why doesn't that make the reading more accurate?

---

## 2026-11-24 14:18 · Added read_cells to turn cells into bits

_Changes (+17 / −0 lines) · explained by Claude Opus 5.5_

### What changed
The file can now read a flattened marker. The new `read_cells` function cuts the 48×48 flat square into a 6×6 grid and decides black or white for each cell. That's the "cut into a grid and threshold" step that the last entry listed as missing. The test block now prints the 6×6 grid read from the first v2 marker next to that marker's 4×4 answer key, so you can check by eye that the inner part matches.

### Walkthrough of the changes
**Line 35**
This line splits the picture into cells without any loop. A 48×48 array is stored row by row. `reshape(6, 8, 6, 8)` splits each long side into "which cell" × "which pixel inside that cell":
- axis 0: cell row (0-5)
- axis 1: pixel row inside that cell (0-7)
- axis 2: cell column (0-5)
- axis 3: pixel column inside that cell (0-7)

So `tiles[2, :, 4, :]` is the 8×8 block of pixels for the cell in row 2, column 4. This works because 48 = 6 × 8 exactly. `read_cells` must get the same `cell_px` that `unwarp` used, or the reshape fails.

`.astype(np.float32)` changes the pixels from whole numbers 0-255 into decimals, so the averaging and the halfway point below are done in plain floating-point maths.

**Lines 36-37**
These lines keep only the middle of each cell. With `cell_px = 8`, `margin = 2`, so the slice `2:6` keeps pixel rows and columns 2, 3, 4 and 5. That's a 4×4 patch in the centre of each 8×8 cell.

Why throw away the edges? Where a black cell meets a white cell, the bilinear blending in `unwarp` mixes the two, so edge pixels come out grey. A small corner error from the network would also shift cell edges slightly. The middle of a cell is the part most likely to be purely that cell's colour. Using `cell_px // 4` instead of a fixed `2` keeps the same proportion if you change `cell_px`.

The slice is applied to axes 1 and 3 (pixels inside a cell). Axes 0 and 2 keep `:`, so every cell is kept.

**Line 38**
`mean(axis=(1, 3))` averages the 16 middle pixels of each cell. This removes the two pixel axes and leaves one brightness number per cell, shape `(6, 6)`. Averaging also smooths out single noisy pixels.

**Lines 40-41**
This is the black-or-white decision. The cut-off isn't a fixed number like 127. It sits halfway between this marker's darkest cell and its brightest cell. This is called an **adaptive threshold**, because it adapts to each marker.

The reason is lighting. A marker in shadow might have "black" at 30 and "white" at 90. A fixed 127 would call every cell black. With the halfway rule, the cut-off for that marker becomes 60, which still separates the two.

This rule assumes the marker has both black and white cells. The border guarantees black cells. The data bits supply the white ones.

The function returns a `(6, 6)` boolean grid with white = True, which matches how the answer key stores bits.

**Lines 61-65**
This is the check in the test block.
- `read_cells(flat)` reads the marker that was just flattened using its true corners.
- It prints the full 6×6 grid. The outer ring should be all 0s, because the border is black.
- It prints `reference[id, 0]`, the answer key for that id with no rotation.

You use rotation 0 because the label corners start at the marker's own top-left, so the flat picture is already upright. If everything is right, the inner 4×4 of the first grid (`cells[1:-1, 1:-1]`) is identical to the second grid. For now you compare them by eye. The code doesn't do the comparison yet.

### How it fits now
The file now does three of the four reading steps in a row:
1. build the answer key (`all_rotations`)
2. flatten the marker (`unwarp`)
3. turn cells into bits (`read_cells`)

The missing step is the matching: take `cells[1:-1, 1:-1]`, compare it against all of `reference` (every id, all 4 rotations), and count mismatched bits. The best match gives the id, the rotation and a confidence score. After that, you can loop the whole chain over every marker in v2 as the full oracle test.

### Check yourself
1. Suppose a marker's data bits were all black, so all 36 cells come out dark. What would the halfway threshold do in that case, and why is it a good thing that real markers in the dictionary never look like that?
2. If the label corners started at the marker's top-right instead of its top-left, the inner 4×4 you read would no longer match `reference[id, 0]`. Which `reference[id, k]` would it match instead, and what does that tell you about how the matching step can discover a marker's rotation?

---

## 2026-11-24 14:24 · Added match_bits to turn 16 bits into an id

_Changes (+10 / −0 lines) · explained by Claude Opus 5.5_

### What changed
The reader can now do the last step of job 3. The new `match_bits` function compares the 16 inner bits against every pattern in the answer key, every id in every turn, and picks the closest one. In the last entry you checked the 6×6 grid against `reference[id, 0]` by eye. Now the code does the comparison itself and prints the id, the number of quarter turns and how many bits disagreed. For the first v2 marker it should print `best match: id 12, 0 quarter turns, 0 wrong bits`.

### Walkthrough of the changes
**Lines 44-46**
`match_bits` takes `bits`, a `(4, 4)` grid, and `reference`, the `(50, 4, 4, 4)` answer key.

`reference != bits` compares the two even though their shapes differ. This is **broadcasting**. NumPy lines shapes up from the right, so the `(4, 4)` grid matches the last two axes of `reference`. It is then reused for every id and every turn. You get no loop and no copies, just one `(50, 4, 4, 4)` grid of True/False, where True means "this bit differs".

`.sum(axis=(2, 3))` adds up each 4×4 grid. True counts as 1 and False as 0, so each sum is the number of bits that differ. That count is the **Hamming distance**, or "wrong bits". Summing away the two grid axes leaves `wrong` with shape `(50, 4)`: one row per id, one column per turn. Reading `wrong[12, 0]` means "how many bits differ from marker 12 the normal way up".

**Line 47**
This line finds the smallest number in that 50 × 4 table. It takes two calls:
- `np.argmin(wrong)` treats the table as one long list of 200 numbers and returns the *position* of the smallest one, for example `48`.
- `np.unravel_index(48, (50, 4))` turns that position back into a row and column: `(12, 0)`. Row = id, column = turns.

If two entries tie for smallest, `argmin` returns the first one in the long list. That means the lower id wins, or the lower turn count within the same id. The function doesn't flag ties. It just picks one. This connects to the question at the end of the conversation: a tie means the reader can't really tell the two markers apart.

`turns` says which stored version matched: the answer key's pattern turned `turns` quarter turns. Because rotation 0 is the marker upright, a non-zero value tells you the marker was seen turned in the photo, or that the corners started from a different corner.

**Line 48**
The function returns three values: the id, the turns, and the wrong-bit count of the winner. That count is the confidence signal. 0 means a perfect match, and larger numbers mean the reading is less trustworthy.

The `int(...)` calls turn NumPy's own integer type into plain Python ints. Printing would work either way. Plain ints matter later, when you write results to JSON. The `json` module refuses NumPy integers.

**Lines 74-75**
`cells[1:-1, 1:-1]` drops the outer ring of the 6×6 grid, which is the black border. That leaves the 16 data bits, the same "drop the first and last row and column" trick that `dictionary_bits` uses on line 15. Those bits go into `match_bits`, and the result is printed.

This replaces the by-eye check from the last entry with an automatic one. The two prints above it still show the grids, so you can see why it matched.

### How it fits now
The file now has the full reading chain:
1. answer key (`all_rotations`)
2. flatten (`unwarp`)
3. cells to bits (`read_cells`)
4. bits to id (`match_bits`)

So far it runs on one marker with perfect corners. The next step is to loop it over every marker in v2 and count how many come back with the right id and 0 wrong bits: the full oracle test. After that comes the noise test, which moves the corners slightly to see when the wrong-bit count starts climbing.

### Check yourself
1. `match_bits` always returns *some* id, even if you feed it bits read from a patch of plain wall. How could you use the returned wrong-bit count to decide "this isn't a marker at all", and what makes choosing that cut-off tricky?
2. Suppose the label corners started at the marker's top-right, so the flat picture came out turned. Would the id still come out correct? Which of the three returned values would change, and why?

---

## 2026-11-24 14:49 · Added a reject cut-off to match_bits

_Changes (+11 / −3 lines) · explained by Claude Opus 5.5_

### What changed
`closest_distances` showed that the two closest markers in DICT_4X4_50 are only **d = 4** bits apart. That means a reading can only be safely corrected by (4 − 1) // 2 = **1** wrong bit. Before this change, `match_bits` always returned the nearest id, even if it was 7 bits off. A blurry patch or a bit of wall could still come back as some marker. Now the function returns `None` when the best match has more than `max_wrong` wrong bits. The test block also flips bits on purpose to show both cases: 1 flip still decodes, 2 flips get rejected.

### Walkthrough of the changes
**Line 57**
`max_wrong=1` is a new parameter, so the cut-off isn't buried inside the function. The default comes from (d − 1) // 2. If you set it to 0, the function only accepts perfect matches. That's stricter, but it gives up on markers with one misread cell. Because it's a parameter, you can later try both values on the same data and compare.

**Line 61**
The wrong-bit count of the winner now goes into its own variable, `n_wrong`, because it's used twice: once in the check and once in the return. `int(...)` turns it into a plain Python int, as before.

**Lines 62-64**
This is the reject rule from the conversation: if there are more wrong bits than you can safely fix, say "not a marker" instead of guessing. Here's why 1 wrong bit is safe and 2 isn't:
- **1 wrong bit:** the reading is 1 bit from the right marker and at least 4 − 1 = 3 bits from every other pattern. The right marker always wins, with no tie possible. The tie problem from the previous entry, where `argmin` silently picks the lower id, can't happen at 1 wrong bit.
- **2 wrong bits:** another marker can also be exactly 2 bits away, so `argmin` could return the wrong one. Rejecting it is the honest answer.

This follows the trade-off from earlier: a missed marker costs a little recall, while a wrong id is a confident false positive.

The return type has changed: the function now returns either a tuple or `None`. Any code that calls it has to check for `None` before unpacking.

**Line 79**
Trailing spaces removed from the blank line. No change in behaviour.

**Lines 96-97**
The inner 16 bits get their own name, `bits`, because they're used three times below. The result is now printed as a whole instead of unpacked into `marker_id, turns, wrong`. That's the "check for `None`" point from above: unpacking `None` would crash with a `TypeError`.

**Lines 99-104**
This is a small test with a known answer. Instead of waiting for a bad image, you damage good bits on purpose.
- `bits.copy()` matters. `bits` is a slice of `cells`, so it shares memory with it, like a window onto the same data. Without `.copy()`, flipping `noisy` would also change `cells`.
- `~` flips a NumPy boolean: True becomes False and False becomes True. This works because `noisy[0, 0]` is a NumPy `bool_`. On a plain Python `True`, `~True` is `-2`, because Python treats it as an integer.
- The second flip happens on top of the first, so line 104 tests 2 wrong bits in total, not 1.

The 2-flip result is `None` for *any* marker, not just marker 12. The true marker is now 2 bits away. Every other pattern started at least 4 bits from the true one, so it's at least 4 − 2 = 2 bits from the noisy reading. Nothing comes within 1 bit, so the reading gets rejected.

### How it fits now
The reading chain (answer key → flatten → cells to bits → bits to id) can now say "I don't know" instead of always naming an id. That's what keeps precision high once it runs on real detections. The `d = 4` in the comment and the `max_wrong=1` default are written in by hand. They could be worked out from `closest_distances` instead, if you ever switch dictionaries. The full test came next in `scripts/05_decode_oracle.py`, which loops the chain over every marker in v2 using the label corners.

### Check yourself
1. If you set `max_wrong=0`, which markers would you start losing, and what would you gain in return?
2. About 5% of random 16-bit patterns would pass the current cut-off. Why does raising `max_wrong` to 2 increase that share by a lot, and what else goes wrong at 2?
