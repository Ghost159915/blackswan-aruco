# Code review: src/detectors/opencv_aruco.py

_Kept by Ghost. Each time you finish typing changes to this file, a new entry is added at the bottom._

## 2026-11-22 15:31 · OpenCV ArUco detector wrapped in our format

_First review · explained by Claude Opus 5.5_

### What this code does
This file wraps OpenCV's ArUco detector so its output matches the format `evaluate` expects. That format is a list of dicts, each with `corners` (a 4×2 float64 array), `id` (an int) and `score` (a float). It takes a greyscale image and returns one dict per decoded marker, or an empty list if nothing is found. The `__main__` block runs it on the first image of `synthetic_v1`, so you can check it by eye against `labels.json`.

### How it fits together
The previous step, `scripts/03_make_dataset.py`, wrote 200 PNGs and a `labels.json` whose corners go clockwise from each marker's own top-left. This wrapper produces predictions in that same shape, type and corner order, so the matching and metrics code can compare them directly. Next comes a script that loops over the dataset, calls `OpenCVDetector().detect` on each image, and passes predictions and labels to `evaluate` to get the first baseline numbers. Later the CNN gets its own class with the same `detect(image) -> list[dict]` method. Swapping detectors is then a one-line change, and nothing downstream needs to move.

### Walkthrough
**Lines 1-2**
These import OpenCV (`cv2`), which includes the `aruco` module, and NumPy for the array reshape and type conversion.

**Lines 5-11**
The constructor runs once and builds everything that doesn't change between images:
- **The dictionary.** `DICT_4X4_50` is the set of valid 4×4-bit codes, IDs 0-49. It must match the dictionary the generator drew from, or the bit patterns won't decode.
- **The parameters.** `DetectorParameters()` holds the default thresholds.
- **Sub-pixel refinement.** If `subpix` is set, `CORNER_REFINE_SUBPIX` is switched on. After finding a rough quad, OpenCV then nudges each corner using the image gradients nearby, which gives fractional-pixel accuracy.

The finished `ArucoDetector` is stored on `self`, so `detect` can reuse it for all 200 images. Making `subpix` a flag lets you later run the same dataset twice and measure how much the refinement actually buys you.

**Lines 13-16**
`detectMarkers` returns `(corners, ids, rejected)`. `rejected` holds quads that looked square but didn't decode, and we throw it away with `_`.

The important line is the `None` check. When nothing is found, `ids` is `None`, not an empty array. Without the check, `ids.flatten()` on line 18 would raise an `AttributeError`. Returning `[]` means "no predictions," which `evaluate` already handles: every label in that image becomes a false negative.

**Lines 17-23**
This loop converts each detection into our format:
- **Pairing up.** `corners` is a tuple of N arrays, each shaped (1, 4, 2). `ids` is (N, 1). `ids.flatten()` turns it into a flat length-N array, so `zip` pairs each quad with a scalar ID.
- **Shape and type.** `reshape(4, 2)` drops the leading 1. `astype(np.float64)` matches the label type, so float32 rounding (about 1e-7 relative) can't creep into sub-pixel error measurements.
- **Plain int.** `int(marker_id)` turns the NumPy `int32` into a plain Python int. Comparisons and JSON dumps then behave as expected.
- **No corner reordering.** OpenCV already lists corners clockwise from the marker's own top-left, the same convention as the generator.
- **Constant score.** `score` is always 1.0 because OpenCV gives a yes/no decision, not a confidence. That makes OpenCV a single point on the precision-recall plot. It also means score-sorted matching falls back to list order.

**Lines 26-29**
This is a smoke test that only runs when the file is executed directly, not when it's imported:
- **Greyscale input.** It loads image `00000.png` in greyscale. That's what ArUco works on internally, so it avoids a colour conversion.
- **Readable output.** It prints each ID with its corners rounded to 0.1 px, so you can compare by eye against `labels.json`.
- **What to look for.** Matching IDs and corners within a fraction of a pixel, in the same order, mean the wrapper is correct. If the corners match but start at a different one, you have an order bug.

### Check yourself
1. If you passed a colour (BGR) image instead of greyscale, would `detect` still work? What would change, if anything, about speed or results?
2. Suppose `labels.json` listed corners starting from the top-left of the *image* rather than the marker's own top-left. For which markers would the final-level corner error look large, even though OpenCV was exactly right?
3. Since every score is 1.0, what would happen to the precision-recall "curve" if you tried to sweep a score threshold from 0 to 1? What would you need from OpenCV to get a real curve?

---

## 2026-11-22 16:51 · Kept rejected candidates for a stage diagnosis

_Changes (+14 / −9 lines) · explained by Claude Opus 5.5_

### What changed
The wrapper can now also return the quads OpenCV found but couldn't decode, behind a new `keep_rejected` flag that is off by default. You added it because the padding run showed that markers near the frame get lost, but not at which stage. Scoring these rejected quads at `level="candidate"` tells you whether those markers failed in the decode stage or never became candidates. With the flag off, the output is the same as before. With it on, each image also returns extra dicts with `id = -1` and `score = 0.0`.

### Walkthrough of the changes
**Line 6**
`keep_rejected=False` joins `subpix` as a constructor flag. Defaulting to `False` keeps every existing caller, including the `__main__` smoke test, working unchanged. Only the diagnostic script opts in. This is the same pattern as `subpix`: one class, with behaviour switches that you set once per experiment.

**Line 12**
The flag is stored on `self` because `detect` needs it later. The other settings were used up building `self.detector`, but this one controls post-processing, which OpenCV knows nothing about.

**Line 15**
The third return value now has a name instead of `_`. `rejected` has the same layout as `corners`: a tuple of (1, 4, 2) float32 arrays, one per quad that passed the candidate filters but failed the bit lookup.

**Lines 16-22**
The `if ids is None: return []` early exit is gone. The decoded-marker loop is now nested under `if ids is not None:`. This restructure matters. The old early return would have skipped the rejected quads in any image where nothing decoded, and an image full of near-edge failures is exactly the case you want to see. The loop body is unchanged from the first version.

**Lines 23-27**
When the flag is on, each rejected quad goes through the same reshape and float64 conversion as before, with two differences:

- **`id = -1`.** It is a sentinel, a value that can never be a real ID because `DICT_4X4_50` only has 0-49. At candidate level `evaluate` ignores IDs anyway, but `-1` also keeps these quads from matching anything if someone scores this output at `final` level by mistake.
- **`score = 0.0`.** Greedy matching takes predictions from highest score down. So every decoded marker (score 1.0) claims its label first, and a rejected quad can only match a label that nothing decoded. Without this ordering, a junk quad sitting near a real marker could take that label and push the correct detection into the false positives.

Two caveats affect how you read the results:

- **Rejected quads are not sub-pixel refined.** OpenCV only refines markers that decoded. Expect their corner error to be coarser, so a modest rise in `err_p95_px` is normal. Several pixels would suggest junk matches.
- **The starting corner isn't fixed.** A candidate's corners are clockwise, but which corner comes first is only settled during decoding, when the rotation is read from the bits. If your candidate-level scoring compares corners in order, a correctly found quad can still show a large error.

### How it fits now
`detect` now returns two tiers of predictions: decoded markers at score 1.0, then, optionally, undecoded candidates at score 0.0. This lets one wrapper serve both the normal baseline and the stage diagnosis. If candidate recall in the near-edge `edge_rel` bins jumps to about 100%, the next step is to look into the decode stage (warping and bit sampling). If it stays near 96%, look at thresholding and contour filtering.

### Check yourself
1. Suppose you had kept the early `return []` and just added the rejected loop after the decoded loop. Which images would silently lose their candidates, and in which direction would that bias candidate recall?
2. If rejected quads were given `score = 1.0` instead of `0.0`, describe a concrete case where final recall would stay the same but the candidate-level error stats or match counts would change.
