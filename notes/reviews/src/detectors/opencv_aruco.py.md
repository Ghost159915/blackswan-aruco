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
