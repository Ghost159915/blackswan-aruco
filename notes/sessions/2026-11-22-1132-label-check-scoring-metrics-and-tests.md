# Label check, scoring metrics and tests

*11/22/2026, 11:32:34 AM · 17 messages · summarized by Claude Opus 5.5*

## What we did
Ran `scripts/01_homography_check.py`: our corner labels match OpenCV to 0.20 px mean. Setting `HALF_PIXEL = 0.0` raised the error to 0.74 px, with all errors pointing the same way (a shift). Covered detector evaluation theory, then built `src/evaluation/metrics.py` and tested it with `scripts/02_test_metrics.py`, where 13/13 checks pass. Git turned out to be installed but missing from PATH.

## Files
- `scripts/01_homography_check.py`: warps marker 7 with a known homography, runs OpenCV and prints per-corner error. It now uses a `HALF_PIXEL` constant for `lo`/`hi`, which should be set back to 0.5.
- `src/evaluation/metrics.py`: pure NumPy functions.
  - `as_corners` (casts to float64 and checks the (4,2) shape)
  - `corner_error`, `align_start_corner` (tries `np.roll` with r = 0..3)
  - `signed_offset`, `perimeter`, `side_length`
  - `nearest_free_label`, `match(preds, labels, check_id=False)`, which returns `(pairs, unmatched_preds, unmatched_labels)`
  - `safe_ratio`, `percentile` (both return nan when empty)
  - `evaluate` with level `"final"` or `"candidate"`
- `scripts/02_test_metrics.py`: 7 hand-worked tests (45_of_50, wrong_start_corner, duplicate, wrong_id, shift, shrink, no_predictions) using `check` (`np.allclose`, `equal_nan=True`). A `sys.path` line lets `from src...` imports work.
- Lesson notes: "Data, homographies and synthetic markers" (arrow patterns) and "Evaluating a marker detector" (theory plus "how it's built").

## Decisions
- **Marker format:** dict with `corners` (4×2, clockwise from TL), `id` (-1 if not decoded) and `score` (OpenCV always gets 1.0).
- **Loose matching:** a prediction matches if its centre is within half the label's side. Greedy by score, one-to-one. Strict matching would double-count sloppy detections and hide their errors from the stats (survivorship bias).
- **Two levels:**
  - Candidate: position only, corner error is the minimum over 4 rotations of the corner order.
  - Final: ID must match.
- **Corner error instead of IoU:** IoU saturates (40 px marker 1 px off gives 0.95; 200 px marker 4 px off gives 0.96). We report median and 95th percentile, normalised error, signed offset and perimeter ratio.
- **Pooled counts:** TP/FP/FN are added up over all images before dividing, not averaged per image.
- **Folder name:** `src/evaluation/`, not `eval/`, to avoid clashing with the built-in `eval`.

## Concepts
- **Precision** = TP/(TP+FP). **Recall** = TP/(TP+FN).
- **Error arrows** (opencv − label):
  - All parallel means a shift.
  - All pointing inwards or outwards means a resize.
  - Going round the marker means a rotation.
- **Average arrow** catches shifts but cancels to (0, 0) for a shrink. The perimeter ratio catches shrinks.
- **Baseline 0.2 px** is a consistent inward bias, not random noise. The likely cause (warp rounding off the corners) is unproven.
- **Detector comparison:** the CNN gives a precision-recall curve, OpenCV gives a single point on it.

## Typing
6 reviews at 20–32 WPM, 80–88% accuracy (ignoring a tiny 4-slip run at 37%), with no hints used. Speed improved across the three `metrics.py` passes: 30 → 32 → 32 WPM.
- **Names & spelling** is by far the biggest slip type: 76 in the test script, 79 in script 01. Practise NumPy and identifier names: `np.allclose`, `align_start_corner`, `unmatched_labels`.
- **Brackets** come second (up to 25), from nested lists and dicts in the test data.
- **Indentation** spikes appear in script 01 (11) and `metrics.py` (8).

## Open questions
- **Git:** run the PATH command adding `C:\Program Files\Git\cmd`, then fully restart VS Code and confirm `git --version`.
- **Unanswered question:** how many images does the first test set need (recall measured on 10 markers vs 1000)?
- **Reading arrows:** the student mistook a shrink for a rotation. Judge each arrow relative to its own corner's position.
- Confirm `HALF_PIXEL` is back at 0.5.

## Next step
1. Finish git: `git config` name and email, `git init`, `.gitignore` covering `BlackswanSpace/`, `outputs/` and `data/`, a first commit, then connect GitHub.
2. Answer the test-set-size question.
3. Turn script 01 into a synthetic generator (random ID, size, position, tilt) that saves images and labels.
4. Wrap OpenCV to output the dict format.
5. Run `evaluate` to get OpenCV's baseline.
