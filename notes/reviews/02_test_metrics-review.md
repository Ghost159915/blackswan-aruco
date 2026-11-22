# Review: scripts/02_test_metrics.py

11/22/2026, 1:46:04 PM · explained by Claude Opus 5.5

## Typing

| Time | Speed | Accuracy | Slips | Hints | Lines |
|---|---|---|---|---|---|
| 23m 28s | 26 WPM | 83% | 146 | 0 | 59 |

**Where you slipped**

| Line | You typed | Expected | Type |
|---|---|---|---|
| 2 | ` ` | `lib import Path` | Indentation |
| 4 | `u` | `y as np` | Names & spelling |
| 4 | `o` | `⏎` | Line breaks |
| 7 | `.)))` | `).parents[1]))` | Brackets |
| 7 | `t))` | `rents[1]))` | Names & spelling |
| 9 | `,` | ` src.evaluation.metrics import evaluate` | Names & spelling |
| 9 | `y` | `trics import evaluate` | Names & spelling |
| 12 | `e)` | `x, y, side):` | Names & spelling |
| 13 | `.])` | `, [x + side, y + side], [x, y + side]], …` | Punctuation & operators |
| 13 | `f)` | `.float64)` | Punctuation & operators |
| 16 | `e` | `ker(corners, marker_id, score=1.0):` | Names & spelling |
| 16 | `⏎    ` | `:` | Punctuation & operators |
| 17 | `i` | `urn {"corners": corners, "id": marker_id…` | Names & spelling |
| 17 | `L}` | `: corners, "id": marker_id, "score": sco…` | Punctuation & operators |
| 17 | `)}` | `_id, "score": score}` | Brackets |

**Where you slowed down**

- Line 35 (+24s): `return [check("45 of 50 precision", r["precision"], 0.9),`
- Line 71 (+16s): `return [check("shrink offset", r["mean_offset_px"], [0.0, 0.0]),`
- Line 31 (+13s): `labels = [marker(square((i % 10) * 50, (i // 10) * 50, 20), i) for i in range(50)]`

## What this code does
This is a self-check for `metrics.py`. Each test builds a tiny fake dataset where you already know the right answer, runs `evaluate` on it, and prints PASS or FAIL. When you run it, you'll know the scoring tool counts TP/FP/FN, aligns start corners, and measures corner error correctly. Then you can trust it when it scores the CNN and OpenCV later.

## How it fits together
`metrics.py` has three parts: corner error, matching, and the `evaluate` summary. This script tests all three through the one public function, `evaluate`. Every case is one you worked by hand earlier:
- the 45-of-50 quiz
- the TR-start marker from the `np.roll` check
- the duplicate prediction from the `match` one-liner
- the wrong-ID p3 case
- the shift/shrink blind spot from your Q2 answer

It replaces those long one-liners with something you can rerun any time you edit `metrics.py`. Next, the real detectors will produce lists in the same `marker` dict shape, and `evaluate` will score them.

One correction: count the `check` calls and you get 2+2+1+2+3+2+2 = **14**, so a clean run prints `14/14 checks passed`, not 13/13 as I said earlier.

## Walkthrough
**Lines 1-9**: Imports, plus the path fix. `Path(__file__).resolve()` is the absolute path of this script. `.parents[0]` is `scripts/` and `.parents[1]` is the project root. Putting the root at the front of `sys.path` lets `from src.evaluation.metrics import evaluate` work when you run `py scripts/02_test_metrics.py`. That matters because Python only adds the script's own folder (`scripts/`) to the search path automatically.

**Lines 12-13**: `square` builds a 4×2 array of corners in the order TL, TR, BR, BL. That's the clockwise order your metrics assume. `dtype=np.float64` makes every array the same type, so tests like `label + 0.5` or the 0.3 px shrink never mix ints and floats.

**Lines 16-17**: `marker` builds the dict that `match` and `evaluate` read, with the keys `"corners"`, `"id"` and `"score"`. Labels get `score=1.0` by default, which they don't use. It's still convenient to give predictions and labels the same shape.

**Lines 20-23**: `check` is the PASS/FAIL printer.
- `np.allclose(..., atol=1e-3)` compares within a tolerance, because 0.7071 is never exactly √0.5.
- `equal_nan=True` lets an expected `nan` match a returned `nan`. Normally `nan != nan`.
- It works the same on a scalar, on `[0.5, 0.5]`, and on `[1, 1, 0]`.
- It returns a bool, which `main` later adds up.

**Lines 26-27**: `counts` pulls `[tp, fp, fn]` out of the result dict as a list, so one `check` can compare all three counts at once.

**Lines 30-36**: The 45-of-50 test.
- `(i % 10) * 50, (i // 10) * 50` lays out 50 markers on a grid with 10 columns and 5 rows, spaced 50 px apart. With side 20 the match gate is 10 px, so neighbouring markers can't claim each other.
- `hits` reuses the exact corners and IDs of the first 45 labels.
- `ghosts` sit far away at x ≥ 1000, so they match nothing.
- The result is 45 TP, 5 FP and 5 FN, which gives precision 45/50 and recall 45/50.
- `evaluate` takes a **list of images**, and each image is a `(preds, labels)` tuple. Here there's one image.

**Lines 39-44**: The wrong start corner test.
- `np.roll(label, -1, axis=0)` relists the same square starting at TR.
- At candidate level, `evaluate` aligns the start corner first, so the error is 0.
- At final level it doesn't align. Each corner is compared with its neighbour, so each one is 100 px off.

That difference is deliberate. At final level the decoded ID defines which corner is "first", so getting it wrong is a real error.

**Lines 47-50**: The duplicate test. Two ID-3 predictions sit on one label. The 0.9 prediction goes first and claims the label, and the 0.8 one finds `free` empty. Expected: `[1, 1, 0]`.

**Lines 53-57**: The wrong ID test. The position is perfect, but the ID is 5 instead of 3.
- Candidate level ignores IDs, so the result is 1 TP.
- Final level refuses the pair, so the prediction is an FP and the label is an FN.

**Lines 60-65**: The shift test. `label + 0.5` broadcasts the scalar onto all 8 coordinates.
- The mean signed offset is (0.5, 0.5).
- The size is unchanged, so the perimeter ratio is 1.
- Each corner's error is √(0.5² + 0.5²) ≈ 0.7071.

**Lines 68-72**: The shrink test. `square(0.3, 0.3, 99.4)` moves every corner 0.3 px inwards along both axes. The four offset vectors point in four different directions and cancel, so the mean offset is (0, 0) even though every corner is wrong. The perimeter ratio, 99.4/100 = 0.994, is the metric that catches it.

**Lines 75-78**: The no predictions test. TP + FP = 0, so precision is 0/0 and `safe_ratio` returns `nan`. Recall is 0/1 = 0.

**Lines 81-88**: Running everything.
- Each test returns a list of bools. `+` concatenates the lists. The outer parentheses let the expression span two lines.
- `sum` counts the `True` values and `len` counts all checks.
- The `__main__` guard
