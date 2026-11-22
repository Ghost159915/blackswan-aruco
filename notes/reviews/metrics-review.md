# Review: src/evaluation/metrics.py

11/22/2026, 1:19:46 PM · explained by Claude Opus 5.5

## Typing

| Time | Speed | Accuracy | Slips | Hints | Lines |
|---|---|---|---|---|---|
| 10m 39s | 30 WPM | 80% | 69 | 0 | 95 |

**Where you slipped**

| Line | You typed | Expected | Type |
|---|---|---|---|
| 80 | `p)` | `ttom):` | Names & spelling |
| 81 | `p` | `ttom if bottom > 0 else float("nan")` | Names & spelling |
| 81 | `u` | `if bottom > 0 else float("nan")` | Names & spelling |
| 81 | `p` | `ottom > 0 else float("nan")` | Names & spelling |
| 84 | `;)` | `ues, q):` | Names & spelling |
| 84 | `⏎    ` | `:` | Punctuation & operators |
| 85 | `a` | `oat(np.percentile(values, q)) if values …` | Names & spelling |
| 85 | `m))` | `q)) if values else float("nan")` | Names & spelling |
| 88 | `g)` | `vel="final"):` | Names & spelling |
| 88 | `o")` | `inal"):` | Names & spelling |
| 90 | `r")` | `e", "final"):` | Names & spelling |
| 91 | `b")` | `vel must be 'candidate' or 'final', got …` | Names & spelling |
| 91 | ` ")` | `final', got {level!r}")` | Names & spelling |
| 91 | `l}")` | `!r}")` | Punctuation & operators |
| 91 | `e}")` | `r}")` | Names & spelling |

**Where you slowed down**

- Line 110 (+45s): `"level": level,`
- Line 94 (+13s): `errors, norm_errors, offsets, ratios = [], [], [], []`
- Line 115 (+9s): `"recall": safe_ratio(tp, tp + fn),`

## What this code does
This is the complete scoring tool for the project. You give it a list of images, each with a detector's predictions and the true labels. It returns one dictionary that answers three separate questions: did it find the markers (recall), did it invent any (precision), and how accurate were the corners on the ones it found (median and 95th-percentile error, plus shift and shrink checks). Every comparison between OpenCV and your CNN will go through `evaluate`, so a bug here would quietly corrupt every result after it.

## How it fits together
You built this in three passes: geometry helpers (lines 1-47), greedy matching (50-77), and now the summary (80-121). `evaluate` is the only function the rest of the project needs to call. It uses `match` to split predictions into TP/FP/FN (the "classifier" side from your side question). Then it uses the geometry helpers to grade the matched pairs (the "regressor" side). The input format is the shared one: each marker is a dict with `corners`, `id` and `score`.

Next comes `scripts/02_test_metrics.py`, which feeds hand-built cases with known answers into `evaluate` and prints PASS or FAIL for each. After that, `opencv_baseline.py` will produce predictions in exactly the shape `evaluate` expects.

## Walkthrough
**Lines 1-8** `as_corners` is the single gatekeeper. `np.asarray(..., dtype=np.float64)` accepts lists, float32 arrays or integer arrays and gives you one consistent type. The shape check rejects OpenCV's `(1, 4, 2)` output before broadcasting can turn it into a silently wrong number.

**Lines 11-14** `pred - label` is a (4, 2) array of per-corner (dx, dy) vectors. `norm(..., axis=1)` turns each row into a length, giving 4 distances, and `.mean()` averages them. `float()` converts the NumPy scalar to a plain Python float.

**Lines 17-22** This is the start-corner fix. `np.roll(pred, r, axis=0)` cycles the rows, so r = 0..3 gives the four clockwise orderings. `argmin` picks the ordering with the lowest error. It is only valid at candidate level, where no ID has been decoded, so the true start corner is unknown.

**Lines 25-28** `.mean(axis=0)` averages the four (dx, dy) arrows into one arrow. Because there's no `norm`, opposite arrows cancel. A pure shift shows up clearly here, while a symmetric shrink averages to about (0, 0).

**Lines 31-39** `roll(..., -1)` pairs each corner with the next one, so subtracting gives the four edge vectors. Their lengths summed is the perimeter. The ratio of prediction to label perimeter catches exactly the shrink that `signed_offset` can't see.

**Lines 42-47** `centre` is the mean of the four corners. `side_length` is the perimeter divided by 4, the average side. Both feed the matching gate, and `side_length` also feeds the normalised error.

**Lines 50-61** For one prediction, this scans the unclaimed labels. With `check_id`, it skips labels whose ID differs. It keeps the closest label whose centre lies inside half of *that label's* side. It returns the label's index, or `None` if nothing passes the gate. `np.inf` as the starting best distance means any real distance beats it.

**Lines 64-77** This is greedy one-to-one matching. Predictions are sorted by score, highest first. `free` is a set, so `remove` is cheap and a label can be claimed only once. The leftovers on each side become FP and FN. The function returns indices rather than dicts, so the caller can look up whatever it needs.

**Lines 80-85** These are honest-failure helpers. With nothing to divide by, or no values to take a percentile of, they return `nan` instead of a made-up 0 or 1. `if values` works because an empty list is falsy. Note that this wouldn't work on a NumPy array, which raises an error when used in an `if`.

**Lines 88-94** `level!r` puts `repr(level)` in the error message, so you'd see `'Final'` with its quotes and spot a typo or capital letter. `check_id = level == "final"` stores a boolean. `tp = fp = fn = 0` is safe because ints are immutable.

**Lines 95-99** This runs `match` per image and **pools the counts**. Precision and recall are computed once, from the totals. That's micro-averaging: every marker counts equally, rather than every image.

**Lines 100-108** For each matched pair, the start corner is aligned at candidate level only, then error, normalised error, offset and perimeter ratio are recorded. At final level the decoded ID fixes the orientation, so a wrong start corner is a real error and must not be "fixed" away.

**Lines 109-121** Everything goes into one result dict. Precision is `tp/(tp+fp)` ("of what I predicted, how much was real"). Recall is `tp/(tp+fn)` ("of what was real, how much did I find"). `"level"` is included so a result printed later is labelled and can't be confused with the other level. Note that `mean_offset_px` is a length-2 NumPy array, not a float.

## Your typing
- **Closing brackets too early (lines 80-91).** Most of your slips were typing `)` or `")` before the arguments were finished: `"p)"`, `"g)"`, `"r")`, `"b")`. This is guessing ahead on new lines instead of reading them. In this file it hid real information. In line 80 you typed `top` where `bottom` was coming, which suggests you assumed both parameters had the same name. Read signatures to the colon before typing.
- **Missing `:` on line 84.** You hit Enter after `def percentile(values, q)`. Every `def`, `if` and `for` header needs the colon, and Python raises a SyntaxError without it.
- **`{level!r}` on line 91.** You typed `{level}`, and then `e}` where `r}` belonged. `!r` is an f-string conversion flag meaning "use `repr()`". It wraps strings in quotes, which makes bad input visible in error messages. `!s` (str) and `!a` (ascii) also exist.
- **Line 94 (slow).** `a, b, c, d = [], [], [], []` creates four *separate* lists. The shortcut `a = b = c = d = []` would point all four names at *one* list, so appending an error would also append it to offsets. That's why line 93 can chain with ints but line 94 can't.
- **Line 110 (45 s pause).** `"level": level` is a string key holding the variable's value. The key and the variable just happen to share a name.
- **Line 115 (slow).** Recall uses `fn` and precision uses `fp`. The word to remember: recall is about what was really there (FN = real but missed).

## Check yourself
1. Image A has 1 marker and the detector finds it. Image B has 20 markers and the detector finds 10. What recall does `evaluate` report, and what would averaging per-image recall give instead? Which better describes the detector, and why?
2. A detector outputs every marker shrunk by 5% towards its true centre. What would `mean_offset_px` and `mean_perimeter_ratio` show, and why do you need both to catch it?
3. At final level, `align_start_corner` is skipped. Describe a prediction that would get a much better corner error if alignment were applied anyway, and explain why that better number would be misleading.
