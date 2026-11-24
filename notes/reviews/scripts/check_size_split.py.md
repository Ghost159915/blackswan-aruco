# Code review: scripts/check_size_split.py

_Kept by Ghost. Each time you finish typing changes to this file, a new entry is added at the bottom._

## 2026-11-24 13:17 · Sampler check for the marker size split

_First review · explained by Claude Opus 5.5_

### What this code does
This script calls `sample_side` 1200 times under each of 5 seeds and prints the share of sides under 40 px for each seed. It builds no images and measures no corners. It tests the size draw on its own. The question it answers is whether the 26% small share in `data/synthetic_v2` comes from the sampler itself, or from something downstream: how markers are placed, jittered or measured.

### How it fits together
`03_make_dataset.py` reported a split of 26 / 33 / 41 on the 1920×1080 canvas. The target was about 30 / 30 / 40, and the small bin is roughly 3 standard errors low. Skipping is gone now, since all 1200 markers were placed, so selection bias can't explain it. That leaves two suspects:

- `sample_side` doesn't produce log-uniform sizes.
- The way the dataset script measures side length (`mean_side` on jittered corners) shifts markers across the 40 px boundary.

This script isolates the first suspect by importing the same `sample_side` the generator uses, with the same bounds (20, 200).

- **All 5 seeds land near 30%:** the sampler is fine, and the next place to look is the measurement in `03_make_dataset.py`.
- **The seeds scatter by about 4%:** the 26% may just be an unlucky draw.

Either way, you'll know what to write in `meta` before committing v2 and moving on to rerunning OpenCV on it.

### Walkthrough
**Lines 1-4**
These are the standard imports. `sys` and `Path` are only there for the import fix on line 6. `numpy` provides the random generator and the array maths.

**Lines 6-8**
`Path(__file__).resolve()` is the absolute path of this script. `.parents[0]` is `scripts/` and `.parents[1]` is the project root. Putting the root at the front of `sys.path` lets `from src.data.synthetic import sample_side` work no matter which directory you run the script from.

This matters because the check has to exercise the exact function the dataset generator uses. A copy-pasted version could differ from it.

**Line 10**
`N = 1200` matches the number of markers in v2. The run-to-run spread you see here is therefore the spread you'd expect for the real dataset.

**Lines 12-13**
Each seed gets a fresh `np.random.default_rng(seed)`. That is NumPy's modern `Generator` API, the same kind of object the generator passes around.

Seeds 0 to 4 are deliberately not the dataset's `SEED`. You're asking how much the share varies across independent draws, not trying to reproduce v2's exact numbers. In v2 those numbers are also tangled up with positions, angles and jitter, which consume random numbers from the same stream.

**Line 14**
This calls `sample_side(rng, 20, 200)` 1200 times and packs the results into an array.

If the sampler is log-uniform, `log(side)` is uniform between `log 20` and `log 200`. The fraction of sides under 40 is then:

ln(40/20) / ln(200/20) = ln 2 / ln 10 ≈ 0.301

That 0.301 is the 30.1% in the comment.

The list comprehension runs a Python loop of scalar calls. That's slow in principle, but irrelevant at 1200 calls.

**Lines 15-16**
`sides < 40` gives a boolean array, and `.mean()` treats `True` as 1 and `False` as 0. The result is the fraction under 40.

The `:.1%` format multiplies by 100 and adds the percent sign. The comment's "about 1.3%" is the standard error sqrt(0.301 × 0.699 / 1200) ≈ 0.013. So most seeds should land within roughly 27.5% to 32.7%, which is about 2 standard errors either side of 30.1%.

Only the small bin is printed, because that's the one that looked wrong.

### Check yourself
1. If every seed prints between 29% and 32%, why does that point at how `03_make_dataset.py` measures sides rather than at `sample_side`?
2. Why does this script use seeds 0 to 4 instead of the dataset's own `SEED`, and what would you learn differently if you used `SEED`?
3. If you changed the bounds to `sample_side(rng, 20, 160)`, what small-bin share would you expect, and why?
