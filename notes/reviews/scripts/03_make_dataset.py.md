# Code review: scripts/03_make_dataset.py

_Kept by Ghost. Each time you finish typing changes to this file, a new entry is added at the bottom._

## 2026-11-22 15:16 · Saving a synthetic marker dataset to disk

_First review · explained by Claude Opus 5.5_

### What this code does
This script generates 200 synthetic images, each with up to 6 ArUco markers, and writes them to `data/synthetic_v1/images/` as PNGs. It also writes a single `labels.json` holding every marker's ID and its four ground-truth corners, plus a `meta` block recording how the set was made. Up to now the generator only produced images in memory or as one preview. This file turns it into a fixed, reusable test set you can run detectors against.

### How it fits together
`src/data/synthetic.py` holds the generator: random poses, the circle-based overlap check, rejection sampling, and `make_image`. This script is a thin driver around it. It loops, calls `make_image`, and saves the results. The output folder sits under the top-level `data/`, which your `/data/` line in `.gitignore` keeps off GitHub. The script itself gets committed, and since the seed is fixed, anyone with the repo can regenerate the identical images.

Next comes the evaluation step: load `labels.json`, run OpenCV's ArUco detector on each PNG, match detections to labels by ID, and compute recall and corner error, especially for the small markers.

### Walkthrough

**Lines 1-6**
Standard imports. `json` writes the labels, `pathlib.Path` handles file paths so `/` joins work on Windows and Linux alike, `cv2` provides the ArUco dictionary and image writing, and `numpy` provides the random generator.

**Lines 8-11**
When you run `py scripts/03_make_dataset.py`, Python puts `scripts/` on its import path, not the project root, so `import src...` would fail. `Path(__file__).resolve()` is the absolute path to this file. `.parents[0]` is `scripts/` and `.parents[1]` is the project root. Inserting that at position 0 of `sys.path` makes `src.data.synthetic` importable. The import has to come *after* this line, which is why it isn't grouped with the others at the top.

**Lines 13-16**
The settings that define the dataset, kept as constants at the top so changing scale is a one-line edit (e.g. `N_IMAGES = 500` later). Note that `OUT_DIR` is a *relative* path. It resolves against your current working directory, not against this file. Run the script from the project root, as you have been, or the `data/` folder will be created somewhere unexpected. Lines 8-11 avoid this problem by building from `__file__`, but this line doesn't.

**Lines 19-22**
One `rng` is created from `SEED` and shared by every call to `make_image`. Each image therefore continues the same random stream, and the whole dataset is a deterministic function of the seed *plus the generator code*. `DICT_4X4_50` is the marker family: 4×4 data bits and 50 possible IDs. `mkdir(parents=True, exist_ok=True)` creates `data/` and `synthetic_v1/` if they're missing, and doesn't error if they already exist, so you can rerun safely. Rerunning overwrites files with the same names.

**Lines 24-31**
This is the main loop. `make_image` returns the rendered image and a list of marker dicts. `f"{i:05d}.png"` zero-pads the number to five digits (`00000.png`, `00001.png`, …), so the filenames sort correctly as text. Without padding, `10.png` would sort before `2.png`. The images are saved as PNG because PNG is lossless. JPEG's compression blurs sharp edges slightly, and that would add corner error that isn't the detector's fault.

On line 31, the corners are a 4×2 NumPy array, which `json` can't serialise. `.tolist()` turns it into `[[x, y], [x, y], [x, y], [x, y]]` as plain Python floats, and the corner order (the marker's own TL, TR, BR, BL) is preserved. One thing to watch: if `make_image` returns the ID as a NumPy integer (as `rng.choice` does) rather than a Python `int`, `json.dump` will raise `TypeError: Object of type int64 is not JSON serializable`. If you see that, wrap it as `int(m["id"])`.

**Lines 33-35**
The file is structured as `{"meta": ..., "images": {filename: [markers]}}`. Keying by filename lets the evaluation script look up the labels for any image directly. The `meta` block is the dataset's recipe card. It records the seed and the counts, but not the generator's internal parameters such as size range or `max_jitter`. `indent=1` keeps the file human-readable without bloating it the way a larger indent would.

**Lines 37-38**
These lines count the markers actually placed. That number is usually under `200 × 6 = 1200`, because `find_free_spot` gives up after 50 failed tries and that marker gets skipped. Printing the real count tells you what your error bars are actually based on.

**Lines 41-42**
The `__main__` guard means `main()` runs only when the file is executed directly. If another script imports this one, nothing gets generated as a side effect.

### Check yourself
1. If you moved `make_image`'s random calls to use a fresh `np.random.default_rng(SEED)` inside the loop instead of the shared `rng`, what would the 200 images look like, and why?
2. You run the script from inside the `scripts/` folder (`cd scripts; py 03_make_dataset.py`). Which part still works, which part behaves differently, and where do the files end up?
3. The evaluation step will compare OpenCV's detected corners against the corners in `labels.json`. Why would saving the images as JPEG make OpenCV look worse than it really is, even though the labels themselves would be unchanged?

---

## 2026-11-24 12:50 · Pointed the script at v2 and added a size-split report

_Changes (+15 / −1 lines) · explained by Claude Sonnet 5.5_

### What changed
The script now writes to `data/synthetic_v2/` instead of `synthetic_v1/`, so the v1 dataset and the frozen baseline stay untouched. It also prints the share of small, medium and large markers after saving. This is the check for the `find_free_spot` fix: the size is no longer redrawn on a collision, so the split should move toward 30/30/40.

### Walkthrough of the changes

**Line 16**
`OUT_DIR` now points at `synthetic_v2`. Nothing else in `main` needs to change, because every path is built from this constant. The seed is still 0, but the generator code changed, so the random stream is consumed differently and v2 will not contain v1's images. This is the "seed plus generator code" point from the first review. The `meta` block still doesn't record which generator version made the data. The folder name is the only marker of that.

**Lines 19-23**
`mean_side` estimates a marker's side length from its saved corners, because the labels don't store the size directly.
- `np.asarray` accepts the plain nested lists that come out of `labels.json`, or the NumPy array directly.
- `np.roll(corners, -1, axis=0)` shifts the rows up by one, so row 0 holds corner 1, row 1 holds corner 2, and the last row wraps to corner 0.
- Subtracting that from the original gives four edge vectors: TL→TR, TR→BR, BR→BL and BL→TL.
- `np.linalg.norm(..., axis=1)` turns each vector into a length, and `.mean()` averages the four.

Averaging the four edges makes the result robust to rotation. If the generator applies any perspective tilt, the edges differ slightly. In that case a marker sitting near 40 or 80 px could land in a neighbouring bin compared with the size that was sampled. Expect the split to be close to the target, not exact.

**Lines 26-29**
`print_size_split` takes the `labels` dict (filename → list of markers) and reports the bin shares.
- The comprehension on line 27 flattens it. The outer `for markers in labels.values()` goes over images, and the inner `for m in markers` goes over markers in that image. The result is one side length per placed marker in the whole dataset.
- Line 28 builds a boolean mask for each bin: `< 40`, `>= 40 and < 80`, and `>= 80`. The `&` needs the parentheses because of operator precedence. The mean of a boolean array is the fraction of `True` values, which is the share.
- The bin edges match the log-uniform split from the discussion: 20–40, 40–80 and 80–200 px.
- `:.0%` formats 0.3 as `30%`. It rounds, so the three numbers may add up to 99% or 101%.

The function reads from the in-memory `labels`, so it only counts markers that were actually placed. A large marker that exhausted its 50 tries is missing from the count, so the large share can still fall short of 40%. That is the shortfall we predicted.

**Line 52**
`print_size_split(labels)` runs after the saved count, so the output is two lines: the number of markers saved, then the size split.

### How it fits now
The script still generates 200 images with `make_image`, saves them as PNGs, writes `labels.json`, and now reports the size mix of what it placed. v2 is the dataset the baseline will be rerun on, and the one our own detector will be compared on. If the split comes out near 30/30/40, the dataset is ready for that.

### Check yourself
1. The marker count is likely to be under 1200 even with the fix. Which sizes would you expect to be skipped most often, and why does that pull the large share below 40%?
2. `mean_side` averages four edge lengths instead of measuring just one edge. What does that protect against, and what could still put a marker in a different bin from the one it was sampled in?

---

## 2026-11-24 13:12 · Moved v2 to a 1920×1080 phone-sized canvas

_Changes (+4 / −2 lines) · explained by Claude Opus 5.5_

### What changed
The canvas is now 1920×1080 instead of the generator's 640×480. The last entry's size report showed large markers being skipped, and the arithmetic showed why: two side-200 markers can't both fit in the narrow centre band of a 640×480 frame. You picked the option that removes that cause and matches what a phone records. The dataset's size is now saved in `meta`, so `labels.json` describes its own frames. Expected result: all 1200 markers saved and a split close to 30/30/40.

### Walkthrough of the changes

**Line 16**
`CANVAS_W, CANVAS_H = 1920, 1080` uses tuple unpacking to set two constants on one line. 1920×1080 is the standard 1080p video frame, landscape, 16:9.

This also answers your question about raising the try count. Tries only help when a free spot exists and the sampler is unlucky. Here is the side-200 case again:

| Canvas | Centre band (x, y) | Farthest two centres can be | Centres must be at least |
|---|---|---|---|
| 640×480 | 200..440, 200..280 | ~253 px | ~376 px |
| 1920×1080 | 200..1720, 200..880 | ~1665 px | ~376 px |

At 640×480 no valid pair of positions exists, so 50 tries or 5000 would both fail. At 1920×1080 the band is wide enough for several large markers at once, so the 50-try limit should almost never be hit.

The marker sizes are still 20–200 px in absolute pixels, so each marker covers a smaller fraction of the frame than before. That matches a phone shot where the markers are some distance away. It also means the markers are spread more thinly, and fewer of them land near an edge.

**Line 40**
`CANVAS_W, CANVAS_H` are now passed to `make_image` as positional arguments. Positional arguments are matched by order, so this only works if `make_image` in `src/data/synthetic.py` lists width before height. If its signature were `(..., height, width)`, you'd silently get 1080×1920 portrait frames. Calling it with keywords (`width=CANVAS_W, height=CANVAS_H`) would guard against that.

Each image now has 6.75× as many pixels (2,073,600 vs 307,200). Expect the run to be slower and the PNGs to be larger.

**Lines 47-48**
`meta` gains `"canvas": [CANVAS_W, CANVAS_H]`. A list is used because JSON has no tuple type, and `json.dump` would turn a tuple into a list anyway.

This partly closes the gap noted in the first review: the seed alone doesn't define the dataset. The settings that shape what the random numbers produce also matter. Canvas size is one of the biggest of those, since it changes every position drawn. `meta` still doesn't record the size range (20–200), `max_jitter`, or the 50-try limit, so it's an improvement but not a full recipe.

The dict literal is split across two lines inside the braces. Python continues lines automatically inside `{}`, so no backslash is needed.

### How it fits now
The script works as before. It seeds one `rng`, generates 200 images, saves lossless PNGs and `labels.json`, and prints the count and size split. Every frame is now 1080p and `meta` records that. If the run gives 1200 markers near 30/30/40, v2 is ready to commit. OpenCV's baseline gets rerun on it as a new row, because the 96.3% from v1 was measured on different frames.

### Check yourself
1. On the 640×480 canvas, a higher `max_tries` would not have recovered the skipped side-200 markers. On 1920×1080, the default 50 is enough. What is it about the geometry that makes the try count irrelevant in one case and sufficient in the other?
2. All 44 of OpenCV's v1 misses were near the frame edge. The markers are the same pixel sizes, but the frame is now much larger. Which way do you expect the share of near-edge markers to move, and what does that mean for comparing v2 recall against v1's 96.3%?

---

## 2026-11-24 13:20 · Recorded the measured size split in meta

_Changes (+4 / −2 lines) · explained by Claude Opus 5.5_

### What changed
`print_size_split` now returns the three bin shares as well as printing them, and `main` saves those shares in `labels.json` under `meta["size_split"]`. The last run gave 26/33/41, not the nominal 30/30/40. The seed check put the sampler alone at 28–31% small, so 26% is a bit outside what draw noise explains. Whatever the cause, the file should state the split it actually contains so nobody assumes the round target. The output order is also different: the size split now prints before the "saved ..." line.

### Walkthrough of the changes

**Line 31**
`return shares` hands back the list of three floats that line 29 already computed. The function now does two jobs, reporting and computing, so its name undersells it a little. A cleaner split would be a `size_split(labels)` that returns the shares and a separate print. For a three-line helper, one function is fine.

The shares are `np.float64` values, because `.mean()` on a boolean NumPy array returns a NumPy scalar. That matters on line 51.

**Lines 48-49**
The call moved up to sit before `meta` is built. In the previous entry it ran after `labels.json` was written, which was fine when it only printed. Now its result has to go into the file, so it must run before `json.dump`. The comment records why the number exists: it's the realised split, not the requested one. That separates what the generator was asked for from what the dataset holds, which is the same idea as the `"canvas"` entry last time.

This works because `print_size_split` reads the in-memory `labels`, which is already complete after the loop. Nothing has to be read back from disk.

**Lines 50-51**
`"size_split": [round(s, 3) for s in split]` adds the shares to the recipe card.
- `round(s, 3)` keeps three decimals (e.g. `0.262`). That is enough to compare runs without storing noise like `0.26166666666666666`. The precision is still finer than the `:.0%` print, so the file holds more detail than the console.
- `json` can serialise these values because `np.float64` subclasses Python's `float`. `round` on an `np.float64` returns an `np.float64`, but it's still a `float`, so `json.dump` accepts it. This is different from the `int64` trap noted in the first review: NumPy's integer types do *not* subclass `int`, so they fail.
- It's a list, not a dict like `{"<40": ...}`. The bin edges live only in the code (line 29), so a reader of `labels.json` has to know the order is small/medium/large. Adding `"size_bins": [40, 80]` would make the file fully self-describing.

**Removed: the old `print_size_split(labels)` after the saved count**
It was deleted because the call now happens on line 48. Keeping both would compute and print the split twice.

### How it fits now
The script generates 200 1080p images, measures the size mix of what it placed, and writes that mix into `meta` next to the seed, counts and canvas. Then it saves the labels and prints the marker count. `labels.json` now records both the settings and the realised difficulty mix. That is what the v2 OpenCV baseline needs, because its per-bin and overall recall have to be read against the shares actually present.

### Check yourself
1. `size_split` can be recomputed from the corners already stored in `labels.json`. What does storing it anyway buy you, and what could go wrong if someone later edits the bin edges on line 29 and compares against an old file?
2. The seed check showed the sampler alone landing at 28–31% small, but the dataset came out at 26%. Why does recording the measured value make the v2 baseline results trustworthy even before that gap is explained?
