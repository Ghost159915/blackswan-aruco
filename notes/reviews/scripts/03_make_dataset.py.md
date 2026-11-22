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
