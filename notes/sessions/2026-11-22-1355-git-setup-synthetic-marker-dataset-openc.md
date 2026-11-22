# Git setup, synthetic marker dataset, OpenCV wrapper

*11/22/2026, 1:55:08 PM · 19 messages · summarized by Claude Opus 5.5*

## What we did
Finished the git setup: first commit, `requirements.txt`, credential fix, and push to GitHub on `main`. Moved the marker rendering helpers into a shared module and confirmed the refactor still gives 0.20 px mean corner error. Built a random-pose, multi-marker generator and saved 200 images (1200 markers). Wrapped OpenCV's ArUco detector in our prediction format. On `00000.png` it found 4 of 6 markers, and both misses were near the image border.

## Files
- `.gitignore`: ignores `BlackswanSpace/` (venv), `/outputs/`, `/data/`, `__pycache__/`, `*.pyc`, `.vscode/`, `.ghost/`.
- `requirements.txt`: written with `pip freeze | Set-Content -Encoding ascii requirements.txt`.
- `src/data/synthetic.py`:
  - Helpers moved from script 01: `render_marker`, `border_corners(half_pixel=0.5)`, `paste_warped`.
  - `random_corners`: log-uniform side 20–200 px, random rotation, `max_jitter=0.15`, margin of one side length.
  - `footprint_radius`, `find_free_spot` (50 tries, else `None`), `make_image`.
  - IDs drawn with `replace=False`.
  - Preview saved to `outputs/synthetic_preview.png`.
- `scripts/01_homography_check.py`: now imports the helpers from `src/data/synthetic.py`.
- `scripts/03_make_dataset.py`: `N_IMAGES=200`, `SEED=0`. Writes PNGs to `data/synthetic_v1/images/` and a single `labels.json` with a `meta` block that records the seed.
- `src/detectors/opencv_aruco.py`: class that builds the detector once in `__init__` and has a `subpix` flag. `detect` returns `[{"corners": (4,2) float64, "id", "score": 1.0}]` and returns `[]` when `ids is None`.
- `notes/lessons/data-homographies-and-synthetic-markers.md`: updated with the generator work.
- `notes/lessons/session-guide.md`: new. Every session goes plan → lesson with check questions → code in small steps → commit.

## Decisions
- `/data/` with a leading slash, not `data/`. Without the slash, git would also ignore `src/data/`.
- `half_pixel` is now a function parameter, not a global. A shared module shouldn't depend on a setting from another script.
- Log-uniform sizes give about 30% of markers under 40 px, versus 11% with uniform sizes.
- Markers are rendered near their final size to avoid aliasing during the warp.
- Images are saved as PNG, not JPEG. JPEG artefacts would blur the edges that corners are measured from.
- Dataset kept at 200 images / 1200 markers for a quick first pipeline run. On clean data, bias matters more than error-bar width.
- No git lesson note (student's request).

## Concepts
- `.gitignore` only affects untracked files. To stop tracking a committed file: `git rm -r --cached`.
- A commit lives only locally until you `git push`. "Ahead by N" in `git status` means unpushed commits.
- Recall standard error is `sqrt(p(1-p)/n)`, so error bars shrink only with sqrt(n).
- Same seed gives the same data. `default_rng()` with no seed gives different data every run.
- Corner order follows the marker's own top-left, which is the same convention OpenCV uses.
- Greedy matching depends on processing order when scores tie. Optimal assignment fixes this.
- Sim-to-real gap: clean synthetic results are a best case.

## Open questions
- Was the "dataset script, ignore .ghost" commit, plus `opencv_aruco.py`, actually committed and pushed? Check with `git status`.
- Unanswered: if `max_jitter` changes but `SEED` stays 0, is it the same dataset? What does the seed not record?
- Unanswered: what internal OpenCV value could serve as a confidence score (bit decoding)?
- Hypothesis to test: markers near the image border get missed (ids 24 and 2 in `00000.png`).

## Next step
1. Student answers the two pending predictions: overall recall nearer 99% or 67%, and what in the generator could cause edge misses (quiet zone or room at the border).
2. Short lesson on running the baseline.
3. Write a script that loads `labels.json`, runs the OpenCV wrapper on all 200 images, calls `evaluate`, and breaks recall down by marker size and distance to the image edge.
