# Git/GitHub setup, synthetic marker dataset, OpenCV wrapper

*11/22/2026, 1:55:08 PM · 19 messages · summarized by Claude Opus 5.5*

## What we did
Finished the git setup: `.gitignore`, first commit `611c94c`, `requirements.txt`, and a push to GitHub after clearing a stale Windows credential. Moved the marker-rendering code into a shared module, then built a random-pose, multi-marker generator and saved a 200-image dataset. Wrapped OpenCV ArUco in our detection format. On image `00000.png` it found 4 of 6 markers, and both misses were near the image edge.

## Files
- `.gitignore`: ignores `BlackswanSpace/`, `/outputs/`, `/data/` (root only, so `src/data/` is still tracked), `__pycache__/`, `*.pyc`, `.vscode/`, `.ghost/`.
- `requirements.txt`: generated with `pip freeze | Set-Content -Encoding ascii requirements.txt`. It lists numpy and opencv.
- `src/data/synthetic.py`:
  - `render_marker`, `border_corners(half_pixel=0.5)` and `paste_warped`, moved here from script 01.
  - Random corners: log-uniform side 20–200 px, random rotation, jitter `max_jitter=0.15`, centre margin of one side.
  - `footprint_radius` (scaled by 8/6 for the quiet zone) and `find_free_spot` (up to 50 tries, returns `None` if none fit).
  - `make_image`: unique IDs (`replace=False`), each marker rendered near its final size.
  - Uses `np.random.default_rng(0)` and writes a preview to `outputs/synthetic_preview.png`.
- `scripts/01_homography_check.py`: imports from `synthetic.py`. It still gives a mean corner error of 0.20 px.
- `scripts/03_make_dataset.py`: writes 200 PNGs and one `labels.json` (with a `meta` block holding the seed) to `data/synthetic_v1/`. It made 1200 markers.
- `src/detectors/opencv_aruco.py`: a detector class.
  - The dictionary, parameters and detector are built once in `__init__`, with a `subpix` flag.
  - `detect` returns `[{"corners": (4,2) float64, "id", "score": 1.0}]` and returns `[]` if `ids is None`.
- `notes/lessons/data-homographies-and-synthetic-markers.md`: now includes the generator work.
- `notes/lessons/session-guide.md`: the session order is plan, lesson with check questions, code in small steps, then commit.

## Decisions
- `/data/` with a leading slash, because plain `data/` would also have ignored `src/data/`.
- No lesson note on git, at the student's request.
- Log-uniform sizes give about 30% of markers under 40 px, versus 11% with uniform sizes.
- PNG instead of JPEG, because JPEG's lossy compression adds edge error that isn't the detector's fault.
- 200 images now: quick reruns and enough for a first look. Scale up later by changing `N_IMAGES`.
- Greedy matching is fine for now because generated markers never overlap.

## Concepts
- **`.gitignore`**: only affects untracked files. To stop tracking a file that's already committed, use `git rm -r --cached`.
- **Commit vs push**: a commit stays local until `git push`. "Ahead by N" in `git status` means N commits aren't on GitHub yet.
- **Refactor**: reorganising code without changing what it does. Confirm it by rerunning and checking the output matches.
- **Error bars**: the standard error is `sqrt(p(1-p)/n)`, so error bars only shrink with √n.
- **Seeds**: the same seed gives the same data. `default_rng()` with no seed is not reproducible.
- **Corner order**: corners are listed in the marker's own TL, TR, BR, BL order, which matches OpenCV.
- **Sim-to-real gap**: the clean synthetic images have no blur, noise, lighting changes or busy backgrounds, so scores on them are a best case.
- **Greedy matching**: it depends on order, and tied scores can change the TP count. Optimal assignment fixes this.

## Open questions
- Was the commit "dataset script, ignore .ghost" made and pushed? Check with `git status`.
- Unanswered: if `max_jitter` changes but the seed stays 0, is the dataset the same? What could serve as an OpenCV confidence score (bit-decoding errors)?
- Predictions still owed: overall recall (closer to 99% or 67%?), and what in the generator might cause misses near the edge (quiet zone or room near the border).

## Next step
Following the session guide, start with a lesson on running the baseline. Then write code that:
- loads `data/synthetic_v1/labels.json`,
- runs the OpenCV detector on all 200 images,
- runs `evaluate`,
- breaks recall down by marker size and by distance to the image border, to test the edge hypothesis (misses id 24 and id 2 in `00000.png`).
