# Git setup, synthetic dataset generator and OpenCV wrapper

*11/22/2026, 1:55:08 PM · 19 messages · summarized by Claude Opus 5.5*

## What we did
Finished the git setup: `.gitignore`, first commit `611c94c`, `requirements.txt`, and a push to GitHub after clearing an old saved Windows login. Moved the marker rendering code into a shared module and confirmed the refactor still gives 0.20 px. Built a random-pose, multi-marker generator and a 200-image dataset with 1200 markers. Wrapped OpenCV's ArUco detector to output our format. On the first test image it found 4 of 6 markers.

## Files
- `.gitignore`: ignores `BlackswanSpace/`, `/outputs/`, `/data/` (root only, so `src/data/` is committed), `__pycache__/`, `*.pyc`, `.vscode/`, `.ghost/`.
- `requirements.txt`: written with `pip freeze | Set-Content -Encoding ascii`; 2 lines.
- `src/data/synthetic.py`: `render_marker`, `border_corners(half_pixel=0.5)`, `paste_warped`, `random_corners` (`max_jitter=0.15`), `footprint_radius`, `find_free_spot` (50 tries), `make_image`. The demo writes `outputs/synthetic_preview.png`.
- `scripts/01_homography_check.py`: now imports from `synthetic.py`; still prints `mean corner error: 0.20 px`.
- `scripts/03_make_dataset.py`: `N_IMAGES=200`, `SEED=0`; writes PNGs and `labels.json` (with a `meta` block) to `data/synthetic_v1/`.
- `src/detectors/opencv_aruco.py`: a class with a `subpix` flag that builds the detector in `__init__`. `detect` returns `[{"corners": (4,2) float64, "id", "score": 1.0}]` and returns `[]` if `ids is None`.
- `notes/lessons/session-guide.md`: the session order is plan, then lesson with check questions, then code in small steps, then commit.
- The data lesson notes now include the generator work. Git is left out on purpose.

## Decisions
- `HALF_PIXEL` is now a parameter instead of a global, so the shared module doesn't depend on a setting in another script.
- Marker size is log-uniform from 20 to 200 px, giving about 30% under 40 px (uniform would give 11%).
- Tilt is faked by jittering each corner up to 15% of the side. Above about 0.35 the corners can cross into an impossible bow-tie shape.
- Overlap is checked with circles, using radius × 8/6 for the quiet zone.
- Each marker is rendered near its final size to avoid aliasing from shrinking it a lot.
- IDs are drawn with `replace=False`, so no ID repeats in one image.
- Images are PNG, not JPEG, so compression doesn't blur the edges being measured.
- The dataset is 1200 markers, not 3000. That's enough for a first look and quick to regenerate. More data shrinks random error but not the sim-to-real bias.
- Greedy matching is kept for now. Overlapping markers can't occur, so it can't go wrong yet.

## Concepts
- **`.gitignore`:** only affects untracked files. To stop tracking a committed folder, use `git rm -r --cached`.
- **Commit vs push:** a commit stays local until you push. "ahead by N" means N commits aren't on GitHub yet.
- **Standard error:** `sqrt(p(1-p)/n)`, so error bars shrink with √n.
- **Seeded RNG:** the same seed gives the same data. With no seed, the OS picks one and the run can't be repeated.
- **Corner order:** labels start at the marker's own top-left, the same as OpenCV.
- **Greedy matching:** the order predictions are processed in can change TP/FP when scores tie. Optimal assignment fixes this.
- **Sim-to-real gap:** real cameras add blur, noise, uneven lighting, lens distortion and busy backgrounds.

## Open questions
- On `00000.png`, ids 24 (about 33 px, corner at y≈471) and 2 (about 52 px, corner at x≈19) were missed. Hypothesis: markers near the image edge get missed.
- The student hasn't answered whether changing `max_jitter` with the same seed reproduces the dataset.
- Possible confidence score for OpenCV, for example from bit decoding errors. Not answered yet.
- Confirm the "dataset script, ignore .ghost" commit was pushed.

## Next step
Answer the two predictions:
1. Will overall recall be near 99% or 67%?
2. What in the generator could cause misses at the edge? Think about the quiet zone and the border.

Then do the lesson on running the baseline. After that, write a script that loads `labels.json`, runs `OpenCVAruco` on all 200 images, calls `evaluate`, and breaks recall down by size and by distance to the edge.
