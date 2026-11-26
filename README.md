# ArUco detection with a small CNN, compared against OpenCV

A deep-learning detector for ArUco `DICT_4X4_50` markers, with the evaluation needed to compare it fairly against OpenCV's detector.

## What is here

| Folder | Contents |
|---|---|
| `src/data/` | `synthetic.py` makes the frozen baseline sets. `scene.py` makes training and test scenes. `targets.py` turns labels into what the network learns |
| `src/models/` | The network (`markernet.py`) and its loss (`losses.py`) |
| `src/detectors/` | OpenCV and the CNN behind one interface: `detect(image)` returns a list of `{"corners", "id", "score"}` |
| `src/decoding/` | The reader (4 corners in, marker id out) and the corner polish |
| `src/evaluation/` | Matching, precision, recall, corner error, recall per bin, paired comparison |
| `scripts/` | Numbered in the order they were built. Run them from the project root |
| `docs/` | Project guide, problem review, plan, detector design, decision log, results, figures |
| `notes/` | Lesson and session notes |

## Setup

```
python -m venv BlackswanSpace
BlackswanSpace\Scripts\activate          # macOS: source BlackswanSpace/bin/activate
pip install -r requirements.txt
```

For the network, also install PyTorch as described at the top of `requirements-train.txt`.

## Reproduce

```
python scripts/02_test_metrics.py                 # the scorer's own tests
python scripts/03_make_dataset.py                 # data/synthetic_v2
python scripts/04_run_baseline.py data/synthetic_v2
python scripts/07_frame_effect.py                 # why opencv misses markers near the frame
python scripts/08_check_targets.py                # labels -> targets -> labels round trip
python scripts/09_train.py --out runs/v0
python scripts/10_make_testsets.py
python scripts/11_evaluate.py data/test_clean data/test_hard data/test_edge --weights runs/v0/best.pt --ablate --pr
python scripts/11_evaluate.py --sweep --weights runs/v0/best.pt
python scripts/12_benchmark.py --weights runs/v0/best.pt
python scripts/13_corner_polish.py                # corner polish compared on its own
python scripts/14_make_figures.py                 # redraws docs/figures
```

`data/`, `outputs/` and `runs/` are generated and not in git.

## Read next

- `docs/00-project-guide.md`: the whole project in one place
- `docs/01-problem-review.md`: what went wrong along the way and what was learned
- `docs/02-plan.md`: what is left to do
- `docs/03-detector-design.md`: how the detector works and why it was built this way
- `docs/04-decisions.md`: every decision and its reason
- `docs/05-results.md`: every number measured so far
