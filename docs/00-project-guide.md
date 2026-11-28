# Project guide

The full documentation of the project: what it is for, how it is put together, what every file does, and how to run it. Start here.

| If you want | Read |
|---|---|
| The whole project in one place | this page |
| What went wrong and what was learned | `01-problem-review.md` |
| What is left to do, and when | `02-plan.md` |
| How the detector works and why | `03-detector-design.md` |
| Why each choice was made | `04-decisions.md` |
| The numbers | `05-results.md` |
| What to do next, and what to correct | `08-next-steps.md` |

Figures are in `docs/figures/` and are redrawn by `scripts/14_make_figures.py`.

---

## 1. The task

> Implement a deep-learning-based detector for ArUco markers. Analyze its performance and compare it with the detection algorithms implemented in OpenCV. Feel free to focus only on the initial detection phase. Marker ID recognition and subpixel corner refinement are optional.

Further conditions from the brief: dictionary `DICT_4X4_50`; the result should be plausible at about 20 FPS on a Jetson Orin Nano; the hand-in is a git repository and a discussion; method and analysis count for more than beating OpenCV. The full text is in `notes/lessons/project-brief.md`.

**What we are building, in one sentence:** a small network that finds markers and their 4 corners in one pass, followed by plain code that sharpens the corners and reads the id, all measured against OpenCV with a scorer we have tested.

## 2. Status on 26 Nov 2026

| Part | State |
|---|---|
| Exact labels and the half-pixel rule | Done, verified |
| Scorer and its tests | Done, 14 of 14 checks pass |
| Synthetic datasets v1 and v2 | Done, frozen |
| OpenCV baseline | Done and explained |
| Reader | Done, 1200 of 1200 with perfect corners |
| Scene generator for training and tests | Done |
| Network, loss, training, detector wrapper | Done, round-trip tested |
| Evaluation of all detectors, robustness sweeps | Done |
| A properly trained network | **Done**: `v0`, 30,000 steps on the RTX 5070 Ti (validation recall 1.000, corner error 0.21 px, ids read 0.961). `dev` evaluation in the overnight queue |
| First overnight queue: v0 on `dev`, noise floor, 12 screening runs, long run | **Done** 27 Nov (`05-results.md`, section 13) |
| Second queue (`q2`): seeds, unseen shadows, `v1` | **Running** 27 Nov (`02-plan.md`, C.4b) |
| Real photos | **To do** |
| Report | **To do** |

## 3. How the pieces fit

![The detector pipeline](figures/fig_pipeline.png)

*The detector on its own. The diagram below shows where it sits in the whole project.*

```
                         +--------------------+
                         |  scene generator   |  src/data/scene.py
                         |  image + labels    |
                         +---------+----------+
                                   |
              +--------------------+---------------------+
              |                                          |
      training (endless)                         test sets (saved once)
              |                                          |
   labels -> targets  src/data/targets.py                |
              |                                          |
        +-----v------+                                   |
        |  network   |  src/models/markernet.py          |
        +-----+------+                                   |
              | 4 maps                                   |
        +-----v-------------------------+        +-------v--------+
        | CNN detector                  |        | OpenCV detector|
        | peaks, snap, polish, reader   |        | (and variants) |
        | src/detectors/cnn.py          |        | src/detectors/ |
        +-----+-------------------------+        +-------+--------+
              |                                          |
              +----------- same marker format -----------+
                                   |
                         +---------v----------+
                         | scorer             |  src/evaluation/
                         | precision, recall, |
                         | corner error, bins |
                         +--------------------+
```

Everything meets at one format. A detector is anything with a `detect(image)` method that returns a list of markers. The scorer never knows which detector it is scoring.

## 4. Conventions

Get these wrong and every number is wrong, so they are written down once.

| Convention | Rule |
|---|---|
| Pixel positions | A pixel's centre is at whole-number coordinates. An S-pixel image runs from -0.5 to S - 0.5 |
| Axes | x to the right, y down. NumPy images are indexed `[y, x]`, shape `(height, width)` |
| Corners | The outer corners of the black border, shape `(4, 2)`, clockwise |
| Corner order in labels | From the marker's own top-left: TL, TR, BR, BL of the pattern |
| Marker | `{"corners": (4, 2) float array, "id": int, "score": float}`. id -1 = not read |
| Marker side | Mean of the 4 side lengths, in px |
| `edge_rel` | Distance from the nearest corner to the frame, divided by the side |
| Levels | *candidate*: position only. *final*: position and correct id |
| Images | Grey, 8-bit, PNG |
| Seeds | Training: small numbers. Validation: 2001. Test sets: 1001 to 1003. Sweeps: 3000+ |
| Network maps | 1/4 of the image size. Image $x$ becomes $u = (x + 0.5)/4 - 0.5$ in cells |
| Error bars | One standard error, $\sqrt{p(1-p)/n}$ |

## 5. The marker

A 4x4 ArUco marker is a 6x6 grid of cells. The outer ring is black. The inner 4x4 cells are 16 bits. Around it there must be a white quiet zone so the border stands out. `DICT_4X4_50` holds 50 patterns that differ from each other, and from their own rotations, in at least 4 bits. That is what allows 1 wrong bit to be corrected and the orientation to be recovered.

More in `notes/lessons/aruco-markers-and-opencv-detection.md`.

## 6. Source files

### `src/data/synthetic.py` (frozen baseline generator)

Makes `synthetic_v1` and `synthetic_v2`. Flat grey background, no degradations.

| Function | What it does |
|---|---|
| `render_marker(dictionary, marker_id, size_px, quiet_px)` | Marker image with a white quiet zone |
| `border_corners(size_px, quiet_px, half_pixel=0.5)` | The 4 outer corners of the black border in the patch, with the half-pixel rule |
| `paste_warped(canvas, patch, H)` | Warps the patch with homography `H` and blends it in. Has the double-alpha rim (see problem review); kept as is so v1 and v2 reproduce |
| `sample_side(rng, min_px, max_px)` | Log-uniform size |
| `random_corners(rng, side, canvas_w, canvas_h, max_jitter=0.15)` | Square, random spin, each corner moved up to 15% of the side, random centre |
| `footprint_radius`, `overlaps`, `find_free_spot` | Non-overlapping placement with bounding circles and up to 50 tries |
| `make_image(rng, dictionary, n_markers, ...)` | One image and its labels |

### `src/data/scene.py` (training and test generator)

Everything the old generator does not: backgrounds, real poses, light, camera effects.

| Function | What it does |
|---|---|
| `TRAIN`, `CLEAN` | Two settings dictionaries. `TRAIN` has every effect at random strength. `CLEAN` switches them all off. A test set is one of these with a few values changed |
| `load_backgrounds`, `photo_background` | Optional photos from any folder |
| `procedural_background`, `value_noise`, `draw_distractor` | Drawn clutter: blobs, shapes, lines, and things that resemble markers |
| `pose_corners(rng, side, max_tilt, min_tilt)` | A square turned in 3D and seen through a pinhole camera. Returns corners and the tilt angle |
| `marker_patch` | Marker with chosen ink level, paper level and quiet zone width |
| `paste(canvas, patch, source, corners)` | Correct blend, done only inside the marker's own window for speed |
| `place` | Finds a free spot; can push a marker up to the frame (`gap`) or let it hang over (`allow_cut`) |
| `occlude` | Draws a strap, a blob or a covered corner over a marker |
| `cast_shadow` | Throws a shadow across one marker: `edge`, `blinds` or `dapple`. Off in `TRAIN` and `CLEAN` (`cast_shadow` = 0), on in `test_shadow` and the shadow sweeps. When it's off it draws no random numbers, so older datasets still rebuild identically |
| `light` | Gradient, soft-edged shadow, glare, gain and offset |
| `camera` | Focus blur, motion blur, noise, JPEG; returns the 8-bit image |
| `make_scene(rng, dictionary, h, w, cfg, backgrounds)` | Returns `image, labels, ignored`. `ignored` holds markers that are cut off or squashed |

Each label also carries `tilt` (degrees) and `occluded` (0, or the size of the cover as a share of the side).

Run `python -m src.data.scene` to save a preview to `outputs/scene_preview.png`.

### `src/data/pose.py` (markers with a known pose)

`make_pose_scene` renders markers through a real camera (`camera_matrix`, 1000 px focal length) at a known rotation and position, so every label carries its true `rvec`, `tvec` and distance. `object_points` gives the marker's corners in OpenCV's IPPE_SQUARE order.

### `src/data/targets.py` (labels to what the network learns)

| Name | What it does |
|---|---|
| `STRIDE = 4`, `QUAD_UNIT = 16` | Cell size in px; the unit of the corner steps in cells |
| `to_input(image)` | 8-bit grey to floats with mid-grey at 0 |
| `to_grid`, `to_image` | Between image px and output cells, with the half-pixel rule |
| `splat` | Paints one heatmap bump |
| `encode(labels, ignored, height, width)` | Returns the 7 target maps: `centre`, `corner`, `quad`, `quad_weight`, `sub`, `sub_mask`, `ignore` |

### `src/data/stream.py`

`SceneStream`: an endless PyTorch dataset. Each worker process gets its own random stream and yields `(image tensor, targets)`.

### `src/models/markernet.py`

`MarkerNet`: grey image in, a dictionary of 4 maps out (`centre` and `corner` as logits, `quad`, `sub`). 1.83 M parameters by default. `python -m src.models.markernet` prints the shapes.

Every part is a setting: `ACTIVATIONS`, `BLOCKS` (`Block`, `RepBlock`, `InvertedBlock`, `ConvNextBlock`), attention (`SqueezeExcite`, `CoordAttention`) and `norm_layer`. `deploy()` merges RepVGG branches into single convs for inference; the detector and the benchmark call it, training never does.

`src/settings.py` reads the `key=value` settings used by `--model` and `--data`.

### `src/models/losses.py`

| Function | What it does |
|---|---|
| `focal_loss` | Heatmap loss that is not swamped by background |
| `quad_loss` | Corner-step error, best of the 4 starting corners, as a share of the marker side |
| `sub_loss` | Sub-cell step error at corner cells |
| `total_loss` | Sum of the four parts; returns the total and the parts for logging |

### `src/decoding/decoder.py` (the reader)

| Function | What it does |
|---|---|
| `dictionary_bits`, `all_rotations` | The answer key: 50 markers x 4 turns x 4x4 bits |
| `closest_distances` | Measures how far apart the patterns are (4 bits) |
| `unwarp(image, corners)` | Flattens the marker to 48x48 px |
| `read_cells(flat)` | 6x6 cells to black or white |
| `match_bits(bits, reference, max_wrong=1)` | Nearest pattern; returns `(id, turns, wrong bits)` or `None` |
| `decode(image, corners, reference)` | All of the above in one call |

### `src/decoding/reader.py` (adaptive reader)

`read_cells_adaptive(image, corners)`: flattens the marker with a ring of its white margin, and judges each pixel against its 3-cell neighbourhood, so a shadow across the marker doesn't break reading. Returns the 6x6 cells like `decoder.read_cells`.

### `src/decoding/polish.py` (corner polish)

| Function | What it does |
|---|---|
| `polish_edges(image, corners)` | Finds the edge along each side of the border, fits 4 lines, crosses them. The default |
| `polish_subpix(image, corners)` | OpenCV's `cornerSubPix` with a window sized to the cell. For comparison |
| `keep_close` | Puts back any corner that moved implausibly far |

### `src/detectors/opencv_aruco.py`

`OpenCVDetector(subpix=True, keep_rejected=False)`: the frozen baseline wrapper. Default parameters, optional sub-pixel refinement, optional rejected squares (id -1, score 0).

### `src/detectors/opencv_variants.py`

`OpenCVVariant(refine, keep_rejected, **params)`: OpenCV with any detector parameter set by name. Fills `score` with OpenCV 5's own confidence where available. `VARIANTS` names the rows used in the results: `opencv`, `opencv_border0`, `opencv_apriltag`, `opencv_aruco3`.

### `src/detectors/cnn.py`

| Name | What it does |
|---|---|
| `pick_device` | cuda, else mps, else cpu |
| `find_peaks` | Cells that beat their 8 neighbours and a threshold |
| `snap` | Moves rough corners onto corner peaks |
| `decode_heads` | Maps to markers: peaks, steps, snapping, doubles removed |
| `read_marker` | The reader with the extra border check |
| `regroup` | When snapping misses, rebuilds the quad from the corner peaks around the centre |
| `CNNDetector(weights, score_thr=0.3, corner_thr=0.2, polish="edges", read_ids=True, use_snap=True, use_regroup=True, reader="adaptive", half=False)` | The whole detector. `detect(image)` returns markers in the shared format. `reader="global"` and `use_regroup=False` give the decoding from before 26 Nov |

### `src/evaluation/metrics.py` (the scorer)

`as_corners`, `corner_error`, `align_start_corner`, `signed_offset`, `perimeter`, `perimeter_ratio`, `side_length`, `match`, `evaluate(images, level)`. Described in `notes/lessons/evaluating-a-marker-detector.md`.

### `src/evaluation/report.py`

| Function | What it does |
|---|---|
| `label_table` | One row per label: side, `edge_rel`, tilt, cover, found or not. Optional strict rule |
| `recall_by_bin` | Recall, error bar and n per bin |
| `paired` | Same markers, two detectors: who found what, and a sign test |
| `pr_curve` | Precision and recall as the score threshold moves |

## 7. Scripts

Run from the project root. On Windows use `python`, on macOS `python3`.

| Script | Purpose | What you should see |
|---|---|---|
| `01_homography_check.py` | Are our labels where OpenCV finds the corners? | Mean corner error 0.20 px |
| `02_test_metrics.py` | Tests the scorer on hand-worked cases | 14/14 checks passed |
| `03_make_dataset.py` | Builds `data/synthetic_v2` | 200 images, 1200 markers, split 26% / 33% / 41% |
| `04_run_baseline.py [dir]` | Frozen OpenCV baseline, recall per bin, crops of misses | v1: recall 0.963. v2: 0.989 |
| `05_decode_oracle.py [dir]` | Reader with perfect corners | 1200/1200 correct |
| `06_corner_noise.py [dir]` | Reader with nudged corners | Small markers start failing at 1 px |
| `check_size_split.py` | Is the size sampler fair? | About 30% under 40 px |
| `07_frame_effect.py [dir]` | Explains OpenCV's misses near the frame | 44 misses and 1156 hits explained |
| `08_check_targets.py` | Labels to targets to labels; reader from any starting corner | Recall 1.0000, error 0.0000 px; 0 wrong |
| `09_train.py` | Trains the network | A validation line every 1000 steps; weights in `runs/<name>/` |
| `10_make_testsets.py [--only names]` | Builds the test sets (`test_clean`, `test_hard`, `test_edge`, `test_shadow`) and the `dev` sets | 300 images each, about 1800 markers each |
| `11_evaluate.py [dirs] [--weights w]` | Every detector on every dataset. `--ablate` adds the CNN with parts switched off, `--pr` saves its precision-recall curve, `--sweep` runs robustness curves, `--cnn-only` skips the OpenCV rows | Tables, plus JSON and CSV in `outputs/eval/` |
| `12_benchmark.py [--weights w] [--model ...]` | Parameters, operations, time; `--model` times an untrained variant; `--onnx` writes a file for TensorRT | 1.83 M parameters; 6.1 / 18.4 / 41.6 GFLOPs |
| `13_corner_polish.py [dir]` | Corner polish methods on corners with known error | Edges far below subpix on small markers |
| `14_make_figures.py [--eval dir] [--log file] [--weights w]` | Redraws every figure in `docs/figures/` | 19 PNG files |
| `16_pose.py [dirs] [--make] [--weights w]` | Pose: builds `dev_pose` and `test_pose` with `--make`, then rotation error, position error and flip rate per detector, overall and on the markers every detector found | Two tables, plus tables by size and tilt |
| `15_failures.py <dirs> --weights w` | Sorts every marker into read / not spotted / weak peak / wrong shape / not read / wrong id, by size, tilt, cover and shadow, with pictures in `outputs/failures/<run>/` | One table per dataset |
| `17_queue.py [--plan night1/q2] [--wait-for runs/x] [--quick]` | Runs a named list of training and evaluation jobs unattended. Skips finished jobs, resumes training, continues past failures | `outputs/queue/summary.txt`, one log per job |
| `18_compare.py <runs> --baseline b [--noise n] [--out f]` | Runs against a baseline on the `dev` sets: recall ± SE, markers only one run found, sign test | A markdown table |

### Training options

| Option | Default | Meaning |
|---|---|---|
| `--out` | `runs/v0` | Folder for weights and the log |
| `--steps` | 30000 | Training steps |
| `--batch` | 24 | Images per step |
| `--size` | 512 | Side of the square training image |
| `--lr` | 0.002 | Peak learning rate |
| `--workers` | 6 | Processes that build scenes |
| `--backgrounds` | none | Folder of photos to mix in |
| `--val-every` | 1000 | Steps between validations |
| `--resume` | off | Continue from `last.pt` |
| `--model` | defaults | Network settings as `key=value`: `widths=16,32,64,128`, `depths=1,1,2,1`, `neck=48`, `fpn=false`, `head_depth=2`, `act=relu/leakyrelu/relu6/silu/hardswish/gelu`, `block=basic/repvgg/inverted/convnext`, `attention=none/se/coord`, `norm=batch/group` |
| `--ema` | 0 (off) | Keep a smoothed copy of the weights (e.g. `0.999`); checkpoints then hold the smoothed weights for evaluation and the raw ones for resuming |
| `--data` | none | Changes to the training scenes as `key=value`, using any name in `TRAIN` in `scene.py`, e.g. `cast_shadow=0.3 cast_kinds=edge,blinds`. A misspelt name stops the run |
| `--quad-gain` | 5.0 | Weight of the corner-step loss |

Each run writes `last.pt`, `best.pt`, `log.csv`, the TensorBoard log, `preview.png`, and `config.json`: the full command, the git commit, every setting, and the PyTorch and OpenCV versions. Checkpoints also store the network settings, so a changed network loads back correctly.

`runs/cpu_smoke/best.pt` is the checkpoint from the short CPU run described in `05-results.md`. It is there so the evaluation scripts can be tried straight away. It is not the final model.

### Evaluation rows

| Row | What it is |
|---|---|
| `opencv` | The frozen baseline: default settings with sub-pixel refinement |
| `opencv_border0` | The same with the frame rule off |
| `opencv_border0+edges` | The same, then our edge polish on its corners |
| `opencv_border0+rejected` | The same plus rejected squares, scored at candidate level |
| `opencv_apriltag` | OpenCV with AprilTag-style quad detection |
| `cnn` | Network, snapping, edge polish, reader |
| `cnn_subpix` | Network with OpenCV's sub-pixel polish instead (this and the next two rows need `--ablate`) |
| `cnn_raw` | Network and snapping, no polish |
| `cnn_raw_no_snap` | Network's rough corners only |

The columns: precision, recall with its error bar, strict recall (corner error under 15% of the side), median and 95th-percentile corner error in px, and time per image on the machine it ran on.

## 8. Datasets

| Name | Made by | Size | Content | Used for |
|---|---|---|---|---|
| `synthetic_v1` | old `03_make_dataset.py` (commit `381ee1e`), seed 0 | 200 images 640x480, 1200 markers | Clean, grey background, size skew | The frozen baseline; the frame diagnosis |
| `synthetic_v2` | `03_make_dataset.py`, seed 0 | 200 images 1920x1080, 1200 markers | Clean, grey background | Baseline on fair sizes; reader tests |
| `test_clean` | `10_make_testsets.py`, seed 1001 | 300 images 1280x720 | Sharp markers, busy backgrounds, real poses | Is anything broken? |
| `test_hard` | seed 1002 | 300 images 1280x720 | Every degradation at random | Overall robustness |
| `test_edge` | seed 1003 | 300 images 1280x720 | Sharp markers pushed against the frame | The frame question, with enough markers per bin |
| `test_shadow` | seed 1004 | 300 images 1280x720 | Sharp markers, each with a shadow thrown across it: a hard edge, blind slats or leafy blotches | Shadows, including two kinds the network never trained on |
| `dev_clean`, `dev_hard`, `dev_edge`, `dev_shadow` | seeds 1101 to 1104 | as the matching test set | The same recipes as the test sets | **Every decision and every bit of tuning.** The test sets are only for reporting |
| sweeps | `11_evaluate.py --sweep`, seeds 3000+ | 60 scenes of 5 markers per level | One condition changed at a time | Robustness curves |
| validation | inside `09_train.py`, seed 2001 | 80 scenes | Half clean, half hard | Picking the best checkpoint |
| training | `SceneStream` | endless | `TRAIN` settings | Training |

`data/` is not in git. v2 and the test sets are rebuilt by their scripts. v1 needs the generator as it was at commit `381ee1e`, so keep the existing folder; if it is lost, check out that commit, run its `03_make_dataset.py`, and copy the folder back.

All sets hold only markers that are fully in view, so a miss is always the detector's fault.

`labels.json` layout:

```
{
  "meta":   {"seed": ..., "canvas": [w, h], "settings": {...}, "opencv": "5.1.0", ...},
  "images": {"00000.png": [{"corners": [[x, y] x4], "id": 12, "tilt": 31.5, "occluded": 0.0}, ...]}
}
```

## 9. How to

**Add a detector.** Write a class with `detect(image)` that returns markers in the shared format. Add it to `build_detectors` in `11_evaluate.py`. Nothing else changes.

**Add a degradation.** Add a setting to `TRAIN` in `scene.py`, set its "off" value in `CLEAN`, apply it in `light` or `camera`, and add a line to `SWEEPS` in `11_evaluate.py`.

**Change what the network outputs.** Change `encode` in `targets.py`, the head in `markernet.py`, the loss, and `decode_heads`. Then run `08_check_targets.py` before training anything.

**Run an experiment.** Write the prediction. Train with a new `--out`. Evaluate on the same test sets. Add a row to `05-results.md` with the commit and the command.

**Redraw the figures with your own results.** `python scripts/14_make_figures.py --eval outputs/eval --log runs/v0/log.csv --weights runs/v0/best.pt`. Without arguments it redraws them from the smoke-run numbers stored in `docs/figures/data/`.

**Use the detector in your own code.**

```python
import cv2
from src.detectors.cnn import CNNDetector

detector = CNNDetector("runs/v0/best.pt")
image = cv2.imread("photo.jpg", cv2.IMREAD_GRAYSCALE)
for marker in detector.detect(image):
    print(marker["id"], marker["score"], marker["corners"])
```

## 10. When something goes wrong

| Symptom | Likely cause |
|---|---|
| `ModuleNotFoundError: src` | The script was not run from the project root |
| `imread` returns `None`, crash later | Wrong path. `imread` does not raise |
| Baseline recall differs from 0.963 / 0.989 | A different OpenCV version. The frame rule changed in 4.12 |
| `torch.cuda.is_available()` is False on the PC | CPU-only PyTorch. Reinstall with the CUDA index (see `requirements-train.txt`) |
| Training starts slowly or hangs on Windows | Too many workers. Try `--workers 2` |
| Loss falls but validation recall is 0 | Thresholds too high for an early model. Normal in the first few hundred steps |
| `08_check_targets.py` no longer prints 1.0000 | `targets.py` and `decode_heads` disagree. Fix before training |
| Every corner off by about 1.5 px | The half-pixel rule was dropped in `to_grid` or `to_image` |

## 11. Words used in this project

| Word | Meaning |
|---|---|
| Candidate | A marker-shaped quad, before its id is read |
| Cell | One square of the marker's 6x6 grid; also one position in the network's output maps |
| Corner error | Mean distance between predicted and true corners, in px |
| Focal loss | A loss that pays less attention to easy background |
| Frame | The edge of the image |
| Heatmap | A map that is bright where something is |
| Homography | The 3x3 matrix that maps a flat surface to its image |
| Ignore region | Part of an image that is left out of the loss |
| Oracle test | Testing one stage by giving it perfect input |
| Polish | Making corners more precise after the network |
| Precision | Of the detections, the share that are real markers |
| Quiet zone | The white margin around a marker |
| Recall | Of the real markers, the share that were found |
| Snap | Moving a rough corner onto the nearest corner peak |
| Standard error | How far a measured share is likely to be from the true one: sqrt(p(1-p)/n) |
| Strict recall | Recall where the quad must also be the right size and shape |
| Stride | How many image pixels one output cell covers |
