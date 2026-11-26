# The CNN detector: the options, the choice, and how it works

Written 26 Nov 2026. This page explains what was built in `src/models/`, `src/data/scene.py`, `src/data/targets.py` and `src/detectors/cnn.py`, and why.

## 1. What the detector has to deliver

These come from the brief and from your own measurements.

| # | Need | Where it comes from |
|---|---|---|
| R1 | 4 corners per marker | Your decision: corners allow pose and a direct comparison with OpenCV |
| R2 | Corners good to about 0.5 px on markers under 40 px, after polishing | Your corner-noise test: reading starts to fail at 1 px on small markers |
| R3 | Markers from 20 to 200 px in one image | The size range of your datasets |
| R4 | Its own way of saying "not a marker" | A network has no decoding filter built in |
| R5 | About 20 FPS on a Jetson Orin Nano | The brief |
| R6 | Works near the frame, in poor light, blurred, partly covered | Where an outline-based detector is weakest |
| R7 | Simple enough to explain and to train in two weeks | The brief values method over score, and the PC goes on 22 Dec |

## 2. The options

| | Approach | How it works | Good | Bad |
|---|---|---|---|---|
| A | Box detector, then a corner network, then a reader | Three networks in a row. This is DeepArUco++: YOLOv8 finds boxes, a second network refines 4 corners on each crop, a third reads the bits | Proven on hard lighting. Each stage is simple | Three models to train and explain. Time grows with the number of markers. The box stage throws away corners and then has to find them again |
| B | Off-the-shelf pose detector (YOLO-pose with 4 keypoints) | One network gives a box and 4 keypoints | Working in a day | Little to analyse: the design choices are someone else's. Keypoint order has the trap in section 4. AGPL licence |
| C | Centre heatmap + steps to the 4 corners | The plan in your lesson notes. A bright spot per marker, and from that spot 4 arrows to the corners | One pass, no anchors, no box overlap rules. Easy to explain | Two traps (section 4): corner order, and precision from far away |
| D | Corner heatmap + grouping | Find every corner on its own, then work out which 4 belong together | Corners are found where they are, so they are precise | Grouping is the hard part. One hidden corner loses the marker |
| **E** | **C and D together** | **Centre spot and arrows give rough corners. A second heatmap of corners makes them precise** | **Precise like D, grouped like C. A hidden corner falls back to the arrow** | **Two heatmaps to train. A little more decoding code** |
| F | Segment the marker area, then fit a quad | Paint marker pixels, then use contours as OpenCV does | Tolerant to lighting | Back to needing one clean outline, the weakness we want to avoid |
| G | Transformer that outputs a set of quads (DETR style) | Predicts all markers at once | Elegant | Slow to train, heavy for the Jetson, poor on small objects |

**The choice is E.** It is your own plan (C) with one extra output that fixes its weak point. It meets R1 to R7 with a single small network, and each part can be switched off to measure what it adds. That last point matters for the report.

A (DeepArUco++) is the nearest published method and the right one to cite and compare ideas with. The difference to argue: one pass against three, and corners found in the full image and not on a crop.

## 3. The detector in one picture

![The detector pipeline](figures/fig_pipeline.png)

*Figure 1. One pass of the network gives four maps. Plain code turns them into markers.*

The same as text:

```
grey image  H x W
     |
  network (one pass)
     |
 four maps, each H/4 x W/4
     |-- centre   1 map    bright spot at each marker's middle
     |-- quad     8 maps   from that spot: the step to each of the 4 corners (rough)
     |-- corner   1 map    bright spot at every marker corner
     |-- sub      2 maps   from a corner spot: the last fraction of a cell (fine)
     |
 plain code
     1. peaks in centre           -> one candidate per marker, with a score
     2. add the quad steps        -> 4 rough corners
     3. snap to nearest corner peak + sub step -> 4 sharp corners
     4. drop doubles
     5. polish: fit a line to each side of the border, cross the lines (optional)
     6. reader: border check, bits -> id, and which corner is really the top-left
     |
 [{"corners": (4, 2), "id": int, "score": float}, ...]   same format as the OpenCV wrapper
```

## 4. Two traps in the simple plan, and how they are avoided

### Trap 1: which corner is first?

**The problem.** Your labels list corners from the marker's own top-left. To predict that order, the network would have to read the bit pattern, because the black border looks the same from all four sides. On a small or blurred marker it can't.

**What goes wrong.** Take a square with corners 10 px from its centre. If the network can't tell which corner is "first", the answer that makes the average error smallest is the average of the 4 possibilities, which is the centre itself. All 4 predicted corners slide towards the middle. The loss looks fine and the quads are useless.

In symbols: put the centre at the origin and call the true first corner $\mathbf{c}$. The four corners are $\mathbf{c}, R\mathbf{c}, R^2\mathbf{c}, R^3\mathbf{c}$, where $R$ is a quarter turn. If all four are equally likely to be "first", the prediction $\mathbf{p}$ with the smallest expected squared error is their mean:

$$\mathbf{p}^\ast = \frac{1}{4}\sum_{k=0}^{3} R^k \mathbf{c} = \mathbf{0}$$

because four quarter turns of any vector cancel. The same holds for each of the 4 outputs.

![The corner order trap](figures/fig_corner_order.png)

*Figure 2. Left: asked for the marker's own first corner, a network that can't read the pattern does best by answering "the middle". Right: with any starting corner allowed, the four outputs can stay on the four corners.*

**The fix.** The loss compares the prediction with the label under all 4 starting corners and keeps the best (`quad_loss` in `src/models/losses.py`):

$$L_{\text{quad}} = \frac{1}{s}\ \min_{r \in \{0,1,2,3\}}\ \frac{1}{8}\sum_{k=0}^{3} \big\lVert \mathbf{p}_k - \mathbf{g}_{(k+r) \bmod 4} \big\rVert_1$$

where $\mathbf{p}_k$ are the predicted corners, $\mathbf{g}_k$ the labelled ones and $s$ the marker side. The network is free to pick any starting corner, as long as the 4 go round in order. The reader then finds the real top-left, as it already does for you: `turns` in `match_bits` is exactly that, and `CNNDetector` rolls the corners by it.

This fits your two evaluation levels. Candidate level already takes the best of 4 rotations. Final level uses the order after reading.

### Trap 2: pointing at a corner from far away

**The problem.** On a marker of side $s$ the centre is $s/\sqrt{2}$ from each corner: 141 px for a 200 px marker. An arrow that is 1% off misses by 1.4 px. Your noise test says small markers need 0.5 px.

**The fix.** The arrow only has to land close. A second heatmap marks corners where they are, and the `sub` maps give the position inside the cell. Each rough corner moves to the nearest corner peak within a radius $\rho = \max(4\ \text{px},\ 0.25\,s)$ (`snap` in `src/detectors/cnn.py`). A quarter side is generous for a rough guess and still under half the distance to the marker's next corner. If no peak is found, the rough corner is kept, so a covered corner does not lose the marker.

**A third step for the last fraction of a pixel.** `polish_edges` in `src/decoding/polish.py` finds the dark-to-bright step along each side of the border, fits a line per side and crosses the lines. On clean synthetic markers it brings corners that start 2 px off to under 0.1 px, where OpenCV's `cornerSubPix` leaves small markers still about 2 px off (table in `docs/01-problem-review.md`, section 11). The polish is a flag (`polish="edges"`, `"subpix"` or `None`), so its effect can be measured.

So the network's job is to get each corner within about 2 px. The polish does the rest.

## 5. Each part in more detail

### 5.1 The network (`src/models/markernet.py`)

- **Input:** one grey channel, scaled so mid-grey is 0. Any size that divides by 32. Colour adds nothing for a black and white marker.
- **Body:** five halvings, widths 16, 24, 48, 96, 160. Each stage is one shrinking layer plus residual blocks (two 3x3 layers with a skip connection). At 1/32 resolution each cell can draw on a window of about 590 px (less in practice), enough to take in a whole 200 px marker.
- **Neck:** the coarse maps are enlarged step by step and added to the finer ones. Coarse maps know *what* (is this a marker), fine maps know *where*.
- **Heads:** two small branches at 1/4 resolution: one for the two heatmaps, one for the steps.
- **Size:** 1.83 million parameters, about 7 MB.

Plain 3x3 layers and ReLU are used on purpose. They are what TensorRT on a Jetson runs best, and there is nothing exotic to explain.

**Why 1/4 resolution output.** Two markers need different centre cells. A 20 px marker is 5 cells wide at 1/4, which is enough. At 1/8 it would be 2.5 cells and corners of small markers would start to share cells.

### 5.2 From labels to targets (`src/data/targets.py`)

- **Half-pixel rule again.** Pixel centres are whole numbers in the image and in the output map. With a cell size of 4 px, an image position $x$ and its position $u$ in cells are related by

$$u = \frac{x + 0.5}{4} - 0.5, \qquad x = 4\,(u + 0.5) - 0.5$$

  Cell 0 covers pixels 0 to 3, so its centre is at $x = 1.5$, and the formula gives $u = 0$. Dropping the two halves shifts every corner by 1.5 px.
- **Heatmaps.** The exact cell is 1. Around it, a bump that fades out:

$$Y(u, v) = \exp\!\left(-\frac{(u - u_0)^2 + (v - v_0)^2}{2\sigma^2}\right), \qquad \sigma_{\text{centre}} = \max(0.7,\ 0.05\,s_c), \quad \sigma_{\text{corner}} = \max(0.6,\ 0.02\,s_c)$$

  with $s_c$ the marker side in cells. Bigger markers get a wider centre bump; corner bumps stay tight.
- **Quad steps.** At the centre cell and its 8 neighbours: the 4 steps to the corners, in units of 16 cells so the numbers stay near 1. The neighbours are included so a peak that lands one cell off still gives the right corners.
- **Ignore mask.** Markers cut by the frame, or squashed below 8 px on one side, are blanked out. The network is neither rewarded nor punished there. Forcing "no marker" on a marker that is 80% visible would teach it something false.

![Targets](figures/fig_targets.png)

*Figure 3. An input image, and the two heatmap targets drawn over it. The green lines in the middle panel are the 4 corner steps stored at each centre.*

### 5.3 The loss (`src/models/losses.py`)

- **Heatmaps: focal loss.** A 512x512 image has 16,384 output cells and perhaps 3 marker centres. Plain cross-entropy would be dominated by easy background. With $p$ the predicted brightness of a cell, $Y$ its target and $N$ the number of markers:

$$L_{\text{heat}} = -\frac{1}{N}\sum_{\text{cells}} \begin{cases} (1-p)^{2}\,\log p & Y = 1 \\ (1-Y)^{4}\,p^{2}\,\log(1-p) & \text{otherwise} \end{cases}$$

  The factor $(1-p)^2$ or $p^2$ turns down cells that are already right. The factor $(1-Y)^4$ turns down the penalty for being bright right next to a true peak.
- **Quad: absolute error, best of 4 starting corners, divided by the marker side.** Dividing by the side makes it "error as a share of the marker", so a 200 px marker does not drown out a 20 px one.
- **Sub: absolute error** at corner cells.
- **Total:** $L = L_{\text{centre}} + L_{\text{corner}} + 5\,L_{\text{quad}} + L_{\text{sub}}$. The weight of 5 puts a 2% corner-step error on the same footing as the heatmap terms. It has not been tuned.

### 5.4 Training data (`src/data/scene.py`)

Every image is new. The network never sees the same one twice, so it can't memorise.

| What varies | Range | Why |
|---|---|---|
| Background | Drawn clutter, or photos from a folder | Markers are never on flat grey in real life |
| Distractors | Dark squares, frames, checkerboards, random bit grids, text | Things that look a bit like markers, to keep false positives down |
| Size | 14 to 220 px, log-uniform | Slightly wider than the test range |
| Pose | Real 3D tilt up to 65°, any spin, near or far camera | Replaces corner jitter |
| Quiet zone | 0.6 to 2 cells | Printed margins differ |
| Ink and paper | Black 0 to 70, white 160 to 255 | Faded prints, grey paper |
| Light | Gradient, shadow with a soft edge, glare | The classic OpenCV failure cases |
| Cover | A strap, a blob or a covered corner on 1 in 4 markers | Broken outlines |
| Camera | Focus blur, motion blur, noise, JPEG | Sensor and lens |
| Frame | 1 in 4 markers may hang over the frame | Markers entering the view |

Test sets use the same generator with other seeds and with fixed settings saved in `labels.json`.

![Training scenes](figures/fig_scenes.png)

*Figure 4. Three training scenes. Solid outlines are labelled markers. The dashed one hangs over the frame and is ignored.*

### 5.5 After the network (`src/detectors/cnn.py`)

- **Peaks:** a cell that beats its 8 neighbours and a threshold. No box-overlap rules are needed.
- **Doubles:** two quads whose centres are closer than half a side are the same marker. The more confident one stays.
- **Reader:** your `decoder.py`, plus one check: the 20 border cells must be black (at most 4 wrong). This is the detector's main filter against false positives.

## 6. Will it run at 20 FPS on a Jetson Orin Nano?

It could not be measured here, so this is an argument, not a result.

| Input | Operations (GFLOPs) | Compared with YOLOv8n at 640x640 |
|---|---|---|
| 640 x 480 | 6.1 | 0.7x |
| 1280 x 720 | 18.4 | 2.1x |
| 1920 x 1088 | 41.6 | 4.8x |

YOLOv8n needs 8.7 GFLOPs at 640x640. Published measurements on the Orin Nano 8GB with TensorRT at half precision put it at about 4.4 ms ([benchmark repo](https://github.com/hokwangchoi/jetson-orin-nano-benchmarks)) to 7 ms ([NVIDIA forum](https://forums.developer.nvidia.com/t/benchmarck-int8-similar-to-fp32-on-yolov8-from-ultralytics/276023)) per image.

![Operations by input size](figures/fig_cost.png)

*Figure 5. The network is fully convolutional, so its cost is proportional to the number of pixels.*

If time grows with the operation count $F$:

$$t \approx t_{\text{YOLOv8n}} \times \frac{F}{8.7\ \text{GFLOPs}} \quad\Rightarrow\quad t_{720p} \approx (4.4 \text{ to } 7) \times 2.1 = 9 \text{ to } 15\ \text{ms}, \qquad t_{1080p} \approx (4.4 \text{ to } 7) \times 4.8 = 21 \text{ to } 34\ \text{ms}$$

The budget for 20 FPS is 50 ms. That leaves room for the polish (under 2 ms per marker on a 2-core CPU), the reader, and grabbing the frame.

**What could make this wrong.** Operation counts are not time. Large maps at 1/4 resolution move a lot of memory, which a count does not show. The honest statement for the report: "plausible by operation count, with a margin of about 2x at 720p; to be confirmed with `trtexec` on a board". `scripts/12_benchmark.py` measures time on the PC and can write the ONNX file a Jetson would load.

**If it is too slow:** halve the input (about 4x faster, loses the smallest markers) or narrow the network (experiment C6 in the plan).

## 7. What has been checked, and what has not

| Check | Result |
|---|---|
| Labels → targets → decoder gives the labels back (`08_check_targets.py`) | 707 markers, recall 1.0000, precision 1.0000, error 0.0000 px |
| Reader finds the real top-left from any starting corner | 820 of 820 |
| Border check rejects no clean marker | 0 of 820 rejected |
| Training runs, the loss falls, markers are found and read | See section 8 |
| Every part of the decoder adds something | See section 8 |
| Full training on a GPU | **Not done** |
| Real photos | **Not done** |
| Time on a Jetson | **Not done** |

## 8. First results

Full tables are in `05-results.md`. This is a **smoke run**: 4,500 steps of 8 images at 320 px on a CPU, about 45 minutes. The planned run sees about 20 times more images at 512 px. It answers "does the design work at all", not "how good is it".

![Training curves](figures/fig_training.png)

*Figure 6. The network finds markers within 1,000 steps. Its corners take longer, and were still improving when the run stopped.*

| | OpenCV, frame rule off | CNN, smoke run |
|---|---|---|
| Clean, busy backgrounds (`test_clean`), found and read | **0.999** | 0.888 |
| Hard (`test_hard`), found and read | 0.784 | 0.813 |
| Hard, marker spotted at all (candidate level) | 0.916 | **0.999** |
| Hard, nothing on the marker | **0.937** | 0.859 |
| Hard, large thing on the marker | 0.104 | **0.583** |
| Hard, tilt over 50° | **0.768** | 0.465 |
| Corner error on clean images, median | 0.24 px | **0.04 px** (the polish; OpenCV with the same polish also gets 0.04) |
| False positives after reading | 0 of about 700 | 2 or 3 of about 800 |

![Recall on the hard set by cover, tilt and size](figures/fig_conditions.png)

*Figure 7. Where each detector fails on the hard set.*

What this says about the design:

1. **Spotting works.** The network finds 99.9% to 100% of markers on every test set, with about 1% false alarms before reading.
2. **The two-stage corners work.** Rough steps alone: 4.5 px. After snapping: 0.36 px. After polish: 0.04 px.
3. **The weak link is the rough step on large and steeply tilted markers.** About 6% of quads have one corner far off, and no polish can fix that. This run trained on 320 px images, where such markers barely fit. It is the first thing to re-measure after proper training.
4. **The predicted strength is there.** With something lying across the marker, OpenCV drops to 10% and the network holds 58%.
5. **On clean images OpenCV is better,** and by a wide margin at this stage of training.

![What each part adds](figures/fig_ablation.png)

*Figure 8. Switching on one part at a time, on `test_clean`.*

## 9. Known weak points

- **Markers under about 16 px.** One output cell is 4 px. Two corners of a tiny marker can fall into neighbouring cells and their bumps merge.
- **Markers much larger than 220 px.** Not in the training range. Running a second pass on a half-size image would catch them.
- **Two markers touching.** Their corner peaks are close, and a corner can snap to the neighbour's. The quarter-side limit on snapping reduces this.
- **Heavy blur and covered sides.** The polish needs to see the edge. It ignores probes with no clear step and rejects corners that move more than 15% of the side, but a side that is mostly covered keeps the network's guess.
- **Lens distortion.** The polish assumes straight sides. On a wide-angle lens they are slightly curved.
- **Other dictionaries.** Trained on 4x4 patterns only. A 6x6 marker has the same border, so it may still be found, but this is untested.

## 10. Where things are

| File | What it does |
|---|---|
| `src/data/scene.py` | Scene generator: backgrounds, poses, pasting, light, camera |
| `src/data/targets.py` | Labels to training targets, and the cell/pixel conversion |
| `src/data/stream.py` | Endless stream of scenes for the training loop |
| `src/models/markernet.py` | The network |
| `src/models/losses.py` | Focal loss, best-of-4 corner loss |
| `src/detectors/cnn.py` | Peaks, snapping, reader, the `CNNDetector` class |
| `src/decoding/polish.py` | Corner polish: line fit along the border, and OpenCV's sub-pixel method for comparison |
| `src/detectors/opencv_variants.py` | OpenCV with chosen settings, same interface |
| `src/evaluation/report.py` | Recall per bin, strict recall, paired comparison, precision-recall curve |
| `scripts/07_frame_effect.py` | Explains the OpenCV misses near the frame |
| `scripts/08_check_targets.py` | Round-trip test of targets and decoder |
| `scripts/09_train.py` | Training |
| `scripts/10_make_testsets.py` | `test_clean`, `test_hard`, `test_edge` |
| `scripts/11_evaluate.py` | All detectors on a dataset, or robustness sweeps |
| `scripts/12_benchmark.py` | Parameters, operations, time, ONNX |
| `scripts/13_corner_polish.py` | Corner polish compared on corners with known error |
| `scripts/14_make_figures.py` | Redraws every figure in `docs/figures/` |

## 11. Sources

- Jetson timings for YOLOv8n: https://github.com/hokwangchoi/jetson-orin-nano-benchmarks and https://forums.developer.nvidia.com/t/benchmarck-int8-similar-to-fp32-on-yolov8-from-ultralytics/276023
- R. Berral-Soler et al., "DeepArUco++: Improved detection of square fiducial markers in challenging lighting conditions", Image and Vision Computing, 2024. https://arxiv.org/abs/2411.05552
- X. Zhou, D. Wang, P. Krähenbühl, "Objects as Points", 2019 (centre heatmap, and snapping regressed keypoints to heatmap peaks). https://arxiv.org/abs/1904.07850
- H. Law, J. Deng, "CornerNet: Detecting Objects as Paired Keypoints", 2018 (the focal loss used here). https://arxiv.org/abs/1808.01244
- OpenCV source, `modules/objdetect/src/aruco/aruco_detector.cpp`, tags 4.11.0 and 4.12.0.
