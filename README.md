# ArUco detection with a small CNN, compared against OpenCV

A deep-learning detector for ArUco `DICT_4X4_50` markers, with the evaluation needed to compare it fairly against OpenCV's detector.

One small network finds every marker and its four corners in a single pass. Plain code then sharpens the corners, and a second, much smaller network reads the id. Everything is trained on synthetic pictures and scored against labels that never came from OpenCV.

> **Status on 28 November 2026: work in progress.** The numbers below come from the development sets (synthetic pictures, used for every decision) and from one small real-camera test. Final numbers on fresh test sets, a recorded set of real pictures and a timing on a Jetson are still to come. See [Limits and what is left](#limits-and-what-is-left).

**On this page:** [Results so far](#results-so-far) · [The task](#the-task) · [How the detector works](#how-the-detector-works) · [The development sets](#the-development-sets) · [What the measurements show](#what-the-measurements-show) · [Limits and what is left](#limits-and-what-is-left) · [Run it](#run-it) · [What is here](#what-is-here)

## Results so far

![Markers found and read on the six development sets](docs/figures/fig_dev_recall.png)

*Share of markers found and read with the right id, on six development sets of 300 pictures each. OpenCV is shown with its frame rule off, the best of the three OpenCV settings in the table (section 1 below explains the rule). One standard error is at most 0.012.*

| Detector | clean | near the frame | hard | shadow | pages | small |
|---|---|---|---|---|---|---|
| OpenCV, default settings | 0.974 | 0.819 | 0.731 | 0.547 | 0.739 | 0.336 |
| OpenCV, frame rule off | 0.999 | 0.999 | 0.744 | 0.556 | 0.739 | 0.338 |
| OpenCV, AprilTag mode | 0.984 | 0.943 | 0.729 | 0.281 | 0.608 | 0.167 |
| **CNN (`v2`, learned reader)** | **1.000** | **1.000** | **0.987** | **0.999** | **0.991** | **0.959** |
| Markers in the set | 1,798 | 1,800 | 1,797 | 1,798 | 1,986 | 1,800 |

- **On clean pictures the two are level.** With its frame rule off, OpenCV misses about 1 marker in 1,000, so there is nothing left for a network to gain there.
- **The CNN is ahead wherever the marker's outline is damaged:** blur, something lying across the marker, a shadow, a very small marker, or markers printed close together.
- **No wrong ids.** On the roughly 11,000 markers of the six sets the CNN read none with the wrong id, and raised 2 false alarms on background.
- **Corners and pose are as precise as OpenCV's can be made.** The median rotation error is 0.09° against 0.35° for OpenCV. That gain belongs to the corner polish, not to the network: OpenCV's corners with the same polish also give 0.09°.
- **On a real camera** (37 frames, 161 markers) OpenCV read 104 markers and the first network 110. A network retrained on what that test showed was missing read 147.
- **Size:** 1.83 million parameters and 18.4 GFLOPs for a 1280x720 picture, plus a reader of 109,000 parameters.

## The task

The brief asks for a deep-learning detector for ArUco markers of the 4x4_50 dictionary, an analysis of how it performs, and a comparison with OpenCV's detection. It should be plausible at about 20 FPS on a Jetson Orin Nano. Method and analysis count for more than beating OpenCV. The full text is in [`notes/lessons/project-brief.md`](notes/lessons/project-brief.md).

The choices made here:

- **Corners, not boxes.** The detector gives 4 ordered corners and an id per marker, so a pose can be worked out and the comparison with OpenCV is direct.
- **Two levels of "found".** *Found*: a quad in the right place. *Found and read*: also the right id. Every table on this page uses the second, stricter level.
- **Labels are the corners the generator drew**, never OpenCV's output. Labelling with OpenCV would hide every marker OpenCV misses.
- **The evaluation came first.** A scorer with its own tests and a frozen, explained OpenCV baseline were finished before any network was trained.
- **One change per experiment**, with the prediction written down before the run. Changes are judged against the spread between two runs that differ only in their random seed.
- **Decisions on development sets.** Fresh test sets will be drawn for the final numbers.

## How the detector works

![The detector: one network pass, then plain code](docs/figures/fig_pipeline.png)

1. **Network** (`src/models/markernet.py`). A grey picture goes in. Four maps come out at a quarter of the resolution: a spot at each marker's centre, rough steps from the centre to the 4 corners, a spot at every corner, and the corner's exact place inside its cell.
2. **Plain code** (`src/detectors/cnn.py`). Take the centre peaks, add the steps, move each rough corner onto the nearest corner peak, drop doubles.
3. **Corner polish** (`src/decoding/polish.py`). Fit a line to each side of the black border and cross the lines. On the hard set this takes the median corner error from 0.23 px to 0.11 px (`v0`). OpenCV's own corners are 0.38 px off there.
4. **Reader** (`src/decoding/learned.py`). The marker is flattened to a 32x32 crop. A small network says how white each cell is and whether this is a marker at all. The id is accepted only when one pattern of the dictionary is a clear winner.

Two details that shaped the design:

- **The network cannot know which corner is first.** The black border looks the same from all four sides. So the loss accepts any starting corner (the best of 4), and the reader recovers the true top-left from the bit pattern.
- **Every part after the network can be switched off**, so what each part adds can be measured (`scripts/11_evaluate.py --ablate`).

The full design, with the options that were turned down, is in [`docs/03-detector-design.md`](docs/03-detector-design.md).

## The development sets

![One typical picture from each development set](docs/figures/fig_dev_sets.png)

*One typical picture from each set: the one whose share of markers read by OpenCV is nearest the whole set's. Solid outline: OpenCV reads the marker. Dashed: it does not. Each panel is 640x360 px cut from a 1280x720 picture, except "near the frame", which is the whole picture.*

| Set | Folder | What is in it |
|---|---|---|
| clean | `dev_clean` | Sharp, evenly lit markers of 20 to 200 px on busy backgrounds |
| near the frame | `dev_edge` | The same, pushed up against the edge of the picture |
| hard | `dev_hard` | Every effect of the training generator at random strength: focus and motion blur, noise, JPEG, faded ink, uneven light, glare, something lying across 1 marker in 4, tilt up to 65° |
| shadow | `dev_shadow` | Sharp markers, each with a shadow thrown across it: a hard edge, blind slats or leafy blotches |
| pages | `dev_page` | White pages of markers set close together, the smallest 8 to 48 px, with the blur of a real lens |
| small | `dev_small` | Markers on their own, 8 to 20 px, with the blur of a real lens |

All pictures are synthetic, drawn by `src/data/scene.py` with seeds kept apart from the training seeds. Every marker is fully in view, so a miss is always the detector's fault.

## What the measurements show

### 1. OpenCV's default settings lose markers near the frame

![Evidence for the frame rule](docs/figures/fig_frame_evidence.png)

OpenCV's default detector missed 44 of 1,200 markers on the first clean set, all of them near the edge of the picture. The cause is its `minDistanceToBorder` rule. Since version 4.12 the rule is applied to the largest square found around a marker: the outline of its white margin or of the ring around that, 1.33 to 1.67 times the marker's size. When that square comes within 3 px of the frame, the marker inside it is dropped without being read. A model of this rule predicted all 44 misses and all 1,156 hits (`scripts/07_frame_effect.py`).

Setting `minDistanceToBorder` to 0 removes the loss: 0.819 becomes 0.999 on the near-the-frame set. Every comparison on this page uses that stronger OpenCV, so the CNN is not given credit for a setting.

### 2. One condition at a time: where each detector wins

![One condition made worse at a time](docs/figures/fig_v0_sweeps.png)

*Clean scenes with one thing made worse, about 300 markers per row. The CNN in this figure is `v0`, the first trained network.*

- **The CNN holds up when the outline breaks.** With a cover of 0.2 of the marker's side OpenCV reads 0.097 and the CNN 0.770. With 15 px of motion blur it is 0.145 against 0.687.
- **The reason is how each one works.** OpenCV needs one closed outline around the marker, so anything that cuts the outline loses the marker. The network finds the centre and each corner separately, and gets worse gradually.
- **Noise and steep tilt are a tie.** OpenCV is slightly ahead at very low contrast (30 grey levels between paper and ink: 0.916 against 0.886). That is outside the range the network trained on, which is 90 grey levels and up.

### 3. Training data and the reader moved the score. The network's design did not

![What each change added on the four harder sets](docs/figures/fig_dev_steps.png)

*Each step changes one thing in the recipe. `v0` was not scored on the two newer sets.*

| Run | What changed | clean | near the frame | hard | shadow | pages | small |
|---|---|---|---|---|---|---|---|
| `v0` | First GPU run: 30,000 steps on fresh synthetic scenes | 1.000 | 0.999 | 0.939 | 0.872 | n/a | n/a |
| `v1` | + shadows thrown across markers in training | 1.000 | n/a | 0.939 | 0.925 | 0.640 | 0.688 |
| `v2` | + pages and small markers in training | 1.000 | 1.000 | 0.939 | 0.925 | 0.906 | 0.848 |
| `v2`, learned reader | The plain reader replaced by a small network | 1.000 | 1.000 | 0.987 | 0.999 | 0.991 | 0.959 |

*Two smaller differences between the rows. `v1` and `v2` are scored with two decoding settings that were fixed after the live test (section 6); on `v1` they add 0.027 on the pages set and change nothing else. `v2` reads its training scenes from a bank of scenes drawn once, where `v1` drew fresh ones; a short bank run of the `v1` recipe came within 0.004 of `v1` on the hard and shadow sets.*

- **Network parts and longer training made no measurable difference.** Eight short runs each changed one part: two activations, three block types, attention, weight averaging, larger training crops. On the hard set every one landed between 0.935 and 0.939, the same as two runs that differed only in their seed. Changing only the seed moved the shadow set by 0.011, so nothing smaller than that counts. Training twice as long gave nothing either.
- **Shadows in training (`v1`).** In matching short runs the shadow set rose by 0.064, and the share of shadowed markers the network failed to find fell from 7.9% to 0.1%.
- **Pages and small markers in training (`v2`).** This came out of the real-camera test in section 6. In matching short runs the pages set rose from 0.649 to 0.898 and the small set from 0.681 to 0.842. The hard and shadow sets did not move.
- **A learned reader.** Once the network found nearly every marker, what was left was reading. On the same `v2` weights the learned reader lifts the hard set from 0.939 to 0.987 and the small set from 0.848 to 0.959.
- **Wider training helped. Harder training did not.** Stretching the brightness and tilt ranges all at once cost 0.053 on the shadow set. Adding the kinds of scene that were missing is what worked.

### 4. Wrong ids are the failure that matters most

A missed marker costs one frame. A marker read as the wrong id hands a wrong pose to whatever uses it. Once the network could find small markers, the plain readers began to guess:

| Reader | Wrong ids, pages set | Wrong ids, small set | Background shapes in real frames read as a marker (of 615) |
|---|---|---|---|
| Adaptive threshold (plain code) | 15 | 12 | 21 |
| Soft decoding (plain code) | n/a | n/a | 8 |
| Learned reader | 0 | 0 | 0 |

*Wrong ids: the same network (`b_page_small`, the short run of the `v2` recipe) read by each reader. Last column: 615 background quads cut from the live frames, given to each reader.*

A marker of 10 px has cells under 2 px wide, and a threshold turns their blur into bits. The learned reader also gives a marker score. Its settings are chosen on held-out crops: no mistake there first, then the strictest settings that keep nearly all the reads.

### 5. Pose is decided by the corner polish

| Detector | Rotation error, median | 95th percentile | Position error, median (% of distance) | Flipped |
|---|---|---|---|---|
| OpenCV, frame rule off | 0.35° | 4.35° | 0.41% | 3.6% |
| OpenCV, frame rule off + our polish | 0.09° | 0.83° | 0.03% | 1.1% |
| CNN (`v0`) | 0.09° | 0.95° | 0.03% | 1.0% |
| CNN without the polish | 0.43° | 21.0° | 0.17% | 6.5% |

*`dev_pose`: markers at a known pose, the 1,029 that every detector found. `v2` gives the same 0.09°.*

The pose is as good as the corners, and the polish makes the corners. It is not a deep-learning result, and it is credited to the polish here.

### 6. A real camera showed what the training scenes lacked

![The 37 frames of the live test](docs/figures/fig_live_frames.png)

*37 frames kept from a live test: a MacBook camera at 1280x720, markers shown on a phone screen. The 161 markers were labelled by fitting the known layout of the phone's picture to each frame, so markers nobody read are counted too. Left: the first test. Right: the same frames replayed.*

- **The first test was a tie overall, but not by size.** OpenCV read 104 and the CNN 110 of 161 (p = 0.39). From 24 px up the CNN read 82 of 87 and OpenCV 71. Under 16 px the CNN read none of 36 and OpenCV 6.
- **The misses were finding, not reading.** For 43 of the CNN's 51 misses there was no quad at all. The phone's picture redrawn by computer, with no camera involved, failed in the same way. So the cause was the training data: no marker under 14 px, hardly any closer than 0.9 of a side to its neighbour, and no white pages.
- **Two fixes followed.** Feeding the decoder perfect network outputs showed that close-set markers could not be decoded at all, because of three small faults in the targets and the decoding. Fixing them took the share of right-shaped quads on close-set pages from between 0.46 and 0.85 to 1.000. Then pages and small markers went into training.
- **Replayed on the same frames,** the retrained network with the learned reader read 147 of 161, including all 16 markers of 10 to 16 px, with no wrong id at the reader's stricter setting.

Read this with care. The frames were picked by hand, come from one camera, and show markers on a lit screen. The fix was developed against these same frames, so 147 shows that the diagnosis was right, not how the detector does on footage it has never seen. The replay used the short run (`b_page_small`) with the first learned reader. `v2` has not been replayed yet.

### 7. Size and speed

| What | Measured |
|---|---|
| Detector network | 1.83 M parameters (7.3 MB), 18.4 GFLOPs at 1280x720 |
| Reader network | 109 k parameters, one 32x32 crop per marker |
| Whole detector, training PC (network on an RTX 5070 Ti) | 20 to 22 ms per picture, about half of it the corner polish on the processor (`v0`, plain reader) |
| Whole detector, MacBook Air | 51 ms per frame in the live test (`v0`) |
| OpenCV, training PC (processor only) | 3 to 7 ms per picture |

Time on a Jetson Orin Nano has not been measured. By operation count the network needs 2.1 times what YOLOv8n needs at 640x640. Published TensorRT benchmarks put YOLOv8n at about 4.4 to 7 ms on that board, which scales to 9 to 15 ms against a budget of 50 ms for 20 FPS. This is an argument, not a result: operation counts are not time, and the 4.4 ms figure is GPU time alone on the 8 GB board in its fastest power mode. Sources are in [`docs/03-detector-design.md`](docs/03-detector-design.md), section 6.

## Limits and what is left

- **Development sets, not test sets.** Every setting was tuned on the sets reported here. The existing test sets were looked at during early development, so fresh ones with new seeds will be drawn for the final numbers.
- **Synthetic pictures from the training generator.** The development sets are drawn by the same generator as the training scenes, with other seeds. That flatters the network. The only real pictures so far are the 37 frames above. A recorded set with a printed sheet comes next.
- **False alarms over time are unknown.** Wrong reads per minute of video with no marker in view have not been counted. On the live frames the first network put 127 of its 245 quads on background things before reading, and the reader is what turns them down. Photo backgrounds are not in training yet.
- **Size limits.** The small set still loses 4% of its markers. Under 10 px a marker's cells are less than 2 px wide, and both finding and reading get hard. A marker wider than about 250 px is not found in one pass, because training sizes stop at 220 px. Extra passes on the picture at half and quarter size found markers up to 480 px in a first test.
- **Very low contrast** is outside the training range (section 2).
- **Some results belong to earlier networks.** The sweeps in section 2 and the timings were measured with `v0`, the wrong-id table and the live replay with the short run of the `v2` recipe. They need a rerun with the final network.
- **Seeds.** `v2` and a second seed agree within the noise. The plan is three seeds of the final recipe.
- **Speed on a Jetson** is argued from operation counts (section 7).
- **The results page is behind.** `docs/05-results.md` ends before `v1`. The later rows on this page (pages, small markers, `v2`, learned reader) are in [`docs/figures/data/dev_results.json`](docs/figures/data/dev_results.json), [`docs/07-scene-bank.md`](docs/07-scene-bank.md) and the session notes in `notes/sessions/`.

## Run it

```
python -m venv BlackswanSpace
BlackswanSpace\Scripts\activate          # macOS: source BlackswanSpace/bin/activate
pip install -r requirements.txt
```

For the network, also install PyTorch as described at the top of `requirements-train.txt`. Run every script from the project root.

The OpenCV rows need no graphics card and take about a quarter of an hour on a laptop:

```
python scripts/02_test_metrics.py                 # the scorer's own tests, 14 of 14
python scripts/10_make_testsets.py                # test and dev sets, 300 pictures each
python scripts/11_evaluate.py data/dev_clean data/dev_edge data/dev_hard data/dev_shadow data/dev_page data/dev_small
python scripts/11_evaluate.py --sweep             # one condition at a time
```

Training and scoring the CNN (about 25 minutes for `v2` and 4 for the reader on an RTX 5070 Ti):

```
python scripts/08_check_targets.py                # labels -> targets -> labels round trip
python scripts/23_make_bank.py                    # 64,000 training scenes drawn once, about 16 GB
python scripts/09_train.py --out runs/v2 --steps 30000 --bank data/bank --mix base=0.6 page=0.25 small=0.15
python scripts/24_train_reader.py --out runs/reader_r2 --steps 20000 --batch 256
python scripts/11_evaluate.py data/dev_clean data/dev_edge data/dev_hard data/dev_shadow data/dev_page data/dev_small --weights runs/v2/best.pt --cnn-only --detector both_quads=true snap_floor=2 reader=learned reader_weights=runs/reader_r2/best.pt --out outputs/eval/v2_learned_r2
python scripts/16_pose.py --make --weights runs/v2/best.pt --out outputs/eval/v2
```

`scripts/17_queue.py` holds the plans that ran these jobs unattended (`q3` and `q4`), with the comparisons and the failure breakdowns.

In your own code:

```python
import cv2
from src.detectors.cnn import CNNDetector

detector = CNNDetector("runs/v2/best.pt", both_quads=True, snap_floor=2.0,
                       reader="learned", reader_weights="runs/reader_r2/best.pt")
image = cv2.imread("photo.jpg", cv2.IMREAD_GRAYSCALE)
for marker in detector.detect(image):
    print(marker["id"], marker["score"], marker["corners"])
```

`data/`, `outputs/` and `runs/` are generated and not in git, so the trained weights are not in the repository.

The figures: `python scripts/25_readme_figures.py` redraws the result figures on this page from `docs/figures/data/dev_results.json` (the example pictures need the dev sets). `python scripts/14_make_figures.py` redraws the others.

## What is here

| Folder | Contents |
|---|---|
| `src/data/` | `scene.py` and `pages.py` draw training and test scenes. `bank.py` stores scenes drawn once. `targets.py` turns labels into what the network learns. `synthetic.py` makes the frozen baseline sets |
| `src/models/` | The network (`markernet.py`) and its loss (`losses.py`) |
| `src/detectors/` | OpenCV and the CNN behind one interface: `detect(image)` returns a list of `{"corners", "id", "score"}` |
| `src/decoding/` | The readers (4 corners in, marker id out): plain, soft and learned. The corner polish |
| `src/evaluation/` | Matching, precision, recall, corner error, recall per bin, paired comparison |
| `scripts/` | Numbered in the order they were built |
| `docs/` | Project guide, problem review, plan, detector design, decision log, results, figures |
| `notes/` | Lesson and session notes |

## Read next

- [`docs/00-project-guide.md`](docs/00-project-guide.md): the whole project in one place
- [`docs/01-problem-review.md`](docs/01-problem-review.md): what went wrong along the way and what was learned
- [`docs/02-plan.md`](docs/02-plan.md): what is left to do
- [`docs/03-detector-design.md`](docs/03-detector-design.md): how the detector works and why it was built this way
- [`docs/04-decisions.md`](docs/04-decisions.md): every decision and its reason
- [`docs/05-results.md`](docs/05-results.md): the numbers up to `v0` and the first overnight queue
- [`docs/06-live-test.md`](docs/06-live-test.md): how to run the live camera test
- [`docs/07-scene-bank.md`](docs/07-scene-bank.md): pages, small markers, the scene bank and the decoding fixes
- [`docs/08-next-steps.md`](docs/08-next-steps.md): what to do next, the corrections still to make, and improvements if time allows
