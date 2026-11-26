# The plan from here to hand-in

Written 26 Nov 2026 (day 7 of 30). The PC is sold on 22 Dec, so all training must be finished by day 24 (13 Dec).

## 1. Where the project stands

| Part | State |
|---|---|
| Labels, scorer, scorer tests | Done, trusted |
| OpenCV baseline | Done. The frame problem is now explained (`docs/01-problem-review.md`) |
| Reader (corners → id) | Done, 1200/1200 with perfect corners |
| Training data generator | **New**, `src/data/scene.py` |
| Network, loss, training loop | **New**, `src/models/`, `scripts/09_train.py` |
| Detector wrapper in your marker format | **New**, `src/detectors/cnn.py` |
| Evaluation of all detectors | **New**, `scripts/11_evaluate.py` |
| A trained network | **Not done.** Only a short CPU run exists, to prove the code works |
| Real photos | Not started |
| Report | Not started |

### What the short CPU run already showed

A 45-minute run on a CPU (details in `05-results.md`, section 9) was enough to learn four things:

1. **The design works.** The network spots 99.9% to 100% of markers on every test set.
2. **Its weak point is known.** About 6% of quads have one corner far off, almost all on large or steeply tilted markers. Small markers are fine.
3. **The predicted strength is real.** With something lying across the marker, OpenCV reads 10% and the network 58%.
4. **It does not extrapolate.** Contrast and tilt beyond the training ranges fail badly.

![Recall on the hard set by cover, tilt and size](figures/fig_conditions.png)

*Where each detector fails on the hard test set (smoke run).*

So the code is no longer the risk. The risks are now: (1) wrong corners on large and steep markers, (2) the gap between synthetic and real images, (3) running out of days before the PC goes.

## 2. Rules that make the plan hard to break

These are yours already. They are listed because every phase below leans on them.

1. **Every phase ends with a test that can fail.** If it fails, the fallback in the table is used. No phase is "done" because time passed.
2. **Test sets are made once and never looked at during tuning.** Tuning uses the validation scenes (seed 2001) inside the training script. Test seeds are 1001 to 1003, sweep seeds 3000+, training seeds are small numbers.
3. **One change per experiment, with a prediction written down first.**
4. **Every result is a new row.** Nothing is overwritten. Each row records the git commit and the command.
5. **Compare on the same markers, per bin.** Use the paired count ("only CNN found / only OpenCV found"), which `11_evaluate.py` prints.
6. **Commit and push at the end of every session.** Push weights too (see 6.3).

## 3. The phases

Days are project days. Day 7 = 26 Nov.

### Phase A. Close the baseline (days 7-8, 26-27 Nov)

| | |
|---|---|
| Goal | The OpenCV side of the comparison is final and you can explain every miss |
| Do | Run `scripts/07_frame_effect.py`. Rebuild v2 on the PC with `03_make_dataset.py`. Run `10_make_testsets.py`. Run `11_evaluate.py` on v2 and the three new test sets with no weights, which gives all the OpenCV rows |
| Passes when | Script 07 prints 44 misses explained and 1156 hits explained. v2 gives recall 0.989 (default) and 0.999 (frame rule off) |
| Why first | It is two hours of work and it removes the biggest open question from the report |
| If it fails | A different OpenCV version is installed. Check `pip show opencv-python` against `requirements.txt` |

### Phase B. First trained network (days 8-10, 27-29 Nov)

| | |
|---|---|
| Goal | A first results row for the CNN, however rough |
| Do | Install PyTorch (section 6.1). Run `08_check_targets.py`. Train: `python scripts/09_train.py --out runs/v0`. Evaluate on v2, `test_clean`, `test_hard`, `test_edge` |
| Passes when | Script 08 prints recall 1.0000 and 0 px. Every row beats the smoke run in `05-results.md`, section 9.1. On `test_clean`, strict candidate recall is above 0.97 and recall at tilt over 50° is above 0.8 (smoke run: 0.94 and 0.61) |
| Why | Everything after this is "change one thing". That needs a working starting point |
| If it fails | Large and steep markers still get a wrong corner: train on bigger images (`--size 640 --batch 16`) so they fit, and train longer. Loss does not fall at all: train on 200 fixed scenes until it memorises them; if it can't, there is a bug in targets or loss, and script 08 narrows it down |

A sensible first guess for training time is about an hour on the RTX 5070 Ti for 30,000 steps. Measure it over the first 500 steps and plan with the measured number.

### Phase C. Dissect and improve (days 8-19, 27 Nov - 8 Dec)

The detector is a chain of parts: data, backbone, neck, four heads, loss, peaks, snapping, polish, reader. Phase C takes it apart one part at a time: **remove** a part to see what it adds, **replace** it with a better version, or **add** something that's missing. Every change is one measured experiment. This phase now overlaps phase D: real images can be collected while the GPU trains.

#### C.0 Tools first (days 7-9)

| Tool | What it's for | State |
|---|---|---|
| `scripts/15_failures.py` | Sorts every marker into read / not spotted / weak peak / wrong shape / not read / wrong id, per bin, with pictures of each kind | **Done** |
| Variants as settings: `09_train.py --model ... --data ... --quad-gain ...` | Every network and scene change is a flag, not a code edit. The full setup is saved as `config.json` and inside every checkpoint | **Done**. This also fixes a bug: checkpoints used to save `model_args` as empty, so a changed network couldn't be loaded back |
| A compare script | Two runs, same markers, paired, bin by bin, with error bars | To do |
| `dev` sets | `dev_clean`, `dev_hard`, `dev_edge`, `dev_shadow` (seeds 1101 to 1104), for every decision. The test sets are only for reporting | **Done** |
| A scene bank | Pre-drawn training scenes, to make runs 3 to 5 times faster | To do. With about 17 training days left, it's the difference between about 50 runs and about 150 |

#### C.1 Rules for this phase

1. **Measure the noise first.** Train the `v0` setup again with `--seed 2`. The gap between the two runs is the smallest difference any experiment can claim.
2. **Decide on `dev`, report on the test sets.** Choosing among many variants by looking at the test sets would be tuning on them.
3. **Screen short, confirm long.** About 8,000 steps (about 30 minutes) to rank an idea; the full 30,000 only for winners.
4. **One change per run, prediction first,** and a row in the results ledger, even for the ones that fail.
5. **Start from the failure breakdown, not from ideas.** Each kind of failure points at a part:

| Failure | Look at |
|---|---|
| Not spotted / weak peak | Data, backbone, centre head, threshold |
| Wrong shape | Quad head, snapping, grouping |
| Not read | Corner precision, polish, reader |
| False alarm | Decoys in the data, the reader's border check, threshold |
| Only in one condition | Training ranges, receptive field |

#### C.2 What the breakdown already shows (smoke-run weights, 26 Nov)

| Set | Read | Wrong shape | Not read | Not spotted or weak |
|---|---|---|---|---|
| `test_clean` | 0.888 | 0.057 | 0.054 | 0.000 |
| `test_hard` | 0.813 | 0.076 | 0.109 | 0.001 |
| `test_shadow` (240 markers) | 0.425 | 0.125 | 0.388 | 0.042 |

- **The network almost never misses a marker outright.** The losses come after it.
- **"Not read" under shadows is the reader.** It uses one black/white cut-off for the whole marker. A shadow across the marker pushes the shaded white cells below that cut-off.
- **"Wrong shape" is mostly a quad turned 45°, with its corners on the side midpoints.** Around some angles the network can't decide between two neighbouring corners, so it averages them. Snapping reaches a quarter of a side and the midpoint is half a side away, so it can't fix this. It's worst for large markers (15%) and tilts over 50° (29%) on `test_hard`.

Both can be fixed in decoding, with no retraining, so they go first.

#### C.2b Results of C11 and C12 (smoke-run weights, `dev` sets, 26 Nov)

| `dev` set, share read | Old decoding | + adaptive reader (C11) | + regroup (C12) | Both | OpenCV, frame rule off |
|---|---|---|---|---|---|
| Clean | 0.898 | 0.898 | 1.000 | **1.000** | 1.000 |
| Hard | 0.821 | 0.828 | 0.913 | **0.920** | 0.756 |
| Shadow | 0.416 | 0.751 | 0.464 | **0.853** | 0.569 |

About 600 markers per set, so about ±0.015. No retraining: the two largest failures were in decoding, not in the network. Both are now the default in `CNNDetector`. The old decoding is still a row in `11_evaluate.py --ablate` (`cnn_old_decoding`).

#### C.3 The experiments

Decoding and reading (no retraining, minutes each):

| # | Change | Question | Prediction |
|---|---|---|---|
| C1 | Polish: edges, subpix, none | What does each polish add? | Smoke run: 0.36 px raw, 0.24 px subpix, 0.04 px edges |
| C2 | Snapping off | Is the corner heatmap worth it? | Smoke run: 4.5 px without, 0.36 px with |
| C11 | Reader with a cut-off that adapts across the marker | Is "not read" under shadow the reader's fault? | "Not read" on `test_shadow` falls from about 39% to under 10%. **Done, kept:** with true corners the old reader read 51% of shadowed markers; the adaptive one reads 92% |
| C12 | Quad from the corner peaks around each centre, arrows only as a fallback | Does it remove the 45° midpoint quads? | "Wrong shape" falls by more than half. **Done, kept:** "wrong shape" fell to 0.000 clean and 0.003 hard |
| C23 | OpenCV's squares (accepted and rejected) read by our adaptive reader | How much of the shadow gain is the reader rather than the network? | OpenCV gains under shadow too, but less, because it loses many markers before reading |
| C13 | Thresholds chosen from the PR curve on `dev` | Is 0.3 the right score threshold? | A point or two of recall, at the same precision |
| C14 | Reader cut-off of 0 wrong bits instead of 1 | Wrong ids against lost reads | Fewer false alarms, slightly lower recall |

Data (retraining):

| # | Change | Question | Prediction |
|---|---|---|---|
| C4 | Photo backgrounds (`--backgrounds`) | Do drawn backgrounds transfer? | Little change on drawn test sets, fewer false alarms on real photos |
| C7 | No decoys in backgrounds | Do the fake squares earn their place? | More false alarms before reading, the same after |
| C8 | Contrast down to 30, tilt up to 75° | Must the network see a condition to handle it? | Large gains at contrast 30 and tilt 65 to 75° (smoke run: 0.63 and 0.13) |
| C9 | Bigger training images (`--size 640`) | Is the large-marker weakness a lack of room? | Markers over 80 px catch up with the smaller ones |
| C10 | Thrown shadows in training (`--data cast_shadow=0.3`) | Does seeing shadows fix them, including the unseen kinds? | Large gain on hard edges, smaller on blinds and blotches |

Network (retraining):

| # | Change | Question | Prediction |
|---|---|---|---|
| C3 | Fixed corner order in the loss | Does the any-start loss matter? | Corners collapse towards the centre at some angles |
| C5 | Half-size input at test time | What does resolution cost? | Markers under 40 px go first; about 4 times faster |
| C6 | Narrower (`--model widths=16,32,64,128`) | How much capacity is needed? | A small drop for about half the compute |
| C15 | No neck (`--model fpn=false`) | Does merging coarse and fine maps help? | Large markers suffer most |
| C16 | Squeeze-excite blocks (`--model se=true`) | Does channel attention help with lighting? | Small gain under shadows and gradients |
| C17 | Deeper heads (`--model head_depth=2`) | Are the heads too thin? | Small gain in corner precision |
| C18 | Corners vote for their centre (a new head) | A grouping that can't produce midpoint quads | Only worth building if C12 doesn't fix "wrong shape" |
| C19 | A bits head (the network reads the bits) | Can learning beat the plain reader under shadow? | Only worth building if C11 leaves "not read" high |

Training:

| # | Change | Question | Prediction |
|---|---|---|---|
| C20 | Longer (60,000 steps) | Is it under-trained? | Small gain; the curves will say |
| C21 | EMA weights | Does a smoothed average of the weights help? | Small, steady gain |
| C22 | Quad loss weight (`--quad-gain 2` and `10`) | Is the loss balance right? | Small effect either way |

Parts (retraining; screen at 8,000 steps on `dev`, and time every one with `12_benchmark.py --model ...`):

| # | Change (`--model ...`) | Question | Prediction |
|---|---|---|---|
| C24 | `act=silu` | Does a smooth activation help a small CNN on a simple pattern task? | Within the noise floor, or a small gain; slower than ReLU |
| C25 | `act=hardswish` | Most of silu's gain at near-ReLU cost? | Same accuracy as C24, close to ReLU speed |
| C26 | `act=gelu` | GELU without LayerNorm | No better than silu |
| C27 | `act=relu6` | Costs nothing now; matters for 8-bit edge deployment later | Same accuracy as ReLU |
| C28 | `block=repvgg` | Three branches while training, one 3x3 conv when deployed | A small gain at the same deployed speed: the best fit for a Jetson |
| C29 | `block=inverted` | MobileNetV2-style: the conv version of a transformer FFN | About 25% fewer operations; small accuracy loss; may be slower per operation on a GPU |
| C30 | `block=convnext act=gelu` | A 7x7 per-channel filter sees more of the image | Helps large markers; cost similar to C29 |
| C31 | `attention=coord` | Attention that keeps track of rows and columns | A small gain in corner placement |
| C32 | `norm=group` | Normalisation that ignores the batch | No gain at batch 24 |
| C33 | `--ema 0.999` | A smoothed copy of the weights | A small, steady gain; replaces C21 |

Not built, on purpose: **PAN and BiFPN necks.** They feed heads at several output sizes; ours has one (1/4), so a bottom-up path would end at a size no head reads. Still to build if the breakdown calls for them: **corner voting** (C18), a **bits head** (C19), and **distribution regression** for the corner steps (YOLOv8's DFL), which targets sub-pixel precision.

Each part is reported as accuracy on `dev` next to milliseconds on the PC, measured with the network merged as it would be deployed. A part that gains 0.3 points for 30% more time is a different decision on a Jetson than on a desktop.

Order: C1, C2, C11, C12, C13, C14 first (free, and they target the two biggest failures). Then the noise-floor run. Then data (C8, C9, C10), then network and parts (C24 onwards). C18 and C19 only if the cheap fixes leave a gap.

| | |
|---|---|
| Passes when | A results ledger with every change, its prediction, its result on `dev`, and kept or dropped. The kept changes are combined into the recipe for phase E, and you can say which part of the detector each point of improvement came from |
| If short of time | C11, C12, C8, C9, C10 and the noise-floor run. They answer the questions the report needs |

### Phase P. Pose (alongside C)

Pose comes from corners: the detector's 4 corners go into OpenCV's square-marker solver (`solvePnP`, IPPE_SQUARE), the same way for every detector. So the pose comparison is a comparison of corners.

| Step | State |
|---|---|
| `src/data/pose.py`: markers rendered through a real camera (1000 px focal length, 1280x720), so each one has an exact true pose | **Done.** True corners into the solver give the true pose back to under 0.001° |
| `scripts/16_pose.py --make`: builds `dev_pose` (seed 1105) and `test_pose` (seed 1005); reports rotation error, position error and flip rate, per detector and on the markers every detector found | **Done** |
| Run it on `v0` | To do |
| One experiment: a head that predicts pose directly, to answer "why not end to end?" | Later, if time |

First numbers (smoke-run weights, `dev_pose`, 408 markers every detector found): median rotation error OpenCV 0.35°, OpenCV AprilTag mode 0.18°, CNN 0.09°. Flipped poses 3.2%, 2.2% and 1.2%. OpenCV with the same edge polish matches the CNN, so the credit belongs to the polish. Flips happen almost only on markers under 40 px.

### Phase L. Live demo (on the Mac)

Training stays on the PC; the demo runs on the MacBook Air, which stays after the PC is sold and can be shown in the interview.

| Step | Notes |
|---|---|
| Camera | The MacBook's own camera with the marker on the iPhone screen, or the iPhone as a camera through Continuity Camera. Center Stage off |
| Calibration | A ChArUco board shown on a screen, filmed from about 20 angles. Once per camera |
| Demo script | Live side by side: OpenCV setups and the CNN, with outline, id, pose axes and frame rate. Keys to add blur, noise, a dark half or a shadow stripe. Records to video |
| Weights | Copied from the PC (7 MB); `runs/` isn't in git |

Mac frame rates don't go into the report's speed section: they're neither the PC nor a Jetson.

### Phase D. Real images (alongside C, by 8 Dec)

| | |
|---|---|
| Goal | Know whether the synthetic numbers mean anything |
| Do | Print a sheet of 4x4_50 markers at three sizes. Take 80 to 100 photos with the phone: good light, dim light, hard shadow, glare, motion, steep angle, far away, partly covered, partly out of frame. Label by clicking the 4 corners. Evaluate everything |
| Passes when | You have at least 300 labelled real markers and a table of CNN vs OpenCV on them |
| Why here and not last | If the network fails on real photos, you need the remaining training days to fix it. Finding out on day 26 would be too late |
| If it fails | Look at 20 failures and name the one thing they share. Add that to the generator, retrain once, re-test. If still poor, write it up as the main finding. The brief asks for analysis, not a win |

Do not label real photos by running OpenCV and keeping what it finds. That hides every marker OpenCV misses, which is exactly the set the comparison is about.

Hand-clicked corners are good to about 1 px. Report recall and precision on real data, and keep sub-pixel claims to the synthetic sets.

### Phase E. Final training (days 20-24, 9-13 Dec)

| | |
|---|---|
| Goal | The network that goes in the report |
| Do | Fix the recipe from phase C. Train 3 times with seeds 1, 2, 3. Report mean and spread |
| Passes when | The three runs agree to within the error bars. If they don't, that spread is the real uncertainty and belongs in the report |
| Why 3 seeds | One run can be lucky. A reviewer who cares about method will ask |
| Hard stop | **Day 24. No training after 13 Dec.** Copy every `runs/` folder off the PC that evening |

### Phase F. Measure and write (days 25-30, 14-19 Dec)

| | |
|---|---|
| Do | Run the final evaluation once on the untouched test sets. Run `12_benchmark.py`. Write the discussion. Clean the repo and README |
| Passes when | A stranger can clone the repo, follow the README and reproduce the main table |
| Buffer | 20-21 Dec |

None of this needs the PC except the benchmark, so run the benchmark first.

## 4. What the report should argue

A draft outline, so the experiments above are aimed at something.

1. **Task and choices.** Corners, two levels, synthetic training, why.
2. **OpenCV, measured and explained.** Default recall, the frame rule, the fixed row, the small inward bias. This section is already strong.
3. **The detector.** One figure of the two heatmaps on a real example. One paragraph per design choice, each backed by a row from phase C.

   The figures, equations and tables in `docs/` are written so they can be lifted into the report. Redraw the result figures from the final run first (`14_make_figures.py`).
4. **Results.** Main table per test set. Recall by size, by distance to frame, by tilt. Robustness curves from `11_evaluate.py --sweep`.
5. **Real images.** The honest table.
6. **Speed.** Parameters, operations, measured time on the PC, the argument for the Jetson.
7. **Limits and next steps.**

Expect the result to be: OpenCV is as good or better on clean, sharp images, and more precise at the corners. The CNN is better where the outline is damaged. That is a perfectly good result for this brief, which says they care about method and analysis more than about beating OpenCV. Do not bend the experiments to avoid it.

## 5. Risks

| Risk | How likely | Sign | What to do |
|---|---|---|---|
| Large or steep markers get one corner badly wrong | Seen in the smoke run | Strict recall well under loose recall; p95 corner error in the tens of px | Bigger training images and longer training first (C9). If it stays: let each corner peak vote for its centre, so grouping no longer depends on the rough step |
| Markers under 16 px are not found | Medium | Recall by side falls off below 16 px | Report the size limit as a finding with its cause: one output cell covers 4 px. OpenCV also drops to 0.91 there |
| Corners not precise enough to read ids | Medium | Candidate recall high, final recall low | The edge polish is already in and tolerates a 2 px start. If raw corners are worse than that on small markers, train longer or at higher resolution before changing the design |
| Network learns a synthetic shortcut | Medium | Great on synthetic, poor on photos | Phase D finds it. Photo backgrounds and the paste fix reduce it |
| False positives on real clutter | Medium | Candidate precision low on photos | The reader removes most. More distractors in training |
| Too slow for the Jetson budget | Low | Benchmark shows more compute than planned | Narrower network (C6) or half-size input (C5), with the measured cost in recall |
| PC unavailable earlier than planned | Low | | The code runs on the Mac (`mps`). Slower, but a small run is possible |
| Days lost to other things | Medium | | Phases C and D can shrink. A and B, E and F can't |

## 6. Practical notes

### 6.1 Installing PyTorch

On the PC, a plain `pip install torch` gives a CPU-only build. The RTX 5070 Ti needs a build for CUDA 12.8 or newer:

```
BlackswanSpace\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The version must end in `+cu128` (or a newer CUDA) and print `True`. If pytorch.org's selector shows a newer CUDA build for your driver, use that line.

On the Mac, `pip install torch` is enough. The code picks `cuda`, then `mps`, then `cpu` by itself.

### 6.2 Commands

```
python scripts/07_frame_effect.py                      # explains the opencv misses
python scripts/08_check_targets.py                     # labels -> targets -> labels round trip
python scripts/09_train.py --out runs/v0               # add --backgrounds <folder> for photos
python scripts/10_make_testsets.py                     # writes data/test_clean, test_hard, test_edge
python scripts/11_evaluate.py data/test_clean data/test_hard data/test_edge --weights runs/v0/best.pt --ablate --pr
python scripts/11_evaluate.py --sweep --weights runs/v0/best.pt
python scripts/12_benchmark.py --weights runs/v0/best.pt
python scripts/13_corner_polish.py data/test_hard         # corner polish on its own
python scripts/14_make_figures.py --eval outputs/eval --log runs/v0/log.csv --weights runs/v0/best.pt
```

On Windows, if training stalls at the start, lower `--workers`. Each worker is a separate process that builds scenes.

### 6.3 Keeping weights safe

`runs/` should be git-ignored like `data/`. Weights are about 22 MB per checkpoint (7 MB for the network alone), so attach the final ones to a GitHub release, or copy them to cloud storage on day 24. The report needs them to be downloadable.

### 6.4 What the session notes should record from now on

For every training run: commit hash, full command, seed, steps, final validation line, where the weights are. A run you can't reproduce can't go in the table.
