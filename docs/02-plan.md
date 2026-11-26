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

### Phase C. Find out what matters (days 11-15, 30 Nov - 4 Dec)

One change each, in this order. The order puts the cheapest and most informative first. Predictions are my guesses; write yours before each run.

| # | Change | Question it answers | My prediction |
|---|---|---|---|
| C1 | Polish: edges, subpix, none | How good are the network's own corners, and what does each polish add? | Smoke run: 0.36 px raw, 0.24 px subpix, 0.04 px edges, recall unchanged. Expect the same order |
| C2 | Corner snapping off | Is the second heatmap worth its cost? | Smoke run: 4.5 px without, 0.36 px with. The gap should shrink with training but stay large |
| C3 | Fixed corner order in the loss | Does the "any starting corner" loss matter? | Corners collapse towards the centre for some angles. Strict recall falls sharply |
| C4 | Photo backgrounds (`--backgrounds`) | Do drawn backgrounds transfer? | Little change on drawn test sets. Fewer false positives on real photos |
| C5 | Half-size input at test time | What does resolution cost? | Markers under 40 px are lost first. Speed about 4x |
| C6 | Narrower network (widths 16/32/64/128) | How much capacity is needed? | Small loss in recall, about half the compute |
| C7 | No distractors in backgrounds | Do the fake squares earn their place? | More false positives at candidate level, same at final level |
| C8 | Wider training ranges: contrast down to 30, tilt up to 75° | Does the network need to see a condition to handle it? | Recall at contrast 30 and tilt 65 to 75° rises a lot (smoke run: 0.63 and 0.13) |
| C9 | Bigger training images (640) | Is the large-marker weakness just a lack of room? | Recall on markers over 80 px rises to match the smaller ones |

C1 and C2 need no retraining. They are flags on the detector (`11_evaluate.py --ablate`), so they cost minutes. Do them first.

| | |
|---|---|
| Passes when | You can fill a table: change, prediction, result, kept or dropped. You know which of blur, noise, light, tilt and cover the CNN handles better than OpenCV, and which worse |
| If short of time | Do C1, C2, C3, C8 and C9. They are the ones the report needs |

### Phase D. Real images (days 16-19, 5-8 Dec)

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
