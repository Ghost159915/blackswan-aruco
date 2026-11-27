# The plan from here to hand-in

Written 26 Nov 2026 (day 7 of 30), updated the same evening after the first GPU run (`v0`), and on 27 Nov with the first overnight queue's results. The PC is sold on 22 Dec, so all training must be finished by day 24 (13 Dec).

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
| A trained network | **Done: `v0`**, 30,000 steps on the RTX 5070 Ti (26 Nov, 2 h 04 min). Validation: recall 1.000, precision 1.000, corner error 0.21 px (p95 0.89 px), ids read 0.961. Its `dev` evaluation runs in the overnight queue (C.4) |
| First overnight queue (`night1`) | **Done** 27 Nov 05:49, no failures. Results in `05-results.md`, section 13 |
| Second queue (`q2`) | **Running** from 27 Nov about 10:15, until about 15:30: second seeds, unseen shadow kinds, `v1` (C.4b) |
| CNN against OpenCV on `dev` | CNN 1.000 / 0.999 / 0.939 / 0.872 on clean / edge / hard / shadow; OpenCV with the frame rule off 0.999 / 0.999 / 0.744 / 0.556 |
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
| Passes when | Script 08 prints recall 1.0000 and 0 px. Every row beats the smoke run in `05-results.md`, section 9.1. On `dev_clean` (the `dev` sets replaced the test sets for decisions, D75), strict candidate recall is above 0.97 and recall at tilt over 50° is above 0.8 (smoke run on `test_clean`: 0.94 and 0.61) |
| Why | Everything after this is "change one thing". That needs a working starting point |
| If it fails | Large and steep markers still get a wrong corner: train on bigger images (`--size 640 --batch 16`) so they fit, and train longer. Loss does not fall at all: train on 200 fixed scenes until it memorises them; if it can't, there is a bug in targets or loss, and script 08 narrows it down |

A sensible first guess for training time is about an hour on the RTX 5070 Ti for 30,000 steps. Measure it over the first 500 steps and plan with the measured number.

**State, 26 Nov: trained.** The measured time was 2 h 04 min (about 4 steps a second), not one hour. The graphics card sits at 15 to 40%: the limit is the processor drawing scenes (about 28 ms per 512 px scene). Six data workers were fastest; ten were slower because they fought over the cores (3.7 against 4.5 steps a second). Plan every run with 4 steps a second until the scene bank (C.0) exists.

What the validation curve says (80 scenes, 228 markers, `05-results.md` section 12):

- Finding markers was solved early: recall reached 1.000 at step 8,000 and stayed there from step 18,000.
- Corner error kept falling: 0.55 px at step 1,000, 0.30 at 10,000, 0.22 at 20,000, 0.21 at 30,000. The last 10,000 steps gained about 0.01 px, which is close to this check's own noise. Run C20 (`v0_long`) tests whether a longer schedule helps.
- Ids read stopped improving at about 0.96 from step 15,000. 9 of 228 markers are found but not read. That's decoding, not finding, so it's the main target now.
- The validation check is too easy to rank runs: v0 scores a perfect 1.000 on it. Runs are ranked on the `dev` sets instead.

**Phase B passed (27 Nov).** On `dev_clean`, strict candidate recall is 1.000 (needed: over 0.97) and recall at tilt over 50° is 1.000 (needed: over 0.8). Every row beats the smoke run. Details: `05-results.md`, section 13.

### Phase C. Dissect and improve (days 8-19, 27 Nov - 8 Dec)

The detector is a chain of parts: data, backbone, neck, four heads, loss, peaks, snapping, polish, reader. Phase C takes it apart one part at a time: **remove** a part to see what it adds, **replace** it with a better version, or **add** something that's missing. Every change is one measured experiment. This phase now overlaps phase D: real images can be collected while the GPU trains.

#### C.0 Tools first (days 7-9)

| Tool | What it's for | State |
|---|---|---|
| `scripts/15_failures.py` | Sorts every marker into read / not spotted / weak peak / wrong shape / not read / wrong id, per bin, with pictures of each kind | **Done** |
| Variants as settings: `09_train.py --model ... --data ... --quad-gain ...` | Every network and scene change is a flag, not a code edit. The full setup is saved as `config.json` and inside every checkpoint | **Done**. This also fixes a bug: checkpoints used to save `model_args` as empty, so a changed network couldn't be loaded back |
| A compare script | Runs against a baseline, same markers, paired, with error bars | **Done**: `scripts/18_compare.py`. Recall ± one standard error per `dev` set, the markers only one run found, and a sign test on those. `11_evaluate.py` now saves a found/missed flag per marker so this works |
| A job queue | Runs a list of training and evaluation jobs unattended | **Done**: `scripts/17_queue.py`. Waits for a run to finish, logs every job, skips finished ones, resumes interrupted training, keeps going past a failure. `--quick` tests the whole queue in a few minutes |
| `dev` sets | `dev_clean`, `dev_hard`, `dev_edge`, `dev_shadow` (seeds 1101 to 1104), for every decision. The test sets are only for reporting | **Done** |
| A scene bank | Pre-drawn training scenes, to make runs 3 to 5 times faster | To do. With about 17 training days left, it's the difference between about 50 runs and about 150 |

#### C.1 Rules for this phase

1. **Measure the noise first.** Train the `v0` setup again with `--seed 2`. The gap between the two runs is the smallest difference any experiment can claim. Queued twice: `v0_seed2` at full length and `s_base_seed2` at screening length.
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

#### C.2c What v0 shows (trained weights, `dev` sets, 27 Nov)

| Set | Read | Not spotted or weak | Wrong shape | Not read | Wrong id |
|---|---|---|---|---|---|
| `dev_clean` | 1.000 | 0 | 0 | 0 | 0 |
| `dev_hard` | 0.939 | 0 | 0.001 | 0.060 | 0 |
| `dev_shadow` | 0.872 | 0.066 | 0.008 | 0.054 | 0.001 |

- The smoke run's "wrong shape" problem is gone: 2 quads in 1,797 on `dev_hard`. Regroup (C12) now adds at most 0.003.
- `dev_hard`: every marker is found; the loss is reading, mostly covered markers (30% unread when over 15% is covered, 1.9% when nothing is).
- `dev_shadow`: half the loss is finding. Blinds are the worst: 12.4% not spotted.
- The edge polish costs about 11 reads on `dev_hard` (0.939 against 0.945 without it) while halving the corner error. New experiment C35.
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
| C1 | Polish: edges, subpix, none | What does each polish add? | Smoke run: 0.36 px raw, 0.24 px subpix, 0.04 px edges. **v0, `dev_hard`:** 0.23 px raw, 0.40 subpix, 0.11 edges. Edges kept for pose (0.09° against 0.35-0.43°), but it reads 0.006 fewer markers than raw |
| C2 | Snapping off | Is the corner heatmap worth it? | Smoke run: 4.5 px without, 0.36 px with. **v0:** 1.08 px without, 0.23 px with (raw, `dev_hard`). Kept |
| C11 | Reader with a cut-off that adapts across the marker | Is "not read" under shadow the reader's fault? | "Not read" on `test_shadow` falls from about 39% to under 10%. **Done, kept:** with true corners the old reader read 51% of shadowed markers; the adaptive one reads 92% |
| C12 | Quad from the corner peaks around each centre, arrows only as a fallback | Does it remove the 45° midpoint quads? | "Wrong shape" falls by more than half. **Done, kept:** "wrong shape" fell to 0.000 clean and 0.003 hard |
| C23 | OpenCV's squares (accepted and rejected) read by our adaptive reader | How much of the shadow gain is the reader rather than the network? | OpenCV gains under shadow too, but less, because it loses many markers before reading. **Raised in priority:** OpenCV's rejected squares contain 90% of `dev_hard` and 95% of `dev_shadow` markers, so OpenCV mostly finds the square and fails to read it |
| C35 | Read with the polished corners; if that fails, with the raw ones | Can the polish's small reading loss be had back for free? | Gets back most of the 0.006 on `dev_hard`; no more wrong ids |
| C13 | Thresholds chosen from the PR curve on `dev` | Is 0.3 the right score threshold? | A point or two of recall, at the same precision |
| C14 | Reader cut-off of 0 wrong bits instead of 1 | Wrong ids against lost reads | Fewer false alarms, slightly lower recall |

Data (retraining):

| # | Change | Question | Prediction |
|---|---|---|---|
| C4 | Photo backgrounds (`--backgrounds`) | Do drawn backgrounds transfer? | Little change on drawn test sets, fewer false alarms on real photos |
| C7 | No decoys in backgrounds | Do the fake squares earn their place? | More false alarms before reading, the same after |
| C8 | Contrast down to 30, tilt up to 75° | Must the network see a condition to handle it? | Large gains at contrast 30 and tilt 65 to 75° (smoke run: 0.63 and 0.13). **Screened (ink 0-110, paper 140-255, tilt 75°): −0.053 on `dev_shadow`, no change elsewhere.** v0 already reaches 0.886 at contrast 30 and 0.980 at 65-75°. **Breakdown:** the whole loss is finding markers under blinds (not spotted 10.1% → 14.8%). Dropped for now; shadow training removes that failure anyway |
| C9 | Bigger training images (`--size 640`) | Is the large-marker weakness a lack of room? | Markers over 80 px catch up with the smaller ones. **Screened: no effect** (+0.001 hard, −0.002 shadow). v0 has no large-marker weakness left. Dropped |
| C10 | Thrown shadows in training (`--data cast_shadow=0.3`) | Does seeing shadows fix them, including the unseen kinds? | Large gain on hard edges, smaller on blinds and blotches. **Screened with all three kinds: +0.064 on `dev_shadow` (116 gained, 1 lost).** That run saw blinds and dapple, so the unseen question is open: `s_c10_edge` in q2. Full-length `v1` in q2. **Failure breakdown:** shadow training removes every finding failure under shadow (0.079 → 0.001); what's left is reading, 12.6% under blinds |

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
| C19 | A learned reader: a small second-stage CNN reads the bits (design in C.5) | Can learning beat the plain reader under shadow, blur and imperfect corners? | **To build, next session** (D84). A gain on `dev_shadow` and with nudged corners; no more wrong ids than the plain reader |

Training:

| # | Change | Question | Prediction |
|---|---|---|---|
| C20 | Longer (60,000 steps) | Is it under-trained? | Small gain; the curves will say. Trained from scratch so the learning rate decays over 60,000 steps (D83). Prediction: corner error 0.21 → about 0.18 px on validation, ids read unchanged. **Result: 0.179 px on validation, as predicted, but no gain on `dev_hard` and −0.014 on `dev_shadow`. 30,000 steps stays (D86)** |
| C21 | EMA weights | Does a smoothed average of the weights help? | Small, steady gain |
| C22 | Quad loss weight (`--quad-gain 2` and `10`) | Is the loss balance right? | Small effect either way |

Parts (retraining; screen at 8,000 steps on `dev`, and time every one with `12_benchmark.py --model ...`):

| # | Change (`--model ...`) | Question | Prediction |
|---|---|---|---|
| C24 | `act=silu` | Does a smooth activation help a small CNN on a simple pattern task? | Within the noise floor, or a small gain; slower than ReLU. **Screened: +0.012 on shadow, at the noise. Second seed in q2** |
| C25 | `act=hardswish` | Most of silu's gain at near-ReLU cost? | Same accuracy as C24, close to ReLU speed. **Screened: +0.011, at the noise** |
| C26 | `act=gelu` | GELU without LayerNorm | No better than silu |
| C27 | `act=relu6` | Costs nothing now; matters for 8-bit edge deployment later | Same accuracy as ReLU |
| C28 | `block=repvgg` | Three branches while training, one 3x3 conv when deployed | A small gain at the same deployed speed: the best fit for a Jetson. **Screened: +0.004, within noise** |
| C29 | `block=inverted` | MobileNetV2-style: the conv version of a transformer FFN | About 25% fewer operations; small accuracy loss; may be slower per operation on a GPU. **Screened: +0.015, at the noise, with 13.8 GFLOPs (−25%) and 1.03 M parameters. No accuracy loss. Second seed in q2** |
| C30 | `block=convnext act=gelu` | A 7x7 per-channel filter sees more of the image | Helps large markers; cost similar to C29. **Screened: +0.017, at the noise, 13.9 GFLOPs. Second seed in q2** |
| C31 | `attention=coord` | Attention that keeps track of rows and columns | A small gain in corner placement. **Screened: +0.008, within noise; corner error unchanged** |
| C32 | `norm=group` | Normalisation that ignores the batch | No gain at batch 24 |
| C33 | `--ema 0.999` | A smoothed copy of the weights | A small, steady gain; replaces C21. **Screened: +0.004 hard, +0.005 shadow, within noise** |

Not built, on purpose: **PAN and BiFPN necks.** They feed heads at several output sizes; ours has one (1/4), so a bottom-up path would end at a size no head reads. Still to build if the breakdown calls for them: **corner voting** (C18), a **bits head** (C19), and **distribution regression** for the corner steps (YOLOv8's DFL), which targets sub-pixel precision.

Each part is reported as accuracy on `dev` next to milliseconds on the PC, measured with the network merged as it would be deployed. A part that gains 0.3 points for 30% more time is a different decision on a Jetson than on a desktop.

Order: C1, C2, C11, C12, C13, C14 first (free, and they target the two biggest failures). Then the noise-floor run. Then data (C8, C9, C10), then network and parts (C24 onwards). C18 and C19 only if the cheap fixes leave a gap.

| | |
|---|---|
| Passes when | A results ledger with every change, its prediction, its result on `dev`, and kept or dropped. The kept changes are combined into the recipe for phase E, and you can say which part of the detector each point of improvement came from |
| If short of time | C11, C12, C8, C9, C10 and the noise-floor run. They answer the questions the report needs |

#### C.4 The overnight queue (started 26 Nov, 16:36)

One command, `python scripts/17_queue.py`, runs these in order (D81). Logs go to `outputs/queue/<job>.log`, a timeline to `outputs/queue/summary.txt`.

| Jobs | What it answers | Where to look |
|---|---|---|
| Commit and push | The code that produced every result below is saved | `git log` |
| `v0_eval`: `11_evaluate.py` on `dev_clean`, `dev_hard`, `dev_edge`, `dev_shadow` with `--ablate --pr` | The first real CNN rows against OpenCV, and what each decoding part adds (C1, C2, C11, C12 on trained weights) | `outputs/queue/v0_eval.log`, `outputs/eval/v0/` |
| `v0_failures` | Phase B's pass test, and which failure kinds are left | `outputs/queue/v0_failures.log`, `outputs/failures/` |
| `v0_pose` | Phase P on trained weights | `outputs/queue/v0_pose.log` |
| `v0_sweeps` | Robustness curves, including the two shadow sweeps | `outputs/eval/v0/` |
| `v0_seed2` (30,000 steps) and its `dev` scores | The noise floor at full length | `outputs/queue/compare_full.md` |
| 12 screening runs at 8,000 steps, each scored on `dev` (D82): `s_base`, `s_base_seed2`, `s_c10_shadow`, `s_c8_ranges`, `s_c9_size640`, `s_c33_ema`, `s_c24_silu`, `s_c25_hardswish`, `s_c28_repvgg`, `s_c31_coord`, `s_c29_inverted`, `s_c30_convnext` | C8, C9, C10, C24, C25, C28 to C31, C33: one change each from `s_base` | `outputs/queue/compare_screens.md` |
| `time_*` | What each part costs, measured as deployed | `outputs/queue/time_*.log` |
| `v0_long` (60,000 steps) and its `dev` scores | C20: is v0 under-trained? | `outputs/queue/compare_long.md` |

Reading the results:

- **Compare a screening run only with `s_base`,** never with `v0`. `v0` trained almost four times longer.
- **A gain counts only if it's bigger than the gap between `s_base` and `s_base_seed2`** and its sign test is small (p under 0.05). Otherwise it's "no measurable effect", which is still a result for the ledger.
- `s_c9_size640` uses batch 16 at 640 px: about the same pixels per step as batch 24 at 512 px, so the comparison isn't just "more data".
- If the PC restarts, run the same command again. Finished jobs are skipped and training continues from `last.pt`.

Not in the queue, still to do: C13, C14 and C23 (decoding only, minutes each), C3, C5, C6, C15 to C17, C22, C26, C27 and C32.

**Results (27 Nov, details in `05-results.md` section 13).** No failures. The CNN beats OpenCV on hard and shadow (354 and 583 more markers read) and ties on clean. Data changes are the only effects beyond the noise: shadows in training +0.064, wider ranges −0.053. Longer training: none. Parts: all within the noise. And the noise is bigger than the per-marker sign test suggests: a different seed alone moved `dev_shadow` by 0.011 with p = 0.018 (D85).

**A slip:** `s_c10_shadow` trained on all three shadow kinds, so `dev_shadow` wasn't an unseen-condition test for it. The queue should have passed `cast_kinds=edge`. Fixed in q2.

#### C.4b The second queue, `q2` (27 Nov)

`python scripts/17_queue.py --plan q2`. About 5½ hours.

| Jobs | What it answers |
|---|---|
| Failure breakdowns of `s_c10_shadow`, `s_c8_ranges`, `v0_long`, `s_base` on `dev_hard` and `dev_shadow` | Why the ranges hurt shadow; which failure kinds shadow training fixes |
| `s_c10_edge` (8k): `cast_shadow=0.3 cast_kinds=edge`, plus its failure breakdown | C10 properly: does training on hard-edge shadows help with blinds and dapple it never saw? |
| `s_base_seed3`, `s_c29_inverted_seed2`, `s_c30_convnext_seed2`, `s_c24_silu_seed2` (8k each) | A three-seed noise floor, and whether the three "at the noise" parts hold up |
| `compare_screens2.md` | All short runs and seeds in one table |
| `v1` (30k): v0 + `cast_shadow=0.3`, then evaluation with `--ablate`, failures and pose; `compare_v1.md` | The likely new baseline |

Rule for reading it (D85): a part counts as better only if both of its seeds beat the spread of the three `s_base` seeds on `dev_shadow`, with no loss on `dev_hard`. Otherwise it's "no measurable effect", and a cheaper part with no measurable loss (inverted, ConvNeXt) can still win on cost once it's timed on real hardware.

#### C.5 A learned reader, and comparing readers (C19, added 26 Nov)

Today the id comes from plain code (`src/decoding/reader.py` + `decoder.py`): flatten the marker using our corners, adaptive black/white per cell, match against the 50 codes with at most 1 wrong bit. OpenCV is not involved except for its image functions. OpenCV's own detector reads with one cut-off for the whole marker.

**Design (D84).**

| Step | |
|---|---|
| Input | Each detected quad flattened to 32x32 px with a 1-cell margin, as `unwarp_with_margin` already does |
| Network | A tiny CNN, about 50k parameters: a few 3x3 conv blocks, then 16 bit logits plus one "is a marker" logit |
| Output | Bits go through the existing dictionary matcher (`match_bits`, at most 1 wrong bit), so the reject rule stays. Rotation comes from the matcher, as now |
| Training data | Crops drawn by `scene.py` with the corners nudged by about the detector's own error (from the `v0` failure breakdown), plus thrown shadows, blur, noise and glare. Negatives: decoys and background patches, label "not a marker" |
| Loss | Binary cross-entropy on the 16 bits and on the marker logit |
| Cost | About 0.1 ms per marker on a Jetson; trains in well under an hour because crops are cheap to draw |
| Where | `src/decoding/learned_reader.py`, `scripts/19_train_reader.py`, and `reader="learned"` in `CNNDetector` |

Why a second stage and not a head on the main network: the main output is at 1/4 resolution, so a 20 px marker is 5 output cells across, too coarse for 16 bits. After flattening every marker is the same square, so the small network only has to learn lighting and blur, not geometry. The main network doesn't need retraining.

Why bits and not "one of 50 ids": a classifier always names an id, even for a smudge. Bits keep the Hamming check, and a confident wrong id is worse than a miss for a docking marker.

**Comparison 1, readers only (the same corners for all).** A new `scripts/20_readers.py`:

| Reader | Corners given |
|---|---|
| One cut-off for the whole marker (OpenCV's method, `decoder.read_cells`) | True corners |
| Adaptive (C11, current default) | True corners nudged by 0.25, 0.5, 1, 1.5, 2 px |
| Learned (C19) | The corners `v0` actually found |

Counted per `dev` set and per size bin: correct, rejected, **wrong id**. Wrong ids are reported first.

**Comparison 2, whole pipelines.** `11_evaluate.py` on the `dev` sets: OpenCV (frame rule off), the CNN detector with the adaptive reader, and the CNN detector with the learned reader. Final-level recall, paired, with `18_compare.py`.

Comparison 1 says which reader is better; comparison 2 says whether it changes the overall result. Together they stop a reader taking credit for better corners, or the other way round. C23 (OpenCV's squares read by our readers) is the third side of the same picture.

**Evidence from `v0` (27 Nov):** on `dev_hard` every marker is found and only 2 quads have the wrong shape, so the corners are good. The unread ones are mostly *covered*: 29.9% unread when over 15% is covered, 1.9% when nothing is. A covered cell is a known unknown, which suggests a reader that marks cells it can't see as "unknown" rather than guessing: a dictionary with minimum distance 4 can still identify a marker with up to 3 unknown bits, against only 1 wrong bit. After shadow training (`s_c10_shadow`) every marker under shadow is found too, and reading is the only loss left: 7.4% on `dev_shadow`, 12.6% under blinds, 4% under hard-edge shadows in every run. So the reader is now the main bottleneck on both hard sets. The design is being worked out in a separate session (27 Nov).

**Before building:** read the `v0` failure breakdown. If most unread markers have bad corners ("wrong shape" or corner error over a quarter cell), a better reader won't fix them, and the corners come first. The validation figure (0.961 read) skips the polish, so the `dev` figure with polish may be higher.

**Passes when:** both comparison tables exist, and the learned reader is either kept (more correct on `dev_shadow` and with nudged corners, no more wrong ids) or dropped with the numbers that say why.

### Phase P. Pose (alongside C)

Pose comes from corners: the detector's 4 corners go into OpenCV's square-marker solver (`solvePnP`, IPPE_SQUARE), the same way for every detector. So the pose comparison is a comparison of corners.

| Step | State |
|---|---|
| `src/data/pose.py`: markers rendered through a real camera (1000 px focal length, 1280x720), so each one has an exact true pose | **Done.** True corners into the solver give the true pose back to under 0.001° |
| `scripts/16_pose.py --make`: builds `dev_pose` (seed 1105) and `test_pose` (seed 1005); reports rotation error, position error and flip rate, per detector and on the markers every detector found | **Done** |
| Run it on `v0` | **Done** (27 Nov): median rotation CNN 0.09°, OpenCV 0.35°, OpenCV + edge polish 0.09°; flips 1.0%, 3.6%, 1.1%. Flips are almost all under 40 px. `05-results.md` section 13.4 |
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
| Large or steep markers get one corner badly wrong | Seen in the smoke run. **Gone in v0** (2 wrong-shape quads in 1,797 on `dev_hard`) | Strict recall well under loose recall; p95 corner error in the tens of px | Bigger training images and longer training first (C9). If it stays: let each corner peak vote for its centre, so grouping no longer depends on the rough step |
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
python scripts/15_failures.py data/dev_clean data/dev_hard data/dev_shadow --weights runs/v0/best.pt
python scripts/16_pose.py --make --weights runs/v0/best.pt --out outputs/eval/v0
python scripts/17_queue.py --plan night1               # the first overnight queue; --quick tests it in minutes
python scripts/17_queue.py --plan q2                   # the second queue (27 Nov)
python scripts/18_compare.py s_base s_c24_silu --baseline s_base --noise s_base_seed2
```

On Windows, if training stalls at the start, lower `--workers`. Each worker is a separate process that builds scenes.

### 6.3 Keeping weights safe

`runs/` should be git-ignored like `data/`. Weights are about 22 MB per checkpoint (7 MB for the network alone), so attach the final ones to a GitHub release, or copy them to cloud storage on day 24. The report needs them to be downloadable.

### 6.4 What the session notes should record from now on

For every training run: commit hash, full command, seed, steps, final validation line, where the weights are. A run you can't reproduce can't go in the table.

Runs from 26 Nov on save all of this in `runs/<name>/config.json`. `v0` started before that existed, so its record is here:

| | `v0` |
|---|---|
| Commit | `7958f56` |
| Command | `python scripts/09_train.py --out runs/v0` with 6 data workers; otherwise defaults: 30,000 steps, batch 24, 512 px, learning rate 2e-3, seed 1, no photo backgrounds, no thrown shadows |
| Time | 14:21 to 16:25 on 26 Nov, RTX 5070 Ti |
| Last validation line | recall 1.000, precision 1.000, corner error 0.21 px (p95 0.89), read 0.961 |
| Weights | `runs/v0/best.pt` is the step-30,000 checkpoint (`best.pt` is overwritten on ties, and step 30,000 tied at 1.000) |
