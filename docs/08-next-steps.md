# What to do next: corrections and improvements

Written 28 Nov 2026, after queue `q4` and the new README. What is left before the training freeze on 13 Dec, what should be corrected before the final numbers, and what would improve the work if time allowed. The latest results are in the README and in `docs/figures/data/dev_results.json`; `05-results.md` does not have the q3 and q4 rows yet.

Three parts:
1. **Before 13 Dec, in order.** The plan to the training freeze.
2. **Corrections.** Things that make the report's claims weaker than they look. Fix these before the final numbers.
3. **Improvements if time allows.** Worth doing, but not needed for the hand-in.

Each item says what it needs: **any machine** (no weights), **PC** (graphics card, holds `runs/v2`, `runs/reader_r2`), or **Mac** (holds the 37 live frames and `outputs/live_review/`).

---

## 1. Before 13 Dec, in order

| # | Step | Needs | Done when |
|---|---|---|---|
| 1 | **README.** Merged on 28 Nov (pull request #1). Pull on the PC and the Mac before changing anything there. A video Benas sent as a guide for the README's layout could not be opened; reshape the README once its points are written down | GitHub | Both machines pulled |
| 2 | **Replay `v2` + `reader_r2` on the 37 live frames.** Copy `runs/v2/best.pt` and `runs/reader_r2/best.pt` from the PC to the Mac, run `outputs/live_review/replay.py --weights … --reader-weights …`. The 147 of 161 came from the short run `b_page_small`, so `v2` has not been tested on a real camera. Also find out what `v2`'s 2 background false alarms on the dev sets are | Mac + PC weights | Reads, wrong reads and junk accepted, by size, written down |
| 3 | **Defaults and records.** `both_quads=true snap_floor=2` and the learned reader (`reader_r2`) become `CNNDetector`'s defaults. Give `16_pose.py` a reader setting. Write the q3 and q4 rows into `05-results.md` and the decisions into `04-decisions.md`. Add `.DS_Store` to `.gitignore`. Code goes through `.ghost/` as `CLAUDE.md` asks, unless Benas says to write it directly | PC or Mac | `05-results.md` has `v1`, the q3 screens, `v2` and both readers |
| 4 | **Real set** (plan phase D, by 8 Dec). Print the A4 sheet from `22_marker_sheets.py` at 100% and check the 100 mm line. Film clips: good and dim light, hard shadow, glare, motion, steep angle, far away, partly covered. Then 5 to 10 minutes with no marker in view. Label by fitting the sheet's known layout, as for the live frames; have `22_marker_sheets.py` write each page's layout to a file | Mac + phone or camera | At least 300 labelled real markers; a table of CNN against OpenCV; wrong reads per minute on the no-marker video |
| 5 | **Photo backgrounds.** COCO val2017 as the `photo` bank kind (`23_make_bank.py --kinds photo=12000 --backgrounds …`), for the detector and as real negatives for the reader. One overnight screen against `b_base` | PC | Junk quads per frame on the live frames go down with reads unchanged (the prediction: 3.4 per frame to under 1) |
| 6 | **Final training, 9 to 13 Dec.** Fix the recipe. Train 3 seeds, with fresh scenes or a bigger bank (correction C4). Draw fresh test sets with new seeds. Rerun the sweeps and the live replay with the final network. Narrow-network screen and FP16 / INT8 timing. **Copy every `runs/` folder off the PC on the evening of 13 Dec** (the PC is sold on 22 Dec) | PC | Three seeds agree within their spread; weights copied |
| 7 | **14 to 19 Dec.** One evaluation on the fresh test sets, then write the report | any | |

---

## 2. Corrections

### C1. The CNN gets credit for the learned reader

- **Problem.** Every headline row compares OpenCV with the CNN plus the learned reader. The reader alone moves a lot: on the same `v2` weights, adaptive reader to `reader_r2` takes the hard set from 0.939 to 0.987 and the small set from 0.848 to 0.959. So the gap to OpenCV mixes finding (the network) with reading (the reader).
- **Evidence it matters.** C23 (27 Nov): our plain readers on OpenCV's squares (accepted and rejected) read about 0.80 on hard and shadow, against OpenCV's own 0.744 and 0.556. So a large part of OpenCV's loss under shadow is its reader, not its square finding.
- **Fix.** Score OpenCV's squares with the learned reader on all six dev sets, with wrong ids and false alarms. Report four rows: OpenCV; OpenCV squares + learned reader; CNN + adaptive reader; CNN + learned reader. `scripts/20_readers.py` already reads OpenCV's squares with the plain readers; add the learned reader to it.
- **Needs.** `runs/reader_r2/best.pt`.

### C2. OpenCV was barely tuned, while the CNN was tuned on the same sets

- **Problem.** OpenCV runs with default settings, apart from the frame rule. The CNN's decoding and reader settings were chosen on the dev sets.
- **Measured on 28 Nov** (Linux, numpy 2.5.5, opencv-python 5.1.0.95, frame rule off in every row; "fp" = read ids with no matching label, not yet split into wrong ids and duplicates):

| OpenCV settings | `dev_small` | `dev_page` | `dev_hard` | `dev_clean` |
|---|---|---|---|---|
| Defaults (as reported) | 0.338, fp 0 | 0.739, fp 0 | 0.744, fp 1 | 0.999, fp 0 |
| `minMarkerPerimeterRate` 0.03 → 0.01 | 0.355, fp 0 | 0.749, fp 0 | 0.744, fp 1 | 0.999, fp 0 |
| + `minMarkerDistanceRate` 0.125 → 0.02, `minCornerDistanceRate` 0.05 → 0.01 | 0.355, fp 18 | 0.749, fp 59 | 0.737, fp 32 | 0.955, fp 30 |
| + `adaptiveThreshWinSizeStep` 10 → 4, `perspectiveRemovePixelPerCell` 4 → 8 | 0.432, fp 14 | 0.801, fp 60 | 0.751, fp 24 | 0.933, fp 3 |

- **What it means.** The smaller minimum size is free. The rest gains on small and page markers but costs false alarms and clean recall. So OpenCV's small-marker gap is mostly real, but the comparison is only fair once OpenCV has had the same tuning effort.
- **Fix.** A grid search on the dev sets over the perimeter and distance rates, the threshold windows, `perspectiveRemovePixelPerCell`, `errorCorrectionRate` and the corner refinement. Pick the best setting under the rule "no false alarms on dev", and report it as an extra row, "OpenCV, tuned". Find out what the new false alarms are (duplicate squares or wrong ids); not checked yet.
- **Code.** `11_evaluate.py` cannot pass OpenCV settings. The check above built `OpenCVVariant(minDistanceToBorder=0, **params)` from `src/detectors/opencv_variants.py` directly and scored it with `evaluate(..., level="final")`. Add an option such as `--opencv key=value`.
- **Needs.** any machine.

### C3. The error bars assume every marker is independent

- **Problem.** The standard error √(p(1−p)/n) treats the ~1,800 markers of a set as independent. Markers in one picture share its blur, light and background, so the real uncertainty is larger.
- **Fix.** Bootstrap over pictures: resample the 300 pictures with replacement about 1,000 times and report the spread. Do the same for paired comparisons. In the report, also give the spread across the three seeds. Add it to `src/evaluation/report.py`.
- **Needs.** any machine.

### C4. `v2` reused a finite scene bank many times

- **Problem.** `v2` trained 30,000 steps of 24 scenes, so 720,000 scenes, from a bank of 64,000. With the mix 60/25/15, each base scene came round about 11 times, each page scene 15 times and each small scene 9 times (the quarter turns aside). `07-scene-bank.md`, section 10, says final 30,000-step runs should draw fresh scenes or use a bank about four times bigger.
- **Fix.** For the final runs, build a bank about four times bigger (about 67 GB) or draw fresh scenes. Check that `small` scenes can be drawn fresh; `07-scene-bank.md` only lists `page`, `page_side`, `page_gap`, `page_kinds` and `lens_blur` as fresh settings. Compare `v2` with a fresh-scene run of the same recipe. `v2_seed2` agreeing with `v2` does not test this, because both used the same bank.
- **Needs.** PC, disk space.

### C5. Every test comes from the training generator

- **Problem.** The dev and test sets are drawn by the same generator as the training scenes, with other seeds. That flatters the network. The live frames are real, but the page and small-marker fix was developed against those same frames, so 147 of 161 shows that the diagnosis was right, not how the detector does on new footage.
- **Fix.**
  - Leave-one-condition-out runs: train without one condition, test with it. `s_c10_edge` already did this for shadows (blinds unseen: 0.716 to 0.750 for the base runs, 0.802 with edge shadows only, 0.871 with all kinds). Do the same for motion blur, the kind of cover, and page layouts.
  - A test set drawn differently from training: other distractors, paper texture, fonts, or the photo kind with photos never used in training.
  - Real frames that play no part in any fix: the recorded set from step 4, split before anyone looks at it.
- **Needs.** PC for the runs; Mac for the real set.

### C6. "The network's design doesn't matter" was tested on the old data

- **Problem.** The eight part screens (activations, blocks, attention, EMA, crop size) were 8,000-step runs on `v0`'s data, scored on `dev_hard` and `dev_shadow`, where the reader was the limit. Pages and small markers were not in training yet, and the learned reader did not exist.
- **Fix.** Before the report claims it in general, rescreen two or three parts with the `v2` data, judged with the learned reader on the page and small sets, two seeds each. Candidates: inverted bottleneck and ConvNeXt (both 1.03 M parameters and about 13.8 GFLOPs, against 1.83 M and 18.4), and a finer corner map (1/2 instead of 1/4 resolution) for small markers. Until then the README's wording stays "on `v0`'s data".
- **Needs.** PC.

---

## 3. Improvements if time allows

### I1. Public real data

- **Shadow-ArUco** (Zenodo record 10791293; https://uco.es/investiga/grupos/ava/?p=1951): 8,652 real frames of 800x600 from six viewpoints. Markers on the walls of a darkened room, with moving shadows and light patterns projected on them. Labels come from ArUco plus markers added by hand where it failed.
- Check its dictionary first. The related synthetic set, Flying-ArUco v2 (Zenodo record 14053985), uses `DICT_6X6_250`. If Shadow-ArUco is not 4x4, score only whether markers are found (a 6x6 marker has the same black border), or train a 6x6 reader. Check the licence.

### I2. Compare with DeepArUco++, the nearest published method

- R. Berral-Soler et al., Image and Vision Computing, 2024 (arXiv 2411.05552). Code: https://github.com/AVAuco/deeparuco. Three networks in a row (box detector, corner refinement, decoder), against our one network plus plain code.
- Run it on our dev sets and the real set, keeping in mind which dictionary it was trained on.

### I3. Use video, not single frames

- Track markers across frames. Accept an id only after it agrees over several frames, and predict where each marker's corners will be next.
- Crop a zoomed-in window around each tracked marker that is small or far away.
- Measure false alarms per hour and the time to the first detection. For docking these matter more than recall on single frames.

### I4. Model

- A second, zoomed-in pass for small candidates (crop at 2x around each weak peak).
- Extra passes at half and quarter size for markers over about 250 px, moved into `CNNDetector` (`21_live.py` key `p` found up to 480 px), plus a size sweep past 200 px. No dev or test set has markers that large.
- A confidence for each corner, carried through to a confidence for the pose.

### I5. More realistic training scenes

- Photo backgrounds (step 5).
- Bent paper. The edge polish assumes straight sides.
- Lens distortion, rolling shutter, glare on laminated markers.
- A camera noise model from the measurements: edge blur 0.9 px and noise of 1 to 2 grey levels on the MacBook camera.

### I6. Deployment on a real Orin Nano

- Time the network with TensorRT (`trtexec`) in FP16 and INT8, and check what INT8 costs in recall.
- Time the whole detector on the board, including the polish and the reader on its processor. The polish was about half of the 20 to 22 ms on the PC, and the Jetson's processor is slower. If it is the bottleneck, move it to C++ or the GPU, and read all crops of a frame in one batch.
- Draw the size, accuracy and speed curve with narrower networks.

### I7. Pose

- The flip rate is about 1%, almost all on markers under 40 px. A single square marker can't always tell its two possible poses apart. Video (I3) or a board of several markers would settle it. Report it either way.

### I8. Reproducibility

- Publish the final weights (a GitHub release).
- Pin the environment.
- Run `02_test_metrics.py` and `08_check_targets.py` automatically on every push.
- One command that rebuilds the main table.
