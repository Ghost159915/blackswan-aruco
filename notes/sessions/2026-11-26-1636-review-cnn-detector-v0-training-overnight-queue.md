# Review, CNN detector, first GPU run (v0) and the overnight queue

## What we did
A long session (26 Nov, day 7). Claude reviewed the whole project, explained the OpenCV frame problem, designed and built the CNN detector, documented everything with figures, set up the Windows PC, and trained the first real network (`v0`, 30,000 steps on the RTX 5070 Ti). Along the way: live training views, a synthetic shadow test set, `dev` sets for tuning, a failure breakdown, two decoding fixes that came without retraining, pose estimation, a catalogue of swappable network parts, and an overnight queue of 30+ jobs that started at 16:36.

Commits: `1a44a4a` (frame rule, detector, evaluation, docs, figures), `7958f56` (TensorBoard view, overflow warning), and the queue's own commit at 16:37 (everything up to the queue). The doc updates written after 16:37 (this note, `02-plan.md`, `04-decisions.md`, `05-results.md`, `00-project-guide.md`) are **not committed yet**.

## Files
- Docs: `docs/00-project-guide.md`, `01-problem-review.md`, `02-plan.md` (phases A to F, plus C "dissect and improve" with C1 to C33, P pose, L live demo, and C.4 the queue), `03-detector-design.md`, `04-decisions.md` (D1 to D83), `05-results.md` (section 12 is v0), `docs/figures/` (19 figures, redrawn by `scripts/14_make_figures.py`).
- Network: `src/models/markernet.py` with a parts catalogue (activations, blocks `basic`/`repvgg`/`inverted`/`convnext`, attention `se`/`coord`, norm `batch`/`group`; `deploy()` merges RepVGG). Default network unchanged: 1.83 M parameters, 18.4 GFLOPs at 720p. `src/settings.py` reads `key=value` settings.
- Data: `src/data/scene.py` (training and test scenes, now with thrown shadows: edge, blinds, dapple), `src/data/pose.py` (markers through a known camera).
- Decoding: `src/detectors/cnn.py` (peaks, snap, regroup C12, adaptive reader C11, edge polish), `src/decoding/reader.py` (adaptive reader), `src/decoding/polish.py`.
- Scripts: `09_train.py` (`--model`, `--data`, `--ema`, `--resume`, TensorBoard, `config.json`), `10_make_testsets.py` (test and `dev` sets, including `test_shadow`/`dev_shadow`), `11_evaluate.py` (`--ablate`, `--pr`, `--sweep`, new `--cnn-only` and per-marker found flags), `12_benchmark.py --model`, `14_make_figures.py`, `15_failures.py`, `16_pose.py`, `17_queue.py`, `18_compare.py`.
- Code was written straight into the real files this session (Benas's choice: "Both", then "you type it in"), not through `.ghost/`.

## Decisions (full reasoning in `04-decisions.md`)
- OpenCV's misses at the frame: from 4.12, `minDistanceToBorder` is applied to the largest square of a group, which drops the real marker with its quiet-zone outline. Frame rule off is the fair OpenCV row.
- Detector: centre heatmap + quad steps + corner heatmap + sub-cell steps at 1/4 resolution, a loss that accepts any starting corner, then plain-code decoding. Pose from corners via `solvePnPGeneric` (IPPE_SQUARE), the same for every detector.
- Decide on `dev` sets (seeds 1101 to 1105), report on test sets (1001 to 1005). Claude caught itself tuning the reader on the test sets and redid it on `dev`.
- Shadow-ArUco only as an outside detection test (6x6 markers, labels biased towards OpenCV); don't train on Flying-ArUco v2, but borrow its two ideas (lighting matched to the background, harder decoys).
- Live demo on the Mac with the iPhone (D79), not on the PC.
- Network parts as settings, each screened and timed (D80). Data and decoding changes come first, because they have been far bigger so far.
- Queue (D81), short screens against a same-length baseline with a paired test (D82), longer training tested from scratch and placed last (D83, Benas's point).
- A learned reader (D84, Benas's idea): a tiny second-stage CNN reads the 16 bits from the flattened marker, then the existing dictionary check. Compared reader against reader on identical corners, then pipeline against pipeline. Clarified: the id reader today is our own plain code, not OpenCV's.

## Results
- Decoding fixes, smoke weights, `dev` sets, share read: clean 0.898 → 1.000, hard 0.821 → 0.920, shadow 0.416 → 0.853. OpenCV with frame rule off: 1.000 / 0.756 / 0.569.
- Pose, smoke weights, `dev_pose`: median rotation error CNN 0.09°, OpenCV 0.35°, AprilTag mode 0.18°; flips 1.2% / 3.2% / 2.2%. The credit belongs to the edge polish.
- **v0** (commit `7958f56`, `python scripts/09_train.py --out runs/v0`, 6 workers, defaults: 30,000 steps, batch 24, 512 px, seed 1), 14:21 to 16:25. Validation at 30,000: recall 1.000, precision 1.000, corner error 0.21 px (p95 0.89), ids read 0.961 (219/228). `runs/v0/best.pt` = step 30,000.
- Training speed is limited by scene drawing on the processor (about 4 steps a second, GPU at 15 to 40%); 6 workers beat 10.

## Concepts learned
- Validation that saturates at 1.000 can't rank runs, so you need harder `dev` sets.
- Paired comparison: only markers where two runs disagree carry information; sign test on those.
- Noise floor: the same setup with another seed shows how big a difference has to be before it's real.
- Cosine learning rate: late gains come partly from the shrinking step, so "train longer" means stretching the schedule, not resuming.
- Re-parameterisation (RepVGG), inverted bottlenecks as the conv version of a transformer FFN, ConvNeXt blocks, SE vs coordinate attention, EMA weights.
- Deep vs classical: the network wins where the outline is damaged (shadow, cover); classical corner geometry (the polish) wins on precision. The result is a hybrid.
- Windows: the cu128 PyTorch wheel for the 5070 Ti, PowerShell mangling JSON arguments (hence `key=value`), TensorBoard needs Chrome.

## Open questions
- On `dev_hard` and `dev_shadow`, how does v0 compare with OpenCV, and what failure kinds are left? (queue)
- Is the 4% not read a corner-precision problem or a reader problem? (failure breakdown, then C14 and C23)
- Which parts beat the `s_base` noise floor? Expectation: most don't.
- Does 60,000 steps beat 30,000 by more than the seed gap?
- Does any of it hold on real photos? No printer yet; Shadow-ArUco (one ~700 MB sequence) is the first outside check.

## Next step
Read `outputs/queue/summary.txt` (any FAILED lines), then `compare_screens.md`, `compare_full.md`, `compare_long.md`, `v0_eval.log`, `v0_failures.log` and `v0_pose.log`. Commit the doc updates. Copy `runs/v0/best.pt` off the PC. Then: write the results into `05-results.md`, pick the screening winners, and check in the failure breakdown whether unread markers have bad corners or misread cells. Then build the learned reader and the two reader comparisons (C19, `02-plan.md` C.5), run C13/C14/C23, and start the Mac live demo (phase L).

## Queue status at session end (23:33)
No failed jobs. Done: commit and push, `v0_eval`, `v0_failures`, `v0_pose`, `v0_sweeps` (all by 16:51), `v0_seed2` and its scores, and the screens up to `s_c24_silu` (about 34 min each, plus 0.5 min to score). Running: `s_c25_hardswish`. Left: `s_c28_repvgg`, `s_c31_coord`, `s_c29_inverted`, `s_c30_convnext`, the compare tables, timing, then `v0_long` (about 4 h). Expected to finish around 07:30 on 27 Nov.
