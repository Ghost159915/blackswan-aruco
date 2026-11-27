# Live test review, scene bank, q3, learned reader

## What we did
Day 8 (27 Nov, 12:25 to 17:38). Claude reviewed the live camera test with fitted labels, built the scene bank with page and small-marker scenes and two new dev sets, fixed three decoding and target faults found with perfect network outputs, ran q3 (five bank screens), built and trained a learned reader, and started q4 (v2). Code was written straight into the real files, on the Mac and then on the PC.

## Files
- `src/data/pages.py`: page scenes (rows, grids, three-size sheets; gaps 0.25 to 1 side; labels and phone bezels).
- `src/data/bank.py`, `scripts/23_make_bank.py`: the scene bank (kinds base, page, small, photo, large, soft; per-scene seeds; quarter turns when read). `09_train.py --bank data/bank --mix ...`.
- `src/data/scene.py`: new settings `page`, `page_kinds`, `page_side`, `page_gap`, `lens_blur`; off by default, no random numbers drawn when off.
- `src/data/targets.py`: sub-cell step target goes to the nearer of two close corners.
- `src/detectors/cnn.py`: `both_quads`, `snap_floor` (off by default), `reader=learned reader_weights=...`.
- `scripts/10_make_testsets.py`: `dev_page`, `dev_small`, `test_page`, `test_small` (seeds 1106, 1107, 1006, 1007), real lens blur.
- `scripts/11_evaluate.py`, `scripts/15_failures.py`: `--detector key=value`; fine side and gap tables.
- `scripts/17_queue.py`: plans `q3` and `q4`.
- `src/decoding/learned.py`, `src/data/reader_crops.py`, `scripts/24_train_reader.py`: the learned reader. 32x32 crop, 109 k parameters, per-cell whiteness plus a marker score, then the soft dictionary match. `--repick` chooses new settings for trained weights.
- `docs/07-scene-bank.md`: bank, new sets, reader size limit, the three fixes, q3 predictions.
- Mac only, not in git: `outputs/live_review/` (fitted labels, `replay.py --reader-weights`), `outputs/bank_review/`, `outputs/reader_review/judge.py`.
- Project docs: `claude/blackswan-live-test-review-2026-11-27.md`, `claude/blackswan-q3-results-2026-11-27.md`, status page updated.

## Results
Live test with fitted labels (161 markers): OpenCV 104, v0 110. v0 misses were finding (43 no quad, 6 wrong-shape quads from regroup), not reading. Cause: training had no markers under 14 px, none closer than 0.9 side, no white pages.

Perfect network outputs on close pages: right-shape quads 0.46 to 0.85 as it was, 1.000 after the three fixes.

q3 (300 pictures a set, new decoding, adaptive reader): `b_page_small` dev_page 0.898 (b_base 0.649, OpenCV 0.739), dev_small 0.842 (0.681, OpenCV 0.338), dev_hard 0.930 (0.935), dev_shadow 0.926 (0.924). Not spotted on dev_page 364 -> 0. New decoding +0.027 on dev_page, nothing lost. Polish off is worse. Bank training 22 steps a second against 4 (8k-step screen 6.5 min). But wrong ids appeared on small markers: 15 on dev_page, 12 on dev_small.

`b_page_small` with the learned reader: dev_clean 1.000, dev_hard 0.962, dev_shadow 0.997, dev_page 0.972, dev_small 0.931, 0 wrong ids. Under 10 px on pages 0.226 -> 0.812.

Live frames, `b_page_small` + learned reader: 147 of 161 (OpenCV 104, v0 110); 10 to 16 px 16 of 16 (v0 0). With threshold 0.2 one wrong read (frame 035, id 17, 60 px); with the stricter Mac reader (0.8) 147 and 0 wrong. Soft reader with this network: 142 and 9 wrong reads. Real junk (615 quads): learned 0, soft 8, adaptive 21.

## Decisions
- v2 = v1 + 25% pages + 15% small, 30k steps from the bank, read by the learned reader with the new decoding.
- Keep the edge polish.
- `both_quads=true snap_floor=2` become the defaults after q4.
- Reader settings: no mistakes on held-out crops, then the strictest settings within 0.5% of the most reads.
- Don't push the network below what the reader can read safely; the learned reader moved that limit from about 10 px to under 10.
- Pruning not now: speed fits the budget; size against accuracy against time (narrow nets, FP16, INT8) goes in the report later.

## Concepts learned
- Fit the known layout to label real pictures: exact labels without clicking, including markers nobody read.
- Feed perfect outputs to the decoder to separate decoder faults from network faults.
- A bank of pre-drawn scenes moves the bottleneck from drawing to the graphics card; a finite bank needs its own baseline.
- Wider, not harder: training must cover the conditions that occur, up to the reader's limit.
- A learned reader must be judged on real junk and wrong ids before recall; its threshold is a safety setting.

## Open questions
- Is the dev_hard dip with pages (-0.005, p 0.11) real? v2_seed2 answers.
- Does reader_r2 (20k steps) beat r1?
- Wrong reads per minute on video with no marker.
- Photo backgrounds (`photo` kind) for the detector and the reader.
- `16_pose.py` has no reader setting yet.

## Next step
1. On the PC, beside q4: `24_train_reader.py --out runs/reader_r1 --repick` and the same for `reader_r2`; commit `scripts/24_train_reader.py` and this note; pull on the Mac.
2. Read `outputs/queue/compare_q4.md` and `outputs/failures/v2_learned`.
3. Replay v2 + learned reader on the live frames (copy `runs/v2/best.pt` and the reader to the Mac).
4. Make the new decoding and the learned reader the defaults; record the rows in `05-results.md` and `04-decisions.md`.
5. Real set: print the sheet, record clips and 5 to 10 minutes with no marker.
