# Review of night 1, soft reader, live camera test

## What we did
Day 8 (27 Nov, 10:05 to 12:18). Claude reviewed the first overnight queue against the plan, measured the reader with true corners, built a soft reader and a reader bench, made a printable marker sheet and a live camera script, and ran the first real-camera test on the Mac with v0. The q2 queue ran on the PC the whole time (`s_c10_edge` done; seed screens, then `v1` until about 15:20).

## Files
- `src/decoding/soft.py`: soft reader. Keeps how white each cell is (0 to 1), scores all 200 patterns, accepts only a clear winner (cost at most 2.25, runner-up at least 1.25 worse, border whiteness at most 4).
- `scripts/20_readers.py`: every reader on the same corners (true, nudged, OpenCV's squares, random background squares, and with `--weights` the CNN's raw / polished / polished-then-raw corners). `--tune` picks the soft settings on one half of the images and checks on the other. Results to `outputs/readers/`.
- `scripts/21_live.py`: camera, OpenCV left and CNN right; soft reader with raw-corner fallback; keys `r p d k b n c s q`; `--image` for still pictures; `--res`, `--record`, `--device`.
- `scripts/22_marker_sheets.py`: A4 PDF of all 50 ids at 80 / 40 / 20 mm with 100 mm and 50 mm check lines, and two phone images.
- `docs/06-live-test.md`: Mac setup and the live test steps. A Python 3.9 note was added on the PC and is **not committed yet**.
- `cnn.py`, `decoder.py`, `reader.py` untouched (q2 imports them).
- Project docs: `claude/blackswan-review-2026-11-27.md`, `claude/blackswan-live-test-2026-11-27.md`.

## Results
Reader bench, true corners (`dev_hard` / `dev_shadow`): adaptive 0.949 / 0.927, soft 0.967 / 0.954, no more wrong ids. Settings chosen on half the images; second half 0.930 -> 0.954. 0 wrong bits (C14): 0.876 / 0.833, dropped. 2 wrong bits: 17 / 25 wrong ids, unsafe.

v0's own corners (run on the PC): polished + adaptive (today's pipeline) 0.939 / 0.872; polished + soft 0.960 / 0.894; polished then raw + soft (C35) 0.966 / 0.895, 0 false alarms. Matches `11_evaluate.py` exactly for the adaptive row. On `dev_hard` that is the true-corner ceiling: misses 109 -> 61 with no retraining.

C23: OpenCV's squares read by our readers give about 0.80 on both sets, against OpenCV's own 0.744 / 0.556. Under shadow about 25 points of OpenCV's loss is its reader.

`s_c10_edge` (edge shadows only in training, one seed): `dev_shadow` 0.899 against base 0.861 / 0.872. Helps unseen kinds: blinds 0.716-0.750 -> 0.802, dapple 0.905 -> 0.934. All kinds: 0.925.

Live test (Mac camera 1280x720, v0 on `mps`, 51 ms per frame, iPhone screen): rerun on 37 raw frames, OpenCV 104 read, CNN 110; only OpenCV 14, only CNN 20; wrong ids OpenCV 0, CNN 1. CNN wins on screen moire and glare (7 vs 1), a pen across the marker, some tilted or far frames. OpenCV wins on small markers far away (11-22 px): the CNN finds them but its corners are too rough to read them; OpenCV's squares with our reader do read them.

Size limit: v0 finds a clean marker up to 250 px wide, nothing from 270 px (trained 14-220 px). Key `p` (half and quarter size passes) finds up to 480 px. No dev or test set goes past 200 px.

## Decisions
- Network finished: no part or longer training beat the seed spread. Basic block, 30k steps.
- Reader is the bottleneck. Keep soft reader + raw-corner fallback (pending test sets).
- v1 = v0 + cast shadows + soft reader. No architecture change.
- Learned reader (C19): 16 bit probabilities into the soft decoder, 64x64 input, train first without blinds; must beat soft plain reader with no more wrong ids.
- Real photos before freezing v1's data recipe.
- Fresh test sets with new seeds for the final report.

## Concepts learned
- Soft decoding: keep the reader's uncertainty; an unsure cell costs every pattern about the same, so it doesn't vote. 30% of wrongly read cells are unsure, against 0.6% of right ones.
- Minimum distance 4: fix 1 wrong bit safely, or up to 3 unknown cells.
- A sign test across markers compares two weight files, not two recipes; the seed spread sets the bar.
- Resolution and frame rate don't matter directly: marker size in pixels does (resolution), and motion blur and noise do (exposure in dim light).
- Synthetic junk rates can mislead: real edges and slivers read as block-like ids.

## Open questions
- Real-camera false alarms: the reader accepts thin slivers, squashed quads and flat grey areas as ids 16, 17, 37 (frame 031 CNN on a finger; five OpenCV rejected squares). Fix to test: shape check (shortest side at least about 0.3 of the longest, angles 30-150 degrees, convex) and a contrast check. Must not cost reads on `dev_hard` / `dev_shadow`.
- CNN corners on small real markers (11-22 px): camera sharpening is not in the generator.
- Does v1 carry shadow gains to a real camera?
- Live junk rate per hour of video, not per frame.

## Next step
1. Commit the `docs/06-live-test.md` note on the PC; pull on the Mac.
2. When q2 finishes: read `compare_screens2.md` and `compare_v1.md`; run `python scripts/20_readers.py --weights runs/v1/best.pt`; then put `reader="soft"` + raw fallback into `CNNDetector` and rerun `11_evaluate.py --ablate` and `15_failures.py` on v1. Copy `runs/v1/best.pt` off the PC.
3. Shape and contrast checks for the reader; test on `dev` and the 37 live frames.
4. Live test with v1 on the Mac.
5. Print the sheet (100%, check the 100 mm line); start the real-photo set.
6. Tonight's GPU: `v1_seed2`, `s_c10_shadow_seed2`, photo-background screen if photos are downloaded.
