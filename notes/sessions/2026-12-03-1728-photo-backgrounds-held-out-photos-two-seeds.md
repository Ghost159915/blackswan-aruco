# Photo backgrounds, held-out photos, two seeds

## What we did
Day 14 (3 Dec, from 17:28). On the PC: pulled `main`, downloaded COCO val2017, held out 1,000 photos before anything was trained, built the `photo` bank kind, added two photo test sets, and ran a photo-background screen with two seeds of each recipe. Claude read the results, checked the noise two ways, and wrote the docs. Code was written straight into the real files, as Benas chose again today.

## Files
- `scripts/10_make_testsets.py`: new sets `dev_photo` (seed 1108) and `test_photo` (seed 1008), `dev_clean`'s recipe with `photo_share=1.0`. `--backgrounds` now reaches only these two sets, each with its own subfolder (`dev`, `test`); without it they are skipped.
- `src/data/scene.py`, `src/data/pages.py`: new setting `photo_share` (default 0.7, the same single random draw as before).
- `.gitignore`: `.DS_Store`.
- `docs/05-results.md`: sections 14 (q3), 15 (q4, `v2` and the learned reader) and 16 (photo backgrounds). Sections 14 and 15 were measured on 27 Nov and were still missing from this file.
- `docs/04-decisions.md`: D89 to D95 (27 Nov: bank, pages and small markers, the three fixes, the 10 px floor, the polish, the learned reader, `v2`) and D96 to D100 (3 Dec).
- `docs/07-scene-bank.md`: section 11, the photo kind and the photo sets.
- `notes/lessons/photo-backgrounds-held-out-data-and-two-kinds-of-chance.md`: the lesson for today, with check questions.
- PC only, not in git: `C:\dev\val2017` (4,000 training photos), `C:\dev\val2017_heldout\dev` and `\test` (500 each), `data/bank/photo`, `data/dev_photo`, `data/test_photo`, `runs/b_ps_photo`, `runs/b_ps_photo_seed2`, `runs/b_page_small_seed2`, `outputs/eval/*_r2`.
- Project docs: `claude/blackswan-photo-screen-2026-12-03.md`, status page updated.

## Results
8,000-step screens from the bank, read with `reader_r2`, seed 1 and seed 2. No photos = base 0.60, page 0.25, small 0.15 (`b_page_small`). Photos = base 0.45, page 0.25, small 0.15, photo 0.15 (`b_ps_photo`).

On `dev_photo` (held-out photos behind clean markers): junk quads a picture 58.1 and 61.6 -> 0.3 and 0.3. Time a picture 410 and 426 ms -> 34 and 34 ms. Read 0.993 and 0.994 -> 0.999 and 0.999. False alarms 2 and 1 -> 0 and 0.

`dev_small`: 0.951 and 0.946 -> 0.937 and 0.929 (-25 and -29 markers). All of it at finding, all of it at 8 to 10 px (found 0.857 -> 0.808). From 10 px up nothing changed.

`dev_page`: -12 with seed 1, 0 with seed 2. Clean, near frame, hard, shadow: unchanged.

Noise checks: resampling the 300 pictures gives -39.5 to -14.5 markers for `dev_small` and -15.5 to +3.0 for `dev_page` (mean of two seeds). Seed gaps on `dev_small`: 9 and 13 markers.

OpenCV on `dev_photo`: 0.982 default, 0.999 with the frame rule off, 1 false alarm, 4 ms.

## Decisions
- D96: hold photos out before training; 500 for `dev`, 500 for `test`.
- D97: `dev_photo` and `test_photo` are the clean recipe on held-out photos; `--backgrounds` cannot touch the other sets.
- D98: screen against the recipe we will ship (`b_page_small`), not `b_base`; one change.
- D99: a second seed and a resampling over pictures before believing a small effect.
- D100: photos stay in the training recipe. The 10 px training floor (D92) gets looked at again.

## Concepts learned
- A detector can have near-zero false alarms and still be too slow: the reader rejects the junk, but pays for each junk quad. Time depends on what is in the picture.
- Hold data out before training, or you cannot say what the network has seen.
- Compare with the recipe you will use, and move one thing.
- Two kinds of chance: which pictures (resample pictures, not markers) and which seed (run it again).
- Break a number down by size before explaining it. The explanation and the fix both changed.
- A network outside its training range runs on carry-over, and carry-over shifts when anything else in training changes.
- A new setting must not change how many random numbers are drawn, or old data cannot be rebuilt.

## Open questions
- Does a `small` kind from about 7 px with `min_edge` 4 bring back finding at 8 to 10 px, with wrong ids still at zero?
- Do photos cut the junk on the live frames too (3.4 a frame to under 1)?
- Are the false alarms left (1 and 2 over seven sets) wrong ids or background reads? `11_evaluate.py` does not store that.
- How much of the 410 ms is the polish and how much the reader?
- What photo share for the final bank, and photos behind pages and small markers?

## Next step
1. Merge the `photo-screen` pull request. On the PC: `git stash`, then `git pull` (the stash holds the same code changes and can be dropped).
2. Add the small-from-7-px bank kind, build it, and screen it in the photo recipe with two seeds.
3. Copy `runs/v2/best.pt`, `runs/reader_r2/best.pt` and `runs/b_ps_photo/best.pt` to the Mac; replay on the live frames.
4. Real set by 8 Dec: print the sheet, film the clips and 5 to 10 minutes with no marker.
5. Still open from before: merge pull request #2, new decoding and learned reader as defaults, correction C1 (OpenCV's squares read by the learned reader).
