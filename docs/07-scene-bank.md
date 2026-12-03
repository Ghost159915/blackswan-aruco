# The scene bank

Written 27 Nov 2026, after the first live test. What it is, why it exists, how to build and use it, and what was checked. The live-test findings behind it are in the Project doc `claude/blackswan-live-test-review-2026-11-27.md`.

All numbers here were measured on the Mac's processor with v0 and 100 pictures a set. The PC's 300-picture sets will differ a little.

## 1. Why

Two reasons.

- **Speed.** Training drew every scene fresh, and the processor drawing them was the limit, not the graphics card (15 to 40% busy). A bank is the same scenes drawn once and saved. Reading one with its targets takes 1.7 ms on the Mac against 12 to 16 ms to draw it.
- **Coverage.** The live test showed three things the training scenes never contain. Each is now a *kind* of scene in the bank, so a run can mix it in with one flag.

| What the training scenes lacked | Evidence | Bank kind |
|---|---|---|
| Markers set close together on a white page | Live frames: 6 quads built with a neighbour's corner; nothing found under 16 px. Training never puts two markers closer than 0.9 side; the phone picture has 0.63 and 0.73, the A4 sheet 0.25 and 0.4 | `page` |
| Markers under 14 px | Our reader read 31 of 36 real markers under 16 px given their corners; the network found 0 | `small` (and `page`) |
| Real backgrounds | 127 of the network's 245 quads on the live frames sat on background things | `photo` (needs a folder of photos) |

The training scenes were not too easy. They were too narrow. Making everything harder was tried (C8, wider ranges) and cost 0.053 on `dev_shadow`.

## 2. The kinds

Every kind is the v1 recipe (`TRAIN` plus `cast_shadow=0.3`) with one thing changed. They are defined in `src/data/bank.py`.

| Kind | What it is | Default number of scenes |
|---|---|---|
| `base` | The v1 recipe as it is | 40,000 |
| `page` | A white page of 1 to 20 markers in a row, a grid, or three sizes like the print sheet; gaps 0.25 to 1 side; smallest marker 10 to 64 px; sometimes labels under the markers and a dark frame round the page | 12,000 |
| `small` | Markers on their own, 10 to 28 px | 12,000 |
| `photo` | The v1 recipe on photos. Only drawn with `--backgrounds` | not built by default |
| `large` | Markers of 180 to 420 px, one or two a scene (the network finds nothing from 270 px) | not built by default |
| `soft` | The v1 recipe with every picture blurred by 0.5 to 1.3 px, as a real lens does (0.9 px on the MacBook camera) | not built by default |

- The small sizes start at 10 px, not lower. Section 6 says why.
- A marker whose shortest edge is under 8 px is in the picture but is neither rewarded nor punished. This is the rule the generator already had.
- What a scene holds: `base` 2.4 labelled markers (none under 14 px), `page` 6.5 (a third of them under 16 px), `small` 3.0 (nearly half of them under 16 px).

Page scenes can also be drawn fresh, without a bank: `--data page=0.25`. The other new settings are `page_side`, `page_gap`, `page_kinds` and `lens_blur`. With all of them at their defaults every old scene comes out exactly as before.

## 3. Build it

On the PC, after q2 has finished and the new code is pulled:

```
python scripts/23_make_bank.py
```

- Default: `--kinds base=40000 page=12000 small=12000`, 512 px, into `data/bank/`. That is 16.8 GB (0.26 MB a scene). Change the numbers to fit the disk.
- Time: the Mac draws about 40 scenes a second with 3 workers. The PC with 6 workers should need 5 to 10 minutes (worked out from 28 ms a scene, not measured).
- Add the photo kind: `python scripts/23_make_bank.py --kinds photo=12000 --backgrounds path/to/photos`.
- A kind that is already there with the same settings is skipped. `--force` draws it again.
- Every scene has its own seed, so the bank is the same with any number of workers, and one scene can be drawn again on its own. The script does that for 20 scenes of each kind when it finishes and stops if one differs.
- Each kind is a folder: `images.npy` (the pictures), `labels.npz` (corners and ids of every marker, with a flag for the cut or squashed ones training ignores), `meta.json` (settings, seed, counts).

## 4. Train from it

```
python scripts/09_train.py --out runs/b_base --steps 8000 --bank data/bank
python scripts/09_train.py --out runs/b_page --steps 8000 --bank data/bank --mix base=0.75 page=0.25
```

- `--mix` gives the share of each kind. Left out, it is `base` only.
- `--data` is refused together with `--bank`: the scenes are already drawn.
- `--size` must be the size the bank was built at (512).
- Each scene is given a random quarter turn when it is read, so one drawing serves four times. The labels turn with it.
- Targets are worked out from the labels at training time, so a change to the targets needs no new bank.

## 5. Two new test sets

`scripts/10_make_testsets.py` now also makes `dev_page`, `dev_small`, `test_page` and `test_small` (seeds 1106, 1107, 1006, 1007). Both recipes carry the blur measured on a real camera (0.7 to 1.1 px), and every marker in view is labelled.

- `dev_page`: clean pages of close-set markers, smallest marker 8 to 48 px.
- `dev_small`: clean markers on their own, 8 to 20 px.
- Both go below the 10 px that training starts at. A test set should show where the limit is, not assume it.

Found and read with the right id:

| | `dev_page` | `dev_small` |
|---|---|---|
| OpenCV, frame rule off | 0.711 | 0.350 |
| CNN v0, decoding as it was | 0.610 | 0.733 |
| CNN v0, new decoding (section 7) | 0.660 | 0.735 |
| The most the reader can give | 0.907 | 0.872 |

"The most the reader can give" is our reader on the true corners after the edge polish. A network that found every marker perfectly would score this. `python scripts/20_readers.py data/dev_page data/dev_small` prints the same thing before the polish, as its "true corners" rows: 0.946 and 0.890 here.

By marker side, v0 with the new decoding against that ceiling:

| Side (px) | `dev_small`: v0 | ceiling | `dev_page`: v0 | ceiling |
|---|---|---|---|---|
| under 10 | 0.083 | 0.545 | 0.000 | 0.164 |
| 10 to 13 | 0.794 | 0.909 | 0.032 | 0.871 |
| 13 to 16 | 0.986 | 0.993 | 0.678 | 1.000 |
| 16 to 24 | 1.000 | 1.000 | 0.766 | 1.000 |
| 24 to 40 | | | 0.957 | 1.000 |

- This is the live test's picture, now in sets that can be scored on the PC: on a page the network loses markers it reads easily on their own, and OpenCV is ahead there.
- On their own the network's limit is about 10 px, and OpenCV is far behind (0.350).
- What training can win is the gap to the ceiling: about 0.25 on `dev_page` and 0.14 on `dev_small`. Above the ceiling only a better reader or polish helps.
- `15_failures.py` now also prints the kinds by fine side bins and by the gap to the nearest marker.

## 6. How small is worth finding

The network's job is to hand the reader quads it can read. So the question was: given the true corners, down to what size does our reader give the right id, and when does it start to give a wrong one? Measured on 260 fresh scenes with the real camera's blur (0.7 to 1.1 px), nothing else added. Right and wrong ids:

| Side (px) | On their own: true corners | after the edge polish | On a page: true corners | after the edge polish |
|---|---|---|---|---|
| under 8 | 44 right, 13 wrong of 206 | 39 right, 11 wrong | 17 right, 17 wrong of 140 | 7 right, 23 wrong |
| 8 to 9 | 55, 2 of 111 | 47, 1 | 35, 3 of 116 | 11, 5 |
| 9 to 10 | 63, 0 of 85 | 62, 2 | 76, 2 of 133 | 42, 6 |
| 10 to 12 | 146, 0 of 164 | 143, 0 | 121, 0 of 145 | 88, 1 |
| 12 to 16 | 214, 0 of 214 | 213, 0 | 196, 0 of 196 | 195, 0 |

- **From 10 px the ids are safe:** 1 wrong id in 719 markers. From 12 px nearly every marker is read.
- **Under 10 px the reader starts to guess.** Under 8 px on a page it gives more wrong ids than right ones. A wrong id is the worst failure for a docking marker, so the network should not be taught to find markers this small. Training starts at 10 px. The soft reader behaves the same way.
- **A size guard may be needed.** A network trained from 10 px will still find some smaller markers. In tonight's failure tables look at the "under 10" row first: right reads against wrong ids. If wrong ids show up, the detector should not read quads under about 10 px.
- **The edge polish is the weak part on small page markers.** At 10 to 12 px on a page it turns 121 reads into 88. Its own error under this blur is 0.3 to 0.4 px there, when a cell is under 2 px wide. At 24 px and up it is 0.02 px. On markers standing alone it costs almost nothing from 9 px up.
- Whether the polish helps or hurts at 10 to 13 px on a page depends on the network's own corners. Corners 0.25 px off read better as they are (0.946 against 0.871 after the polish). Corners 0.45 px off read better after it (0.806 against 0.871). The queue measures which case we are in (section 8).

## 7. Three fixes that came with it

Feeding the decoder the *perfect* network outputs for page scenes showed that close-set markers could not be decoded at all. Share of quads with the right shape, from perfect outputs:

| Pages | As it was | Regroup off | + nearest-corner targets | + snap floor 2 px |
|---|---|---|---|---|
| 8 to 10 px, gaps 0.25 to 0.4 side | 0.456 | 0.510 | 0.947 | 1.000 |
| 10 to 14 px, gaps 0.25 to 0.4 | 0.512 | 0.741 | 0.998 | 1.000 |
| 14 to 20 px, gaps 0.25 to 0.4 | 0.673 | 0.994 | 1.000 | 1.000 |
| 20 to 40 px, gaps 0.25 to 0.4 | 0.847 | 0.994 | 1.000 | 1.000 |
| 8 to 14 px, gaps 0.6 to 1.0 | 0.870 | 1.000 | 1.000 | 1.000 |
| Markers on their own, 6 to 10 px | 0.998 | 1.000 | 1.000 | 1.000 |

So the 1/4-resolution design has no built-in limit here. Three small things did the damage:

1. **Targets (`src/data/targets.py`).** Where two corners are within two output cells, the later one overwrote the other's sub-cell step, so a corner's own cell could point at the neighbour's corner. Now each cell learns the step to the nearer corner. On the v1 recipe this changes 9 of 34,979 corner cells; on the `dev_hard` recipe none. Always on.
2. **Regroup (`src/detectors/cnn.py`).** When a corner finds no peak, regroup rebuilds the quad from the peaks around, and next to another marker it takes that marker's corner. New setting `both_quads`: if the regrouped quad can't be read, the quad from before regrouping is tried, so regroup keeps the little it adds on the old sets. Off by default.
3. **Snap radius.** The radius had a floor of 4 px, which on a 10 px marker reaches the marker next door. New setting `snap_floor`. 4.0 by default, as before.

With the two settings at their defaults the detector gives exactly the quads and ids it gave before. `11_evaluate.py` and `15_failures.py` take them as `--detector both_quads=true snap_floor=2`. Any other detector setting goes the same way, for example `polish=false`.

v0, same weights, decoding as it was against the new settings: `dev_hard` 0.945 and 0.945, `dev_shadow` 0.885 and 0.886, `dev_small` 0.733 and 0.735, `dev_page` 0.610 and 0.660 (34 markers gained, none lost).

## 8. The queue for it

`python scripts/17_queue.py --plan q3 --wait-for=` runs, in order (written `--wait-for=` because PowerShell drops an empty `""`):

1. The bank, and `dev_page` and `dev_small`.
2. v1 on all five dev sets with the decoding as it was and with the new settings (`v1_dec_old`, `v1_dec_new`), OpenCV's rows on the two new sets, and v1's failure kinds on them.
3. Five screening runs of 8,000 steps from the bank, each scored on the five sets with the new settings: `b_base`, `b_base_seed2`, `b_page` (25% pages), `b_small` (20% small), `b_page_small` (25% and 15%).
4. Failure kinds for `b_base`, `b_page` and `b_small` on the new sets. For `b_page` and `b_small` once more with the polish off (`outputs/failures/b_page_raw`, `b_small_raw`).
5. `outputs/queue/compare_screens3.md`.

Read it the usual way: wrong ids first, and a change counts only if it beats the gap between `b_base` and `b_base_seed2`.

Predictions, written before the runs:

- `v1_dec_new` against `v1_dec_old`: no loss on the three old sets, about +0.05 on `dev_page`.
- `b_page`: `dev_page` from about 0.66 to about 0.80 (ceiling 0.907), wrong-shape quads from 6% of the markers to under 2%, and 10 to 13 px on a page from 0.03 to over 0.5. The old sets stay within the noise.
- `b_small`: `dev_small` from about 0.74 to about 0.80 (ceiling 0.872), with 10 to 13 px from 0.79 to about 0.88. Little change on `dev_page`.
- Under 10 px: few reads in any run, and the first wrong ids.
- Polish off: about the same reads at 10 to 13 px, and no change from 16 px (these two sets are clean, so a right quad is read either way). If it reads clearly more at 10 to 13 px, the polish needs a mode for small markers.
- Bank runs train at least twice as fast as the 35 minutes a screen took.

## 9. What was checked

- **Old scenes unchanged.** With the new settings off, 208 scenes in seven cases are identical to the old generator's, picture and labels, and the random numbers stay in step. The cases: the training, clean and shadow recipes, the `dev_hard`, `dev_edge` and `dev_shadow` recipes, and an old settings list without the new entries.
- **Page labels.** On clean pages OpenCV reads the labelled id at the labelled place, same corner first, for 895 of 896 markers; the edge polish moves the label corners by 0.04 to 0.07 px; our reader given the label corners reads 2,647 of 2,647, the smallest 8 px (no lens blur in this check).
- **Bank equals fresh.** Scenes read from a bank and their targets equal the scene drawn fresh, for every scene tested, with 3 workers.
- **Turns.** On turned scenes OpenCV reads 303 of 309 markers at the turned labels, corner order kept.
- **Training.** `09_train.py` runs from a bank and with fresh page scenes; the loss falls. `08_check_targets.py` still gives recall 1.0000 and 0 px.
- **The queue.** `--plan q3 --quick` ran from start to finish on the Mac.

Not checked: anything on Windows, the photo kind (no photos on the Mac), and whether page training helps. The last one is what q3 is for.

## 10. Limits

- **A bank is finite.** An 8,000-step run reads 192,000 scenes, so each of the 40,000 base scenes comes round 4 to 5 times, in different turns. Fine for ranking screens. For the final 30,000-step runs draw fresh scenes (`--data page=0.25 ...`, no `--bank`) or build a bank about four times the size.
- **Bank runs are not comparable with the earlier screens,** which saw fresh scenes. `b_base` and `b_base_seed2` are the new baseline and noise floor.
- **The new test sets hold markers nobody can read.** Under 10 px the ceiling is 0.16 on pages and 0.55 on their own. Read these sets by size, not by the one number.
- **The size limit is the reader's and the polish's, not the network's.** Going under 10 px safely needs a better reader (C19) and a polish that copes with blur on cells under 2 px.

## 11. Added 3 Dec: the photo kind is built, and two photo test sets

Section 9 lists the photo kind as not checked. It now is. Results: `05-results.md`, section 16. Decisions: D96 to D100.

**The photos.** COCO val2017 from the official zip, in `C:\dev\val2017`, outside the repo. The last 1,000 by file name were moved to `C:\dev\val2017_heldout\dev` and `...\test` (500 each) before the bank was built. Do not move or rename these folders: the bank and the sets record their paths.

```
python scripts/23_make_bank.py --kinds photo=12000 --backgrounds C:\dev\val2017
python scripts/10_make_testsets.py --only dev_photo test_photo --backgrounds C:\dev\val2017_heldout
python scripts/09_train.py --out runs/b_ps_photo --steps 8000 --bank data/bank --mix base=0.45 page=0.25 small=0.15 photo=0.15 --val-every 2000
```

- **The `photo` kind** is the base recipe with a photo behind 70% of its scenes and a drawn background behind the rest. 12,000 scenes, 3.1 GB, 1.5 minutes to build on the PC (109 to 135 scenes a second with 6 workers), 28,740 markers. The 20 scenes drawn again matched the bank.
- **`dev_photo` and `test_photo`** (seeds 1108 and 1008) are `dev_clean`'s recipe with a held-out photo behind every picture. 300 pictures each, 1,799 and 1,800 markers.
- **`--backgrounds` in `10_make_testsets.py` now reaches only the two photo sets.** It names the held-out folder, and each set reads its own subfolder (`dev`, `test`). Without it the photo sets are skipped and every other set is built as before. Before this change the flag applied to every set, so one run could have replaced the existing sets with different pictures under the same names.
- **New setting `photo_share`** (default 0.7): the chance that a scene with photos to hand gets one. It is compared against the same single random draw as before, so every older scene comes out the same. Checked on `dev_clean`, `dev_page` and `dev_small`: identical byte for byte.

**What the screen showed, in one line each:**

- On real photos a network trained without them proposes about 60 junk quads a picture and takes 410 to 426 ms; with photos in training, 0.3 and 34 ms.
- The cost is finding at 8 to 10 px (0.857 → 0.808). Section 6 set the training floor at 10 px for the plain reader. With the learned reader that floor is worth another look: a `small` kind from about 7 px with `min_edge` 4.
- The `photo` kind only puts photos behind the base recipe. Photos behind pages and small markers are not built.
