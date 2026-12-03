# Decision log

Every decision in the project so far, with what was chosen, what it was chosen over, and why.
Decisions made before 26 Nov come from the lesson and session notes. Decisions marked **26 Nov** were made in the review session and are implemented in the new files.

How to read an entry:

- **Chose:** what we do
- **Over:** what we could have done
- **Why:** the reasoning
- **Evidence:** a measurement or test, where one exists
- **State:** kept, replaced, or to be tested

When a decision changes, add a new entry and mark the old one "replaced by Dxx". Do not edit history.

---

## A. Scope and method

### D1. The detector outputs 4 corners per marker
- **Chose:** 4 corners, clockwise.
- **Over:** bounding boxes.
- **Why:** corners are what pose estimation needs, and they are what OpenCV returns, so the two can be compared number for number. A box around a tilted marker says little about where the marker is.
- **State:** kept. Boxes remain the fallback if corners can't be made to work.

### D2. Compare at two levels: candidate and final
- **Chose:** candidate level (found a marker-shaped thing, id ignored) and final level (found it and read the right id).
- **Over:** one headline number.
- **Why:** OpenCV throws away candidates that fail decoding. A detection-only network has no such filter. Comparing a bare network with full OpenCV on precision would be unfair to the network; comparing only at candidate level would hide what reading costs.
- **State:** kept.

### D3. The network finds and traces; plain code reads
- **Chose:** the network does "spot" and "corners". A hand-written reader turns corners into an id.
- **Over:** a network that also outputs the id.
- **Why:** reading is a lookup in a table of 50 patterns. It needs no learning, it can be tested with perfect inputs, and it gives a strong "not a marker" filter for free. The brief marks id recognition as optional.
- **Evidence:** reader gets 1200 of 1200 with perfect corners.
- **State:** kept.

### D4. Build the evaluation before any model
- **Chose:** labels, scorer, scorer tests, baseline, then the network.
- **Over:** network first.
- **Why:** without a trusted scorer you can't tell a better model from a lucky one. The brief says method matters more than score.
- **State:** kept. It is the reason the review could re-measure everything in an hour.

### D5. One change per experiment, prediction first
- **Chose:** change one thing, write down what you expect, then compare.
- **Over:** changing several things until the number improves.
- **Why:** with several changes you can't say which one helped. A prediction written first shows whether you understand the system or got lucky.
- **Evidence:** the half-pixel test: predicted 0.6 to 0.9 px, measured 0.74 px.
- **State:** kept. The padding experiment broke this rule by accident (it changed distance to the frame and image size together), and that is why it could not find the cause. See D35.

### D6. Baselines are frozen; improvements are new rows
- **Chose:** the baseline is one detector, one setting, one dataset, written down once.
- **Over:** improving the baseline in place.
- **Why:** tuning OpenCV until it scores 100% on these 200 images would be fitting the test set. Every later result needs a fixed point to be compared with.
- **State:** kept.

### D7. Test data is never used for tuning
- **Chose:** three separate pools: training (endless, small seeds), validation (seed 2001), test (seeds 1001 to 1003, sweeps 3000+).
- **Over:** picking settings on the test set.
- **Why:** a score on data you tuned on is too optimistic. It is an exam the student has already seen.
- **State:** kept. **26 Nov:** seed ranges reserved in code.

---

## B. Data and labels

### D8. Train on synthetic images
- **Chose:** markers pasted onto backgrounds by our own generator.
- **Over:** collecting and hand-labelling photos.
- **Why:** unlimited images, exact labels, and difficulty we control. Hand labels are good to about 1 px at best, which is worse than the accuracy we want to measure.
- **Cost:** the gap between synthetic and real images. See D21 and the plan's real-photo phase.
- **State:** kept.

### D9. Labels are the corners we chose, never OpenCV's output
- **Chose:** the generator's own corners.
- **Over:** running OpenCV on the image and using what it returns.
- **Why:** OpenCV labels would be circular: the baseline would score itself. They would also be missing for every marker OpenCV fails on, and those are the markers the comparison is about.
- **Evidence:** OpenCV's corners sit 0.1 to 0.2 px inside the true ones (D13). Labels taken from OpenCV would carry that bias into the network.
- **State:** kept.

### D10. Pixel centres sit at whole numbers
- **Chose:** a pixel's centre is at (i, j). An S-pixel image runs from -0.5 to S - 0.5.
- **Over:** pixel corners at whole numbers.
- **Why:** this is OpenCV's own convention. Mixing the two shifts every corner by half a pixel.
- **Evidence:** right convention 0.20 px mean error; wrong one 0.74 px, all errors pointing the same way.
- **State:** kept. **26 Nov:** the same rule is applied when going between the image and the network's 1/4-size maps (D46).

### D11. Corners are listed from the marker's own top-left, clockwise
- **Chose:** TL, TR, BR, BL of the pattern, wherever that ends up in the image.
- **Over:** starting from the corner that is top-left in the image.
- **Why:** it is what OpenCV reports after decoding, and it is what pose estimation needs.
- **State:** kept for labels and for final-level output. The network itself is not asked to know this order (D44).

### D12. Marker sizes are drawn log-uniform, 20 to 200 px
- **Chose:** every doubling of size gets the same share.
- **Over:** uniform sizes.
- **Why:** apparent size goes with 1 / distance, so this matches a camera at random distances. It also gives enough small markers, the hard case: 30% under 40 px against 11% with uniform sizes.
- **State:** kept. Training uses 14 to 220 px, slightly wider than the test range, so the edges of the range are not the edges of what the network has seen.

### D13. Trust the labels over OpenCV when they disagree by 0.2 px
- **Chose:** treat the 0.2 px inward offset as OpenCV's bias.
- **Over:** treating it as a label error.
- **Why and evidence (26 Nov):** an area-exact render gives the same offset as the bilinear warp (0.08 to 0.19 px per edge with sub-pixel refinement, 0.35 to 0.42 px without). So the render is not the cause. OpenCV traces the outermost black pixels, which lie inside the true edge.
- **State:** kept, and now proven. The earlier guess (warp rounding) is withdrawn.

### D14. Tilt by moving each corner up to 15% of the side
- **Chose (22 Nov):** corner jitter as a cheap stand-in for perspective.
- **Why then:** quick, and every convex quad is a possible view of a square.
- **Problem:** the mix of shapes is wrong. A marker at 60° is half as wide as it is tall; 15% jitter never gets there.
- **State:** kept for `synthetic_v1` and `v2`, which are frozen. **Replaced for new data by D15.**

### D15. Tilt by a real 3D pose (26 Nov)
- **Chose:** turn a square in 3D (tilt up to 65°, any spin), view it through a pinhole camera at 1.5 to 15 side-lengths away, scale to the wanted size.
- **Over:** more jitter.
- **Why:** it produces the views a camera produces, in sensible proportions, and the tilt angle can be saved with the label so recall can be reported by tilt.
- **State:** in `pose_corners`, `src/data/scene.py`.

### D16. Markers never overlap; overlap is tested with circles
- **Chose:** bounding circles that include the quiet zone, with up to 50 tries per marker.
- **Over:** exact polygon overlap tests.
- **Why:** simple and safe. It sometimes rejects a spot that would have fitted, which costs nothing.
- **Consequence:** greedy matching in the scorer is safe, because two labels are never on top of each other.
- **State:** kept.

### D17. Each marker id appears once per image
- **Chose:** ids drawn without replacement.
- **Why:** with duplicate ids, "right place, wrong marker" could be scored as correct at final level.
- **State:** kept.

### D18. Render each marker near its final size
- **Chose:** draw the patch at about the size it will have in the image.
- **Over:** drawing one big marker and shrinking it.
- **Why:** shrinking a lot with bilinear sampling skips pixels and gives jagged edges that no lens produces.
- **State:** kept. In the new generator the patch is drawn at the longest side, so the warp only ever shrinks a little.

### D19. On a collision keep the size, move the marker
- **Chose (v2):** redraw only the position.
- **Over (v1):** redraw size and position.
- **Why:** big markers collide more. Redrawing the size quietly swapped them for small ones.
- **Evidence:** v1 had 51% / 32% / 17% in the three size bins against an expected 30% / 30% / 40%.
- **State:** kept.

### D20. A 1920x1080 canvas for v2
- **Chose:** a bigger canvas.
- **Over:** placing large markers first, or more tries.
- **Why:** two 200 px markers can't fit on 640x480 at all. Order and retries can't create space.
- **Evidence:** ordering moved the split from 37/36/27 to 36/35/29. The canvas gave 26/33/41.
- **Note (26 Nov):** the 26% is seed 0 drawing few small markers (26.8% drawn), not a fault. Other seeds give 29% to 33%.
- **State:** kept.

### D21. Backgrounds, light, blur, noise and cover in the training generator (26 Nov)
- **Chose:** every training image has a busy background and a random mix of degradations.
- **Over:** clean markers on grey.
- **Why:** a network learns what it is shown. Shown only clean markers on grey, it would learn "high-contrast square on flat grey" and fail on a desk. These conditions are also where an outline-based detector is weakest, so they are where the comparison is interesting.
- **State:** `src/data/scene.py`. Each effect has its own setting so it can be switched off for an experiment.

### D22. Drawn backgrounds by default, photos optional (26 Nov)
- **Chose:** backgrounds made in code, with `--backgrounds <folder>` to mix in photos.
- **Over:** requiring COCO.
- **Why:** the repo runs anywhere with no download, which a reviewer will appreciate. Photos are probably better; whether they are is experiment C4 in the plan.
- **State:** to be tested.

### D23. Marker-like distractors in the background (26 Nov)
- **Chose:** dark squares, hollow frames, checkerboards, random bit grids without a border, text.
- **Why:** the network must learn what a marker is *not*. Without near-misses in training it will fire on every dark square.
- **State:** to be tested (experiment C7).

### D24. Correct alpha blending in the new generator (26 Nov)
- **Chose:** `warped + (1 - alpha) * background`.
- **Over:** `alpha * warped + (1 - alpha) * background`, as in `paste_warped`.
- **Why:** the warped patch already fades at its rim. Multiplying by alpha again darkens the rim twice.
- **Evidence:** on a white background the old code gives rim pixels of 191 to 249 where every pixel should be 255.
- **Why it matters:** a dark outline around every pasted marker is a shortcut a network can learn, and it does not exist in real photos.
- **State:** `paste` in `scene.py`. `paste_warped` is untouched so v1 and v2 stay reproducible.

### D25. Cut-off and squashed markers are "ignore", not "background" (26 Nov)
- **Chose:** markers with a corner outside the frame, or a side under 8 px, are masked out of the loss.
- **Over:** treating them as background, or as normal markers.
- **Why:** a marker that is 80% visible is not background, so punishing a detection there teaches something false. It also can't be labelled with 4 visible corners. Leaving it unscored is the honest choice.
- **State:** `encode` in `src/data/targets.py`.

### D26. Images are saved as PNG
- **Chose:** PNG.
- **Over:** JPEG.
- **Why:** JPEG smears exactly the edges that corners are measured from. JPEG artefacts are added on purpose as a degradation, where they can be controlled.
- **State:** kept.

### D27. One `labels.json` per dataset, with the settings saved in it
- **Chose:** a `meta` block holding seed, canvas, counts and, for new sets, every generator setting and the OpenCV version.
- **Why:** a seed alone does not define a dataset. The same seed with different settings gives different images.
- **State:** kept and extended.

### D28. Test sets built for the question, not at random (26 Nov)
- **Chose:** `test_clean` (is anything broken), `test_hard` (everything at once), `test_edge` (every marker against the frame), and sweeps that change one condition at a time.
- **Over:** one large random test set.
- **Why:** v2 had 12 markers in the hardest edge bin. No conclusion survives an error bar that wide. Placing markers where the question is gives about 300 per bin for the same effort.
- **State:** `scripts/10_make_testsets.py`, `scripts/11_evaluate.py --sweep`.

---

## C. Evaluation

### D29. One marker format for labels and every detector
- **Chose:** `{"corners": (4, 2) float array, "id": int, "score": float}`. id -1 means not read.
- **Why:** the scorer then needs no special cases, and a new detector only has to speak this format.
- **State:** kept. `CNNDetector` and `OpenCVVariant` both return it.

### D30. Loose matching: centre within half a side, one to one
- **Chose:** a prediction matches a label if its centre is within half the *label's* side. Most confident first, each label claimed once.
- **Over:** strict matching (corners within a pixel).
- **Why:** with strict matching a detection 3 px off counts as a miss *and* a false alarm, and its error never reaches the accuracy statistics. Loose matching asks "same marker?" and leaves "how accurate?" to the corner error.
- **Weak spot found 26 Nov:** a small square inside the marker also passes. See D34.
- **State:** kept for final level.

### D31. Corner error in pixels, not overlap
- **Chose:** mean distance over the 4 corners; report median and 95th percentile.
- **Over:** intersection over union.
- **Why:** overlap saturates. A 200 px marker 4 px off scores 0.96, higher than a 40 px marker 1 px off (0.95).
- **State:** kept.

### D32. Report shift and shrink separately
- **Chose:** mean signed offset (catches a shift) and perimeter ratio (catches a shrink or growth).
- **Why:** the mean distance hides the cause. A shift points to a convention bug, a shrink to an edge-definition problem.
- **Evidence:** this is how the half-pixel bug and OpenCV's inward bias were told apart.
- **State:** kept.

### D33. Counts are pooled over all images
- **Chose:** add up hits, misses and false alarms over the dataset, then divide once.
- **Over:** averaging per-image precision and recall.
- **Why:** an image with 1 marker should not weigh as much as one with 20.
- **State:** kept.

### D34. Strict recall at candidate level (26 Nov)
- **Chose:** next to loose recall, report recall where the corner error must also be under 15% of the side.
- **Why:** 21 of OpenCV's "candidates" on missed markers turned out to be white cells inside the pattern (0.15x to 0.46x the marker's size). Loose matching accepted them and produced a false lead.
- **Why 15%:** a quad that is the right marker but sloppy is a few percent off. A quad that is the quiet zone outline is 24% off, and an inner cell is 50% or more. 15% separates them.
- **State:** `label_table` in `src/evaluation/report.py`. `metrics.py` is unchanged.

### D35. When the suspect is a setting, change the setting (26 Nov)
- **Chose:** test `minDistanceToBorder` by setting it to 0.
- **Over:** padding the image.
- **Why:** padding changes two things at once. One parameter changes one thing.
- **Evidence:** 44 misses became 0 with nothing else changed.
- **State:** a rule for future diagnosis.

### D36. Every recall comes with its error bar and its n
- **Chose:** standard error sqrt(p(1-p)/n) and the count, for every bin. Zero misses in n means "under 3/n", not "never".
- **Why:** a bin of 15 markers can't support a conclusion, and the table should make that visible.
- **State:** kept.

### D37. Compare detectors per fine bin on the same data
- **Chose:** recall by size, by distance to the frame, by tilt, by cover. Never headline recall across datasets.
- **Why:** overall recall is a weighted average. v2's recall rose from 0.963 to 0.989 with the same detector, only because the larger canvas has fewer markers near the frame.
- **State:** kept.

### D38. Paired comparison (26 Nov)
- **Chose:** on the same markers, count "only A found it" and "only B found it", and test whether that split could be chance.
- **Over:** comparing two recalls with independent error bars.
- **Why:** both detectors see the same markers, so most of the randomness cancels. Far fewer markers are needed to show a real difference. Your lesson note proposed this; it is now in `paired` in `report.py`.
- **State:** printed by `11_evaluate.py`.

### D39. The scorer has its own tests
- **Chose:** hand-worked cases with known answers before trusting any score.
- **Evidence:** 14 of 14 checks pass.
- **State:** kept. The same idea is applied to the network's targets (D56).

---

## D. The OpenCV baseline

### D40. The frozen baseline is OpenCV default with sub-pixel refinement
- **Chose:** default parameters, `CORNER_REFINE_SUBPIX`, `DICT_4X4_50`, on `synthetic_v1`.
- **Why:** it is what most people would run. Sub-pixel refinement is on because without it corners are whole numbers and the accuracy comparison would be unfair to OpenCV.
- **Evidence:** median error 0.25 px with it, 0.67 px without.
- **State:** kept. Recall 0.963, precision 1.000.

### D41. Padding is a diagnosis, not a fix
- **Chose (22 Nov):** not to adopt padding into the baseline.
- **Why:** the mechanism was not understood, and a real frame cut-off can't be padded away.
- **State:** kept. The mechanism is now known (D42).

### D42. Report OpenCV twice: default, and with the frame rule off (26 Nov)
- **Chose:** a second row with `minDistanceToBorder = 0`.
- **Over:** only the default; or silently replacing the default.
- **Why:** from OpenCV 4.12 the rule is applied to the largest square of a group and drops the real marker with it. This is a known cause with a one-line cure, not tuning. Showing both rows is fair to OpenCV and keeps the frozen row intact.
- **Evidence:** v1: 44 misses to 0. v2: 13 to 1. No false positives. OpenCV 4.10 and 4.11 have 0 misses with the default.
- **Consequence:** the CNN is compared against the *fixed* OpenCV. Beating a detector with a known bug proves little.
- **State:** `src/detectors/opencv_variants.py`.

### D43. Pin and record the OpenCV version
- **Chose:** `opencv-python==5.1.0.95` in `requirements.txt`, and the version written into every new dataset's `meta`.
- **Why:** the baseline changed between 4.11 and 4.12. A result without a version can't be reproduced.
- **State:** kept.

---

## E. The detector

### D44. Centre heatmap, corner steps, corner heatmap, sub-cell step (26 Nov)
- **Chose:** one network with four outputs (option E in `docs/03-detector-design.md`).
- **Over:** box detector plus corner network plus reader (DeepArUco++); off-the-shelf YOLO-pose; centre and steps only; corners and grouping only; segmentation; a transformer.
- **Why:** one pass, no anchors, small enough for the Jetson. Corners are found where they are (precise) and grouped by the centre (robust). Each part can be switched off to measure what it adds.
- **State:** implemented, lightly trained. To be trained properly.

### D45. The network may start from any corner (26 Nov)
- **Chose:** the loss tries all 4 starting corners and keeps the best.
- **Over:** asking for the marker's own top-left first.
- **Why:** the border looks the same from all four sides. To know the first corner the network would have to read the bits, which it can't on small or blurred markers. When it can't decide, the answer with the lowest average error is the middle of the marker, and all 4 corners collapse there.
- **Consequence:** the reader fixes the order afterwards, which it already does.
- **State:** `quad_loss` in `src/models/losses.py`. Experiment C3 tests it.

### D46. Outputs at 1/4 of the image size
- **Chose:** one output cell per 4x4 pixels.
- **Over:** 1/8 (cheaper) or 1/2 (finer).
- **Why:** a 20 px marker is 5 cells wide at 1/4, enough to keep its corners in separate cells. At 1/8 it would be 2.5. At 1/2 the two heads would cost four times as much.
- **State:** `STRIDE = 4` in `src/data/targets.py`.

### D47. Grey input, scaled so mid-grey is 0
- **Chose:** one channel, (value - 127.5) / 64.
- **Over:** colour; scaling to 0..1.
- **Why:** the marker is black and white, so colour adds cost and nothing else. With mid-grey at 0, the zeros the first layer pads with at the frame mean mid-grey, a neutral surround. With 0 meaning black, the frame would look like a black border, which is exactly what a marker's edge looks like.
- **State:** `to_input` in `targets.py`.

### D48. A small plain network, trained from scratch
- **Chose:** 3x3 convolutions, ReLU, batch norm, residual blocks; widths 16/24/48/96/160; 1.83 M parameters.
- **Over:** a pretrained backbone; depthwise convolutions.
- **Why:** the task is simple patterns and we have endless data, so pretraining on photos of dogs helps little. Plain layers are what TensorRT runs best and are easy to explain.
- **State:** `src/models/markernet.py`. Experiment C6 tests a narrower one.

### D49. Coarse maps are merged back into fine ones
- **Chose:** a top-down path from 1/32 to 1/4.
- **Why:** deciding "is this a marker" on a 200 px marker needs a wide view (coarse map). Placing its corner needs fine position (fine map). Adding them gives both.
- **State:** kept.

### D50. Focal loss for the heatmaps
- **Chose:** the CornerNet form: only the exact cell is positive; neighbours are punished less.
- **Over:** plain cross-entropy or squared error.
- **Why:** a 512x512 image has 16,384 cells and about 3 centres. Plain losses are swamped by easy background. The output bias starts at -2.19 (about 10% "on") for the same reason.
- **State:** `focal_loss` in `losses.py`.

### D51. Corner-step loss is measured as a share of the marker side
- **Chose:** absolute error divided by the side.
- **Over:** absolute error in pixels.
- **Why:** in pixels a 200 px marker's errors dominate and small markers are neglected. As a share of the side, every size counts the same.
- **State:** kept.

### D52. The cells around a centre learn the same corners
- **Chose:** the centre cell and its 8 neighbours all predict the marker's corners.
- **Over:** the centre cell only.
- **Why:** the heatmap peak can land one cell off. Then the corners are read from a cell that was never trained, and they are garbage.
- **State:** `encode` in `targets.py`.

### D53. Peaks, not box suppression
- **Chose:** a detection is a cell that beats its 8 neighbours and a threshold. Two quads whose centres are within half a side are merged.
- **Over:** overlap-based suppression.
- **Why:** markers don't overlap, so a peak per marker is enough. Fewer settings to tune.
- **State:** `find_peaks`, `suppress` in `src/detectors/cnn.py`.

### D54. Rough corners snap to the nearest corner peak
- **Chose:** within the larger of 4 px and a quarter of the side; each peak used once; no peak means keep the rough corner.
- **Why:** a quarter side is generous for a rough guess and still less than half the distance to the next corner of the same marker. Keeping the rough corner means a covered corner does not lose the marker.
- **State:** `snap` in `cnn.py`. Experiment C2 tests it.

### D55. Polish corners by fitting a line to each side (26 Nov)
- **Chose:** `polish_edges`: find the dark-to-bright step along each side, fit a line, cross the lines.
- **Over:** OpenCV's `cornerSubPix`; no polish; a second network.
- **Why:** a corner window on a small marker is 3x3 px and only fixes errors under about 1 px. A side gives dozens of measurements and has no inward bias.
- **Evidence:** see `docs/05-results.md`, corner polish table.
- **Cost:** assumes straight sides, so lens distortion will reduce the gain on real photos.
- **State:** default in `CNNDetector`. Also offered as a row on top of OpenCV, so the gain is credited to the polish and not to the network.

### D56. A round-trip test for targets and decoder (26 Nov)
- **Chose:** turn labels into targets, feed the targets to the decoder as if they were a perfect network's output, and demand the labels back.
- **Why:** it is the oracle test idea from the reader, applied to the network's plumbing. If this fails, no amount of training helps, and the bug is found without training anything.
- **Evidence:** recall 1.0000, error 0.0000 px.
- **State:** `scripts/08_check_targets.py`. Run it after any change to `targets.py` or the decoder.

### D57. The reader also checks the black border (26 Nov)
- **Chose:** reject a quad if more than 4 of its 20 border cells read white.
- **Over:** the 16 data bits only.
- **Why:** about 5% of random bit patterns pass the 1-wrong-bit cut-off. OpenCV rarely feeds its reader junk; a network will. With the border check, junk passes about 1 time in 3,000.
- **Why 4:** OpenCV's own rule allows 35% of border bits wrong. 4 of 20 is 20%, stricter, and still rejected no clean marker in the turn test.
- **State:** `read_marker` in `cnn.py`. `decoder.py` is unchanged.

### D58. Fix at most 1 wrong bit
- **Chose (24 Nov):** `max_wrong = 1`.
- **Why:** markers in this dictionary differ by at least 4 bits. With 1 wrong bit the right marker is always nearest. With 2 there can be a tie. A missed marker costs a little recall; a wrong id is a false positive that something may act on.
- **State:** kept. `max_wrong = 0` against `1` is still an open one-line experiment.

### D59. The reader flattens to 48x48 and reads the middle of each cell
- **Chose (24 Nov):** 8 px per cell; average the middle half; threshold halfway between the darkest and brightest cell.
- **Why:** cell edges are blurred, so the middle is the cleanest part. A threshold from the marker's own range adapts to its brightness.
- **State:** kept.

---

## F. Training

### D60. Fresh images every step
- **Chose:** an endless stream from the generator.
- **Over:** a fixed training set on disk.
- **Why:** the network can't memorise what it never sees twice, and no disk space is needed.
- **Cost:** the processor has to keep up with the graphics card. If it can't, raise `--workers`.
- **State:** `src/data/stream.py`.

### D61. Training settings
- **Chose:** AdamW, learning rate 0.002 with 300 warm-up steps and cosine decay, batch 24, 512x512 crops, 30,000 steps, half precision on the graphics card, gradient clipping at 10.
- **Why:** common, forgiving defaults for a small network. Crops of 512 hold a 200 px marker with room around it. The loss itself runs in full precision because half floats are too coarse for logarithms.
- **State:** defaults in `scripts/09_train.py`. None of these has been tuned; they are a starting point.

### D62. Validation is fixed, half clean and half hard
- **Chose:** 80 scenes from seed 2001, scored with the real decoder and the real scorer.
- **Over:** watching the loss.
- **Why:** loss is not the goal; found markers are. Scoring with the project's own `evaluate` means training and final evaluation can't disagree about what "good" means.
- **State:** kept. The best checkpoint is chosen by F1 at candidate level.

### D63. Runs on cuda, then mps, then cpu
- **Chose:** pick the best available device automatically.
- **Why:** a constraint from day 1: the PC goes on 22 Dec and the Mac has to be able to run everything.
- **State:** `pick_device`.

---

## G. Speed

### D64. Argue speed by operation count against a known model
- **Chose:** count operations, compare with YOLOv8n, and use published Jetson timings for YOLOv8n.
- **Over:** claiming a frame rate.
- **Why:** there is no Jetson to measure on, and the brief says no deployment is needed. An argument with stated assumptions is honest; a number would not be.
- **Numbers:** 18.4 GFLOPs at 1280x720, about 2.1 times YOLOv8n at 640x640.
- **State:** `scripts/12_benchmark.py`.

---

## H. Engineering and process

### D65. Project lives in `C:\dev\BlackswanSpace`, outside OneDrive
- **Why:** cloud sync breaks virtual environments, datasets and checkpoints.

### D66. Git and GitHub from the first working script
- **Why:** the deliverable is a repository, and a commit hash is how a result is tied to the code that made it.

### D67. `/data/`, `/outputs/` and `/runs/` are not in git
- **Why:** they are generated and can be rebuilt. The leading slash matters: plain `data/` would also hide `src/data/`.
- **26 Nov:** `/runs/` added for training runs and weights.

### D68. `opencv-python`, not the contrib build
- **Why:** ArUco moved into the main package in 4.7. One fewer dependency.

### D69. Shared code in `src/`, numbered scripts in `scripts/`
- **Why:** a file whose name starts with a digit can't be imported, so anything used twice lives in `src/`. The numbers record the order things were built.

### D70. New files only in the review session (26 Nov)
- **Chose:** every change is a new file. Files you typed are untouched, except one line added to `.gitignore`.
- **Why:** your typed files are your learning record and your frozen baseline. New behaviour sits beside them: `opencv_variants.py` beside `opencv_aruco.py`, `read_marker` around `decoder.py`, `report.py` beside `metrics.py`, `paste` beside `paste_warped`.

### D71. Real files and ghost copies (26 Nov)
- **Chose (by you):** runnable code in `src/` and `scripts/`, with identical copies in `.ghost/`.
- **Why:** you can train today, and still type any file later to learn it.

### D72. Training stops on day 24
- **Why:** the PC is sold on 22 Dec. The last days are for measuring and writing, which need no graphics card.

### D100. Photos stay in the training recipe; the 10 px floor gets looked at again (3 Dec)
- **Chose:** the final recipe keeps a share of photo scenes. In the screen it was 15% of the `photo` kind, which puts a real photo behind about one training scene in ten.
- **Over:** leaving photos out and trusting the reader to reject the junk; or dropping photos because of what they cost on small markers.
- **Why:** the reader already rejects the junk, so the gain is not accuracy. It is time. Every junk quad goes through the edge polish and the reader, and on real photos a network trained without them proposes about 60 a picture. A detector that runs at 2.4 pictures a second on a busy background does not meet a 20 FPS target, however good its recall. The cost is 5 points of finding in markers of 8 to 10 px, a size training does not cover at all (D92).
- **Evidence:** `05-results.md`, section 16. On `dev_photo`: junk quads 58.1 and 61.6 a picture → 0.3 and 0.3; time 410 and 426 ms → 34 and 34 ms; reads +12 and +9 markers; false alarms 2 and 1 → 0 and 0. On `dev_small`: −25 and −29 markers, all at 8 to 10 px.
- **Next:** one screen with small markers from about 7 px and `min_edge` 4 in place of `small`, in the photo recipe, two seeds. That revisits D92. The photo share of the final bank is still to be chosen; 10% was enough here.
- **State:** kept. The follow-up screen is proposed, not run.

### D99. Two checks for chance: a second seed, and resampling pictures (3 Dec)
- **Chose:** before believing the drop on `dev_small`, (1) rerun both recipes with seed 2, and (2) resample the 300 pictures with replacement 4,000 times and read the 95% range of the difference.
- **Over:** the per-marker error bar or sign test alone; or acting on seed 1.
- **Why:** two different kinds of chance are in the number. Markers in one picture share its background and blur, so they are not independent, and an error bar that treats them as independent is too narrow. Resampling whole pictures asks: would other pictures show the same difference between these two sets of weights? The seed asks something else: would another training run of the same recipe show it (D85)? A result needs both.
- **Evidence:** seed 1 showed −12 on `dev_page` and −25 on `dev_small`. The range over pictures put `dev_page` inside chance (−26 to +1) and `dev_small` outside it (−43 to −7). Seed 2 then gave 0 and −29. The two checks agreed, and the seed-1 table alone would have reported a cost on pages that is not there.
- **State:** kept. The resampling was done by hand this session; it is to be added to `src/evaluation/report.py` so every table can carry it.

### D98. Screen a change against the recipe we will ship (3 Dec)
- **Chose:** photos were tested by moving 15 points of the base share to the `photo` kind in `b_page_small`'s mix (base 0.60 → 0.45, page 0.25, small 0.15, photo 0.15).
- **Over:** a screen against `b_base`, as the plan's step 5 first said.
- **Why:** the final network uses the page and small mix. A screen against `b_base` could not say whether photos help, or cost anything, once pages and small markers are in. Taking the share out of base leaves pages and small markers where they were, so it stays one change.
- **Evidence:** the cost that turned up is on small markers. A screen against `b_base`, which has no small markers in training, could not have shown it.
- **Prediction first:** written before the result (`05-results.md`, section 16.2), and partly wrong.

### D97. `dev_photo` and `test_photo`: the clean recipe on held-out photos, built by a script that cannot overwrite the other sets (3 Dec)
- **Chose:** two new sets with `dev_clean`'s recipe and a held-out photo behind every picture (`photo_share=1.0`). In `10_make_testsets.py`, `--backgrounds` now reaches only these two sets, each reads its own subfolder (`dev`, `test`), and without it they are skipped.
- **Over:** measuring junk only on the Mac's 37 live frames; a hard recipe on photos; `--backgrounds` applying to every set, as it did.
- **Why:**
  - No set on the PC had a real background. There, a photo screen could only have shown that photos do no harm, never that they help.
  - With `dev_clean`'s recipe the background is the only difference from `dev_clean`, so a change in the score comes from the photos and nothing else.
  - Every set writes to `data/<name>`. One run with `--backgrounds` and no `--only` would have replaced the existing `dev` and `test` sets with different pictures under the same names, and every earlier number would have stopped being reproducible without anyone noticing.
- **`photo_share`:** the generator put a photo behind 70% of scenes when it had photos. The 0.7 is now a setting with the same default, compared against the same single random draw, so no other random number moves.
- **Evidence:** `dev_clean`, `dev_page` and `dev_small` built with the old and the new code are identical byte for byte.
- **State:** kept. `test_photo` is built and has not been scored.

### D96. Hold photos out before anything is trained (3 Dec)
- **Chose:** COCO val2017 from the official zip (5,000 photos, 0.8 GB). The last 1,000 by file name were moved out before the bank was built, then split 500 for `dev` and 500 for `test`. Training draws from the other 4,000.
- **Over:** the full COCO 2017 from Kaggle (about 25 GB, needs a login); training on all 5,000 and finding other photos later; splitting after training.
- **Why:** a test on photos the network trained on says little. And once a bank is built, nobody can say which photos the network has seen unless the split came first. Doing it first cost one command.
- **Limit:** the held-out photos come from the same collection as the training photos. So `dev_photo` tests unseen photos, not an unseen kind of scene. The recorded real set is the test for that.
- **State:** kept. The folders must not be moved or renamed: the bank and the sets record their paths.

### D95. `v2`: 60% base, 25% pages, 15% small, read by `reader_r2` (27 Nov)
- **Chose:** `v2` is v1's recipe with 25% page scenes and 15% small-marker scenes, 30,000 steps from the bank, the new decoding (D91) and the learned reader (D94).
- **Over:** pages alone or small markers alone; the adaptive reader.
- **Why:** in q3 the mix kept both gains (`dev_page` 0.898, `dev_small` 0.842) and cost nothing measurable on the old sets.
- **Evidence:** `05-results.md`, section 15. With `reader_r2`: `dev_hard` 0.987, `dev_shadow` 0.999, `dev_page` 0.991, `dev_small` 0.959, no wrong ids. `v2_seed2` is within 0.005 of `v2` on every set.
- **State:** the best result so far. The final training (9 to 13 Dec) repeats it with three seeds and adds photos (D100).

### D94. The learned reader reads every marker, with its threshold picked strict (27 Nov)
- **Chose:** the learned reader (D84) replaces the adaptive one. Its settings are picked in this order: no mistake on held-out crops first, then the strictest settings within 0.5% of the most reads. `reader_r2`, marker score 0.95.
- **Over:** the adaptive or soft reader; a size guard that refuses to read quads under 10 px; picking the threshold that reads the most.
- **Why:** once the network found small markers, the plain readers started to give wrong ids (q3: 14 for `b_page` on `dev_page`, 8 for `b_small` on `dev_small`). A wrong id is the worst failure for a docking marker: a missed marker costs a frame, but a wrong id is believed. So the threshold is a safety setting, not a recall setting.
- **Evidence:** on `v2`, false alarms on the six dev sets fell from 27 (adaptive) to 2, with no wrong id, while reads rose on every set. On real junk from the live frames (615 quads): learned 0 accepted, soft 8, adaptive 21. On the live frames the stricter threshold (0.8) gave 147 reads and 0 wrong; 0.2 gave one wrong read.
- **Open:** the CNN rows now mix finding with reading. OpenCV's squares read by the learned reader is the missing row.

### D93. Keep the edge polish (27 Nov)
- **Chose:** the polish stays on for every marker size.
- **Over:** switching it off under about 13 px, where a cell is under 2 px wide and the polish's own error was expected to hurt.
- **Evidence:** with the polish off `b_page` fell from 0.898 to 0.848 on `dev_page` (wrong-shape quads 88 → 170) and `b_small` from 0.847 to 0.708 on `dev_small` (wrong ids 8 → 23).
- **Why the prediction was wrong:** it assumed the network's own corners are good to 0.25 px on small markers. They are rougher, so the polish still helps.

### D92. Training starts at 10 px (27 Nov)
- **Chose:** the `small` kind draws sides of 10 to 28 px. The older rule stays: a marker with an edge under 8 px is in the picture but is neither rewarded nor punished.
- **Over:** teaching the network markers down to 8 px, the sizes `dev_small` and `dev_page` hold.
- **Why:** the network's job is to hand the reader quads it can read. Given the true corners, the plain reader is safe from 10 px (1 wrong id in 719 markers) and starts to guess below it; under 8 px on a page it gives more wrong ids than right ones.
- **Evidence:** `07-scene-bank.md`, section 6.
- **State:** to be looked at again (D100). The floor was set for the plain reader. The learned reader reads below 10 px without wrong ids, and on 3 Dec the missing sizes turned out to be where photo training costs.

### D91. Three faults found by feeding the decoder perfect outputs (27 Nov)
- **Chose:** (1) where two corners fall within two output cells, each cell learns the step to the nearer corner; (2) `both_quads`: if the regrouped quad cannot be read, try the quad from before regrouping; (3) `snap_floor=2`: the snap radius may shrink to 2 px, not 4.
- **Over:** blaming the network or the 1/4-resolution design for the misses on close-set markers, and retraining.
- **Why:** the decoder was given the *perfect* outputs for page scenes and still built right-shaped quads for only 0.46 to 0.85 of the markers. A fault that survives perfect inputs is in the decoder.
- **Evidence:** 1.000 after the three fixes. On v1's weights `dev_page` +0.027 and nothing lost on the other sets.
- **State:** (1) always on. (2) and (3) are settings, passed as `--detector both_quads=true snap_floor=2`; they become the defaults.

### D90. Wider, not harder: pages and small markers as their own kinds of scene (27 Nov)
- **Chose:** new kinds of training scene for what the live test showed was missing: `page` (markers close together on a white page) and `small` (markers of 10 to 28 px). `photo`, `large` and `soft` are defined for later.
- **Over:** making every scene harder (wider ranges of ink, paper and tilt), which cost 0.053 on `dev_shadow` in the first queue.
- **Why:** on the live frames the misses were finding, not reading. Training had no marker under 14 px, none closer than 0.9 side to another, and no white page. The scenes were not too easy, they were too narrow.
- **Evidence:** `b_page_small` against `b_base`: `dev_page` +0.249, `dev_small` +0.162, markers not spotted on pages 364 → 0. On the live frames, with the learned reader, 147 of 161 read, against 110 for v0.

### D89. A bank of scenes drawn once (27 Nov)
- **Chose:** `23_make_bank.py` draws the training scenes once and saves them; `09_train.py --bank data/bank --mix ...` reads them. Each scene has its own seed and gets a random quarter turn when read.
- **Over:** drawing every scene fresh during training.
- **Why:** the processor drawing scenes was the limit, not the graphics card (15 to 40% busy). And a bank makes "which kinds of scene, in what shares" one flag.
- **Evidence:** 21.5 to 22 training steps a second against about 4. An 8,000-step screen takes 6.5 minutes against about 35, so one idea with two seeds is screened and scored in about 20 minutes.
- **Limits:** a bank is finite, so scenes repeat; final runs need fresh scenes or a bank about four times bigger. Bank runs are compared with bank baselines (`b_base`, `b_base_seed2`), not with the earlier fresh-scene screens.

### D88. No network part adopted yet; GPU timings are not evidence of speed (27 Nov)
- **Chose:** keep the basic block, ReLU and batch norm for now. Inverted bottleneck and ConvNeXt stay as candidates for cost: 13.8 and 13.9 GFLOPs against 18.4, 1.03 M parameters against 1.83 M, with no measured accuracy loss.
- **Over:** adopting the parts with the biggest single-seed gains (ConvNeXt +0.017, inverted +0.015, SiLU +0.012 on `dev_shadow`).
- **Why:** all of those are about the size of the seed noise (+0.011, D85). On the PC's GPU every variant takes 4 to 6 ms at every input size, so the times measure launch overhead, not the network. Fewer GFLOPs in depthwise convs don't guarantee a faster network either.
- **Next:** second seeds in q2. A cheaper part is only adopted after a CPU or Jetson timing.

### D87. Thrown shadows in training: the next baseline, and a slip corrected (27 Nov)
- **Chose:** `v1` = v0 + `cast_shadow=0.3`, trained at full length in q2 as the likely new baseline.
- **Why:** the only large gain so far: +0.064 on `dev_shadow` (116 markers gained, 1 lost) at 8k steps, with no loss elsewhere.
- **Slip:** that run used all three shadow kinds, so blinds and dapple weren't unseen, as D74 intended. The +0.064 measures shadows it has seen. `s_c10_edge` (edge only) answers the unseen question. For the report both matter: generalisation to unseen kinds is the scientific question; training on all kinds is the practical recipe.
- **State:** running.

### D86. Keep 30,000 steps (27 Nov)
- **Chose:** 30,000 steps stays the full training length.
- **Over:** 60,000.
- **Evidence:** `v0_long` sharpened the network's own corners as predicted (validation 0.207 → 0.179 px, p95 0.89 → 0.66) but not the detector: the edge polish redoes the corners (`dev_hard` 0.11 → 0.10 px), `dev_hard` recall is unchanged and `dev_shadow` fell 0.014 (16 gained, 42 lost), more than the 0.006 between the two 30k seeds. Twice the GPU time for no gain.
- **Note:** this holds for the current data. If the data changes a lot (shadows, real photos), longer training gets one more check in phase E.

### D85. The seed sets the bar, not the per-marker sign test (27 Nov)
- **Chose:** a change counts only if it beats the spread between seeds of the baseline, preferably with two seeds of its own. The sign test stays as a description of how two runs differ.
- **Over:** trusting the paired sign test alone (D82).
- **Why:** `s_base` and `s_base_seed2`, the same setup with a different seed, differed by +0.011 on `dev_shadow` with p = 0.018. The test asks whether two sets of weights read different markers, and any two runs do. It treats the markers as the only randomness, but the training run is random too.
- **Evidence:** seed gaps: `dev_shadow` 0.011 at 8k and 0.006 at 30k; `dev_hard` 0.001 to 0.002; `dev_clean` 0.
- **State:** q2 adds a third `s_base` seed and second seeds for SiLU, inverted and ConvNeXt.

### D84. A learned reader as a second stage, compared reader against reader (26 Nov)
- **Chose:** a tiny CNN that reads the 16 bits from the flattened 32x32 marker, followed by the existing dictionary matcher. Two comparisons: readers alone on identical corners (true, nudged, detected), and whole pipelines on `dev`.
- **Over:** a bits head on the main network (1/4 resolution is too coarse for small markers, and it would mean retraining the detector); a 50-way id classifier (always names an id, so it loses the Hamming check that turns doubtful reads into rejections).
- **Why:** reading is now the weak point (v0 validation: 9 of 228 found but not read). A learned reader can be trained on exactly the failure cases (shadows, blur, imperfect corners), and the plain reader stays as the baseline. Comparing readers on identical corners separates "better reading" from "better corners".
- **Raised by:** Benas, who proposed getting the id from the CNN and comparing it with OpenCV. Clarified on the way: the current id reader is our own plain code, not OpenCV's.
- **Guard:** wrong ids are reported before recall. A reader that reads more but also gets more ids wrong is not an improvement for docking.
- **State:** to build next session, after reading the `v0` failure breakdown (C19, design in `02-plan.md` C.5).

### D83. Test longer training from scratch, and last (26 Nov)
- **Chose:** `v0_long`, a new 60,000-step run from scratch, placed at the end of the overnight queue.
- **Over:** resuming `v0` past step 30,000, or putting the long run first.
- **Why from scratch:** the learning rate follows a cosine curve and was down to 2e-5 (1% of the start) at step 30,000. Part of v0's late improvement came from that shrinking step size. Resuming at that rate would hardly move. The fair question is "the same schedule, stretched".
- **Why last:** the gain is likely small. Between steps 20,000 and 30,000 corner error went from 0.217 to 0.207 px, about the noise of an 80-scene check. Ids read have been flat at about 0.96 since step 15,000, and longer training doesn't target reading. Twelve screening runs teach more per hour. If longer does help, the final recipe gets it together with the winning parts (phase E), not the current design alone.
- **Raised by:** Benas, who noticed the corner error was still falling at step 30,000.
- **State:** queued (C20).

### D82. Screen ideas short, against a baseline of the same length (26 Nov)
- **Chose:** 8,000-step runs, each one change from `s_base` (also 8,000 steps), with `s_base_seed2` as the noise floor. Scored with `11_evaluate.py --cnn-only` on `dev_clean`, `dev_hard` and `dev_shadow`, and compared by `18_compare.py`: recall ± one standard error, the markers only one run found, and a sign test on those.
- **Over:** comparing short runs with the 30,000-step `v0`, or comparing recall numbers alone.
- **Why:** a short run against a long one measures training length, not the change. Two runs on the same markers mostly find the same ones, so only the markers where they disagree carry information; a paired test on those is far more sensitive than two independent error bars. `11_evaluate.py` now stores a found flag per marker so the pairing is exact.
- **`--cnn-only`:** OpenCV's rows don't change between screening runs, so they're skipped.
- **State:** running.

### D81. An unattended job queue (26 Nov)
- **Chose:** `scripts/17_queue.py`, one command that waits for the current run, then works through a fixed list of jobs.
- **Over:** a batch file of commands, or starting each job by hand.
- **Why:** the PC is the bottleneck (17 training days left) and Benas is often away from it. The queue logs each job, marks it done, skips it if it's done already, resumes interrupted training from `last.pt`, and carries on after a failure, so one crash doesn't waste a night. Git runs with prompts switched off and a time limit, so it can't stall waiting for a password.
- **Check:** the whole queue ran end to end on tiny settings (`--quick`) before it went to the PC.
- **State:** running from 26 Nov 16:36; about 14 hours.

### D80. Network parts as interchangeable settings (26 Nov)
- **Chose:** `--model` settings for the activation (`relu`, `leakyrelu`, `relu6`, `silu`, `hardswish`, `gelu`), the block (`basic`, `repvgg`, `inverted`, `convnext`), attention (`none`, `se`, `coord`) and normalisation (`batch`, `group`); and `--ema` for averaged weights.
- **Over:** editing the code for each variant, or picking the parts from published benchmarks.
- **Why:** parts that win on ImageNet or COCO don't necessarily win on a small, synthetic, black-and-white pattern task, so each is measured here. As settings, every result is tied to an exact, reloadable network. RepVGG is included because it is built for edge devices: trained with branches, deployed as plain 3x3 convs (merge checked: the outputs agree to 2e-7).
- **Expectation, written down first:** fractions of a point each, often within the noise floor. Data and decoding changes have been far larger so far (shadowed markers went from 0.42 to 0.85 read by fixing decoding alone). So the parts come after the data experiments, and each is reported with its speed cost.
- **Not built:** PAN and BiFPN necks, because there is only one output size.
- **Safety:** the default network is unchanged, so existing checkpoints load exactly. A misspelt part name stops the run.

### D79. Run the live demo on the Mac (26 Nov)
- **Chose:** the MacBook Air, with its own camera and the marker on the iPhone screen, or the iPhone through Continuity Camera.
- **Over:** the iPhone as a webcam for the Windows PC, which needs a third-party bridge app (free tiers are limited to 720p or less).
- **Why:** no bridge app, it can be shown in person, and it outlives the PC (sold 22 Dec). The detector already runs on Apple's GPU (`mps`).
- **Cost:** weights copied from the PC; Center Stage must be off so the lens settings stay fixed; Mac frame rates are not reported as speed results.

### D78. Pose from corners and a geometric solver (26 Nov)
- **Chose:** every detector's 4 corners go through the same solver, `cv2.solvePnPGeneric` with IPPE_SQUARE, on synthetic markers rendered through a known camera, so the true pose is exact.
- **Over:** a network head that predicts pose directly (kept as one later experiment).
- **Why:** the geometry is known exactly, so there's nothing to learn. A direct head would only work for the camera it was trained on, and can't reach sub-pixel precision. With a shared solver, pose differences come only from the corners, which keeps the comparison fair.
- **Flip rate:** a flat square seen nearly head-on has two poses that look alike. A pose more than 10° off, while the other solution was within 10°, counts as flipped and is reported separately, so a few flips don't hide inside an average.
- **Evidence:** smoke-run weights on `dev_pose`: median rotation error 0.09° (CNN) against 0.35° (OpenCV); flips 1.2% against 3.2%. OpenCV with the edge polish also gets 0.10° and 1.2%.

### D77. Rebuild the quad from the corner peaks when snapping misses (26 Nov)
- **Chose:** `regroup` in `src/detectors/cnn.py`. If fewer than 4 rough corners found a corner peak to snap to, search the corner peaks at 0.5 to 2 times the rough corner distance from the centre. Then pick the 4 that best form a plausible view of a square: spread round the centre, no gap under 35° or over 145°, convex, centred. The rough quad stays if none fits.
- **Over:** a bigger snap radius (it would start snapping to the wrong corner of the same marker past half a side); or a new head where corners vote for their centre (more work, and needs retraining).
- **Why:** the failure pictures showed the corner heatmap had a peak on every true corner of the wrong-shape markers. Only the long arrows from the centre were off, sometimes by 45°. The information was already there; the decoding wasn't using it.
- **Evidence:** "wrong shape" on `dev_clean` fell from 0.053 to 0.000, and read went from 0.898 to 1.000, with the same network.

### D76. Read markers with an adaptive cut-off (26 Nov)
- **Chose:** `read_cells_adaptive` in `src/decoding/reader.py`. Flatten the marker plus 1 cell of its white margin; mark each pixel white if it's brighter than the average of a 3-cell-wide neighbourhood; a cell is white if most of its middle is.
- **Over:** one cut-off for the whole marker (`decoder.read_cells`, kept unchanged); a 3x3-cell neighbourhood rule; dividing out an estimated light field. All were tried with true corners.
- **Why:** a shadow across a marker makes shaded white cells darker than unshaded black ones' surroundings, so no single cut-off works. A local one does.
- **Evidence:** with true corners on `test_shadow` the old reader read 51% of markers, with 22 wrong ids. The adaptive one read 92%, with 1. On clean sets both read 100%.
- **Tuning:** window 1.5 to 4 cells and offset −2 to +2 were tried on `dev_hard` and `dev_shadow` (not the test sets). The best settings were within one standard error of each other, so the plainest near the top was taken: 3 cells, no offset.
- **Fairness:** the reader can also read OpenCV's squares. Experiment C23 measures that, so the shadow gain is credited to the right part.

### D75. Dissect the detector part by part, starting from its failures (26 Nov)
- **Chose:** phase C becomes "dissect and improve": remove, replace or add one part at a time, ordered by a breakdown of the failures. Network and scene changes are command-line settings, the full setup is saved with every run, and decisions are made on a `dev` set.
- **Over:** trying popular tricks one after another, or editing the code for each variant.
- **Why:** the brief rewards analysis. A breakdown says which part is losing markers, so the effort goes where the loss is. Settings instead of edits mean every result can be traced to an exact setup.
- **First evidence:** on the smoke-run weights the network spots 99.9% of markers. The losses are wrong-shaped quads (45° quads with corners on the side midpoints) and unread markers under shadow (the reader's single cut-off). Both are in decoding, not in the network.
- **Bug found on the way:** checkpoints saved `model_args` as empty. Fixed; old checkpoints still load.

### D74. A shadow test set with shadow kinds the network never trained on (26 Nov)
- **Chose:** `test_shadow` (seed 1004) and two sweeps. Every marker gets a shadow thrown across it: a hard edge, blind slats or leafy blotches, 40–85% darker. Blinds and blotches are kept out of training.
- **Over:** reusing the training shadows, which are soft and rarely cross a marker. In the smoke run's sweep they barely bothered OpenCV (0.99).
- **Why:** a shadow edge across the border is the classic failure of thresholding, so it's a fair place to compare. Testing only on shadows the network trained on would mostly test whether it memorised our generator. Keeping two kinds out turns the set into an "unseen condition" test. A later experiment adds them to training and measures the difference.
- **Why synthetic:** no printer was to hand. It supports the real tests (own photos, Shadow-ArUco) and does not replace them.
- **Evidence it's hard:** a first check on about 200 markers per kind gave OpenCV with the frame rule off 0.52–0.60, and the smoke-run CNN 0.39–0.45, against 1.000 and 0.874 with no shadow.
- **Safety:** existing datasets rebuild byte-for-byte; checked on the first 12 images of each test set.

### D73. Figures are drawn by a script, from stored numbers (26 Nov)
- **Chose:** `scripts/14_make_figures.py` draws every figure in `docs/figures/`. Measurements that are slow to repeat are kept in `docs/figures/data/`.
- **Over:** screenshots, or figures made by hand.
- **Why:** a figure you can't redraw can't be corrected. When the real training run is done, one command replaces the smoke-run figures with the real ones.
- **Colours:** one colour per detector in every figure: blue for OpenCV default, orange for OpenCV with the frame rule off, green for the CNN. The set was checked for colour-blind readers.
