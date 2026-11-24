# Code review: scripts/04_run_baseline.py

_Kept by Ghost. Each time you finish typing changes to this file, a new entry is added at the bottom._

## 2026-11-22 16:03 · Baseline script: OpenCV ArUco on synthetic_v1

_First review · explained by Claude Opus 5.5_

### What this code does
This script runs the OpenCV ArUco detector over every image in `data/synthetic_v1/` and scores it against the ground truth in `labels.json`. It loads the labels, detects markers in each of the 200 images, pairs each image's predictions with its labels, and passes all of those pairs to `evaluate()` once. The output is a single pooled set of numbers: precision, recall, corner errors and the other metrics. This is the baseline that every later change gets compared against.

### How it fits together
It uses three pieces from earlier sessions:
- the dataset produced by `scripts/03_make_dataset.py`, which has a seeded `meta` block and per-image labels
- the `OpenCVDetector` wrapper in `src/detectors/opencv_aruco.py`, which outputs `{"corners", "id", "score"}` dicts
- `evaluate()` from `src/evaluation/metrics.py`

The script itself is only a loop that connects them. That design is deliberate. Because loading and detection live in separate functions, the next steps (recall by size bin, recall by edge distance) can reuse `results` and call `match()` per label without rewriting anything. The line `tp + fn == 1200` is your sanity check that loading covered every label. Your 90% recall guess gets checked against what this prints.

### Walkthrough
**Lines 1-5**
Standard imports. `Path` handles file paths so the `/` operator joins them on both Windows and Linux. `cv2` is only used here to read images. The detector does the actual OpenCV work.

**Lines 7-8**
When you run `py scripts/04_run_baseline.py`, Python puts the *script's own folder* (`scripts/`) at the front of `sys.path`, not the project root. As a result, `import src...` would fail. `Path(__file__).resolve().parents[1]` goes from the file to `scripts/` (`parents[0]`) and then to the project root (`parents[1]`). Inserting that path at position 0 makes `src` importable. This is a common pattern for script folders. The cleaner long-term fix is to make the project an installable package.

**Lines 10-11**
These imports come after the path fix because they depend on it. Moving them to the top would break them. Linters sometimes complain about imports that aren't at the top of the file, and this is the reason for that ordering.

**Line 13**
`DATA_DIR` is a *relative* path, so it resolves against your current working directory, not the script's location. Notice the asymmetry: imports work from any directory thanks to `__file__`, but the data path only works if you run from the project root. That's why the run instructions say "from the project root". If you wanted it robust, you'd build it the same way as line 8: `Path(__file__).resolve().parents[1] / "data" / "synthetic_v1"`.

**Lines 16-19**
These lines load the whole `labels.json` and split it into `meta` and `images`. `meta` holds the seed and generation settings, which is what makes the baseline reproducible and worth printing. `images` is a dict mapping filename to that image's list of label dicts. Returning the two parts separately keeps `main` readable.

**Lines 22-30**
This is the detection loop. Each image is read as grayscale (`IMREAD_GRAYSCALE`), because ArUco detection works on intensity and the PNGs don't need colour. `cv2.imread` returns `None` for a missing or unreadable file instead of raising an error. Without the check on lines 26-28, a typo in a path would show up later as a confusing error deep inside the detector. Raising `FileNotFoundError` with the full path puts the failure where the cause is.

Each iteration appends a `(predictions, labels)` tuple, which is the per-image pairing `evaluate()` expects. Matching has to happen *within* an image: a prediction in image 3 must never be matched to a label in image 7.

**Lines 33-39**
`main` wires everything together. The detector is built with `subpix=True` written out explicitly, because a baseline needs its settings pinned, not left to defaults that might change.

`evaluate(results, level="final")` pools true positives, false positives and false negatives across all images before computing ratios. That gives a single recall over 1200 labels, so it is not an average of 200 per-image recalls. `level="final"` means a match requires overlapping corners *and* the correct id. That matters for your precision prediction: a marker found in the right place but decoded as the wrong id counts as both a false positive and a false negative.

The f-string `{key:>22}` right-aligns metric names in a 22-character column so the values line up.

**Lines 42-43**
`main()` only runs when the file is executed directly, not when it's imported. This lets a later script import `load_dataset` or `run_detector` without triggering a full detection run.

### Check yourself
1. If you `cd scripts` and run `py 04_run_baseline.py`, which part still works and which part breaks, and why?
2. Pooling counts across all images gives a different recall than averaging each image's recall. Which images would pull those two numbers apart, and which number answers "what fraction of markers does OpenCV find"?
3. With no distractor objects in the images, describe exactly what OpenCV would have to output for `evaluate()` to record a false positive at `level="final"`.

---

## 2026-11-22 16:12 · Per-label records with size and edge distance

_Changes (+31 / −4 lines) · explained by Claude Opus 5.5_

### What changed
The script now keeps one record per label: its side length, its distance to the image border, and whether OpenCV found it. `evaluate()` only returns pooled totals, and the next step (recall tables by size and by edge distance) needs to know *which* labels were missed. The visible output is unchanged except for one new line, `per-label check: N found of 1200`, which should repeat the `tp` from the summary.

### Walkthrough of the changes
**Line 6**
NumPy is imported for `edge_distance`, which needs column slicing and a minimum over many values.

**Line 12**
Two more imports come from the metrics module. `match` is the same matching function `evaluate()` uses internally. Calling it directly gives per-label results instead of totals. `side_length` is reused rather than rewritten so the script and the metrics module share one definition of marker size. If you wrote your own and it disagreed slightly, say by averaging sides vs. using the perimeter, the size bins would quietly measure something different from `err_median_norm`.

**Lines 24, 31-32**
`run_detector` now also collects each image's shape and returns `(results, shapes)`. The edge distance needs the image width and height, and taking them from the image you actually loaded is safer than hardcoding the canvas size from `meta`. For a grayscale image, `image.shape` is `(height, width)`, rows first. That order matters on line 44.

The function now returns two values, so every caller has to change too. Line 58 is that update.

**Lines 35-39**
`edge_distance` returns the smallest distance from any of the four corners to any of the four borders. `corners[:, 0]` and `corners[:, 1]` are the x and y columns. The list holds four arrays of four values each: distance to left, top, right and bottom. `np.min` over all 16 values gives the closest approach.

The right and bottom distances use `width - 1 - x`, not `width - x`. Pixel centres sit at integer coordinates, so the last column is at `x = width - 1`. A corner on that last pixel is at distance 0, which is the convention OpenCV's `minDistanceToBorder` check uses. Matching it means the 0–5 px bin lines up with the 3 px threshold we suspect. `float(...)` turns the NumPy scalar into a plain Python float so the records print and serialise cleanly.

From prediction b, black corners always stay on the canvas, so this value should never be negative. If one is, the generator or the labels are wrong.

**Lines 42-52**
`label_records` walks the images again, pairing each `(preds, labels)` with its `(height, width)` via `zip`. It works only because `results` and `shapes` were appended in the same loop, so index k in both lists is the same image.

`match(..., check_id=True)` mirrors `level="final"`. A label counts as found only if a prediction overlaps it *and* has the right id. The first two return values are ignored. The third is the set of label indices that went unmatched, so `i not in missed` is the found flag. Each record is a flat dict per label: a "long" table that you can bin by any column later without rerunning the detector.

**Lines 63-66**
These lines build the records and count the found flags. The comment explains why: `n_found` must equal `tp` from `evaluate()`. If it doesn't, the per-label path and the pooled path disagree about what counts as a match, and any recall-per-bin table built on the records would contradict the headline recall. It's printed rather than asserted, so you have to look. An `assert n_found == summary["tp"]` would make the script refuse to continue on a mismatch, which is worth doing once the bins exist.

### How it fits now
The script still produces the pooled baseline. It also produces `records`, a list of 1200 label dicts with `side`, `edge` and `found`, checked against `tp`. The next steps don't touch detection at all. They group `records` by size bin and by edge bin, and print recall with n per bin. The same records also support the 2D small-and-near-edge table we discussed for separating the two causes.

### Check yourself
1. If line 44 unpacked the shape as `(width, height)` instead, the images are square here so nothing would change. On a non-square image, which labels would get a wrong edge distance, and would they be put in a bin that's too near or too far?
2. Describe a situation where `n_found` could differ from `tp` even though both use `match`, and explain why that would make the bin tables untrustworthy.

---

## 2026-11-22 16:18 · Added recall tables by size and edge distance

_Changes (+17 / −0 lines) · explained by Claude Opus 5.5_

### What changed
The script now prints two stratified recall tables after the per-label check: one binned by marker side length, one by distance to the image border. This is Step 2 of the baseline lesson. One overall recall (96.3%) can't tell you *where* the 44 misses are, and the edge-proximity hypothesis about `minDistanceToBorder` needs per-bin numbers to test. Each bin row shows n, recall, its standard error and the miss count, so a small bin can't pass for a confident result.

### Walkthrough of the changes
**Lines 55-56**
`recall_by_bin` takes the `records` list from the previous entry, a field name (`"side"` or `"edge"`), and a list of bin edges. It works on any numeric column in the records. That's the payoff of the "long" one-dict-per-label layout: binning by a new property is a function call, not a new detection run. The header line says which column the table is about.

**Line 57**
`zip(edges[:-1], edges[1:])` pairs each edge with the next one. `[0, 40, 80, inf]` becomes `(0, 40), (40, 80), (80, inf)`. This is the standard way to turn N edges into N−1 consecutive intervals without index arithmetic.

**Line 58**
`lo <= r[key] < hi` makes the bins **half-open**: the lower edge is included and the upper edge is excluded. A marker measuring exactly 40.0 px goes into 40–80, never into both bins and never into neither. Because the bins tile the number line with no gaps or overlaps, the counts across a table add up to the total, which is the check the tutor asked you to do (n sums to 1200, misses to 44). That holds only for values inside `[edges[0], edges[-1])`. An edge distance below 0 would silently drop out of the edge table. From the earlier entry, negative edge distances shouldn't exist, so a total short of 1200 would point at a generator or label bug.

The list keeps only the `found` booleans. That's all a recall needs.

**Lines 59-62**
An empty bin is printed as `n=   0` and skipped. Without this guard, line 63 would divide by zero. Printing the empty bin instead of hiding it keeps every table the same shape, so you can see the bin exists and holds nothing.

**Lines 63-64**
`sum(found)` works because Python booleans are integers (`True == 1`), so the sum is the count found. The SE is the binomial formula from the lesson, `sqrt(p(1-p)/n)`, computed per bin. As the previous step warned, a bin with zero misses prints `+/- 0.000`. That is the formula breaking down at p = 1, not certainty. Use the rule of three (miss rate up to about 3/n) for those rows.

**Line 65**
The format specs keep the columns aligned. `{lo:>4}` right-aligns the lower edge, `{hi:<4}` left-aligns the upper one so `0-40` and `80-inf` read cleanly, and `{n:4d}` pads the count. `missed` is printed as a raw count next to the ratio. A recall of 0.900 means something very different when it's 1 miss of 10 than when it's 30 of 300.

**Lines 81-83**
These are the two calls with the bins from the lesson. Both tables are **open-ended**. The size bins start at `0` and end at `np.inf` instead of 20 and 200, because jitter moves the corners and the measured side of a marker sampled at 20 px can come out as 19.4 px. The comment records that reason. The edge bins `[0, 5, 10, 20, inf]` put the suspected 3 px `minDistanceToBorder` cutoff inside the first bin, so if that check causes the misses, they should pile up in 0–5. The size bins are 20–40, 40–80 and 80+ in practice, matching the log-spaced sampling. Your corrected estimate was about 360 / 360 / 480, leaning slightly small because of `find_free_spot` resampling.

### How it fits now
The script runs the detector once and prints the pooled baseline. It then builds per-label records, checks them against `tp`, and slices them into two 1D recall tables. Each table is only a marginal view, and from the confounding discussion, the near-edge bin is mostly small markers. The natural next step is a 2D version, recall by edge bin *within* the small-size bin, or rerunning with `minDistanceToBorder = 0` to test the mechanism directly.

### Check yourself
1. If line 58 used `lo <= r[key] <= hi` instead, what would happen to the table totals, and which markers would be affected?
2. Suppose the 0–5 px edge bin shows recall 0.50 with n = 20 while the 0–40 px size bin shows 0.90 with n = 380. What can and can't you conclude about edges from these two tables alone?

---

## 2026-11-22 16:28 · Added edge distance relative to marker size

_Changes (+9 / −4 lines) · explained by Claude Opus 5.5_

### What changed
Each label record now carries a third measurement, `edge_rel`: its border distance divided by its side length. The tables showed recall collapsing within 20 px of the edge with an empty 0–5 px bin, which ruled out the 3 px `minDistanceToBorder` theory. The new hypothesis is that the image frame cuts into the white quiet zone, and that zone scales with the marker. The script now prints a third table, `recall by edge_rel`. The table headers no longer say `(px)`, because one of the three columns has no units.

### Walkthrough of the changes
**Lines 47-48**
`side` and `edge` are now computed into local variables before the dict is built, not inline inside it. `edge_rel` needs both values. Without this, you'd either call `side_length` and `edge_distance` twice or read them back out of the half-built dict. The record's contents are unchanged for `side` and `edge`.

**Lines 52-53**
`edge_rel = edge / side` turns the distance into a **dimensionless ratio**, measured in marker sides instead of pixels.

The comment gives the reasoning behind 0.17. A 4x4 marker with its one-cell black border is 6 cells across, so one cell is `side / 6`, and the white quiet zone around the marker is one cell wide. When `edge / side < 1/6 ≈ 0.167`, the closest corner is nearer the frame than one cell. Some of the white margin the detector needs to separate the marker from its surroundings is then cut off.

Two things this ratio makes visible that pixels hid:
- A 12 px edge distance means "less than one cell" for a 90 px marker but "more than two cells" for a 30 px one. The px table put both in the same 10–20 bin.
- `edge` is the minimum over *corners*. For a rotated marker the corner is the point that sticks out furthest, so this is the right point to test against the frame.

Division by zero isn't a risk, since every label has a positive side length.

**Line 60**
The header loses its hard-coded `(px)`. `recall_by_bin` is generic over any column in the records, and printing `edge_rel (px)` would be wrong. The cost is that the side and edge tables no longer show their unit. If you want both, pass the unit in as an argument instead of baking it into the function.

**Line 71**
The blank line above `def main()` had stray spaces on it. It's now truly empty. This changes nothing at runtime, but trailing whitespace shows up as noise in diffs and gets flagged by linters (W293).

**Line 88**
The new call uses edges `[0, 0.17, 0.33, 0.5, inf]`, which correspond to 1, 2 and 3 cells. The first bin is the "quiet zone is clipped" region, and the others are increasingly safe. These are the same half-open bins as before, so n should again add up to 1200 and misses to 44.

The `{lo:>4}` format still fits, since `0.17` is exactly 4 characters. Using 0.17 instead of exactly 1/6 shifts the boundary by about 0.003. Only markers with `edge_rel` between 0.1667 and 0.17 get counted as clipped when they technically aren't, which is negligible for a hypothesis test.

### How it fits now
The script runs detection once. It then reports the pooled baseline and three marginal recall tables from the same per-label records: by size, by pixel edge distance, and by edge distance in marker units. The new table is a direct test of the quiet-zone hypothesis. If the cliff sits at 0.17, the cause scales with the marker. If recall still sags in the 0.17–0.33 bin or the drop is gradual, the cause works in pixels (for example, the adaptive-threshold windows). That would point the next step at OpenCV's per-stage behaviour instead of geometry.

### Check yourself
1. A marker with side 100 px sits 14 px from the edge, and another with side 25 px sits 9 px from the edge. Which px bin and which `edge_rel` bin does each land in? What does that tell you about why the two tables can disagree?
2. Suppose the `edge_rel` table showed the 0–0.17 and 0.17–0.33 bins both around 70%, with 99% above 0.33. Which explanation does that weaken, and what kind of mechanism would you look for instead?

---

## 2026-11-22 16:37 · Padded images to separate edge from tilt

_Changes (+15 / −4 lines) · explained by Claude Opus 5.5_

### What changed
Before detection, the detector now sees each image surrounded by a 100 px grey border. The detected corners are then shifted back into the original coordinates. The `edge_rel` table showed every miss sitting within half a side of the frame, but that could mean either "the frame breaks detection" or "near-edge markers are the most tilted ones". Padding moves every marker away from the frame without changing a single marker pixel, so it separates those two causes. The edge bins still describe each marker's position in the *original* image, so the three tables stay directly comparable to the pad-0 run.

### Walkthrough of the changes
**Line 15**
`PAD` is a module-level switch for the experiment. Setting it to `0` reproduces the baseline exactly. That matters because you want both rows of the results table to come from the same script, differing in one constant.

**Lines 24-31**
`detect_padded` wraps the detector call. It is the only place in the script that knows padding exists.

- **Line 26:** `cv2.copyMakeBorder` returns a new, larger array with `pad` pixels added on all four sides. `BORDER_CONSTANT` with `value=128` fills them with flat grey. The comment states the design requirement: the fill must match the canvas. If the generator's background were, say, 120, the pad would create a visible step edge all around the original image. That step would be a new feature the detector reacts to, and you'd be changing two things at once. The value 128 assumes the canvas is exactly 128. That's worth confirming against the generator.
- **Line 27:** the detector runs on the padded image. From its point of view, every marker is now at least 100 px further from the frame.
- **Lines 28-30:** this is a **coordinate transform back into label space**. A pixel at `(x, y)` in the original is at `(x + pad, y + pad)` in the padded image, so subtracting `pad` undoes it. `marker["corners"]` is a NumPy array, so `- pad` broadcasts the scalar over both columns of all four corners. The line also assigns a *new* array rather than modifying in place, which is safe even if the detector reused buffers. If this line were missing, every prediction would sit 100 px off, `match` would reject them all, and recall would be 0. That's why the tutor listed "recall near 0" as the first thing to check.

With `pad=0`, `copyMakeBorder` returns an unchanged copy and the subtraction is a no-op. The baseline path costs one extra image copy and is otherwise identical.

**Line 34**
`run_detector` gets `pad=0` as a default. Any other caller that doesn't care about padding keeps the old behaviour without changing its call.

**Line 41**
The only change inside the loop is that detection goes through `detect_padded`. Line 42, unchanged, still appends `image.shape` of the **unpadded** image. This is deliberate. `label_records` computes `edge` and `edge_rel` from these shapes, so a marker that was in the 0.17–0.33 bin at pad 0 is in the same bin at pad 100. That makes the two runs a paired comparison, with the same markers in the same bins and only the detector's view changed.

**Lines 85-86**
The header now prints `pad`, so two pasted outputs can't be confused. `PAD` is passed through to `run_detector`.

One caveat on "only the distance to the frame changes". Some OpenCV ArUco parameters are relative to image size. `minMarkerPerimeterRate` and `maxMarkerPerimeterRate` are fractions of the larger image dimension. Padding by 100 px on each side raises that dimension by 200 px, so the minimum accepted perimeter rises a little. For 20+ px markers (perimeter of at least 80 px) this shouldn't bite. Still, it's why the tutor asked you to confirm the 0.5+ bin stays at 1.000: a drop there would point at this side effect, not at the edge.

### How it fits now
The script is now a small controlled experiment. A single constant decides whether the detector sees markers in their original framing or with the frame pushed away. Everything downstream (matching, records, the three tables) is measured identically in both cases. Running it at `PAD = 0` and `PAD = 100` gives the two rows of the results table. If the near-edge bins rise to about 100%, the frame is the cause. If they stay at 44% / 77%, tilt is the cause, and the next step is a recall table binned by perspective distortion.

### Check yourself
1. Suppose line 42 appended `padded.shape` instead of `image.shape` (if it were available there). How would the `edge` and `edge_rel` tables change, and why would that make the pad-100 run useless as a comparison?
2. Suppose the padded run shows the 0.17–0.33 bin rising to about 90%, but not to 100%. What does that say about edge versus tilt, and what would you bin by next?

---

## 2026-11-22 16:44 · Scored the candidate stage with rejected quads

_Changes (+10 / −7 lines) · explained by Claude Opus 5.5_

### What changed
The padding run showed that the image frame, not tilt, causes the 44 misses. The open question is which stage of OpenCV's pipeline drops them. The script now goes back to `PAD = 0` and asks the detector to also return the quads it found but couldn't decode. It then scores at `level="candidate"`, where ids are ignored. Recall now means "did OpenCV find a square here at all", and the three tables show that per bin. If the near-edge bins come back at about 100%, decoding is the failing stage. If they stay at 44% / 77%, the markers never became candidates.

### Walkthrough of the changes
**Line 15**
`PAD` goes back to `0`. You're diagnosing the unpadded failure, so the detector has to see the original framing. With padding on, there would be nothing left to diagnose.

**Lines 16-17**
`KEEP_REJECTED` is the experiment switch, and `LEVEL` is **derived** from it instead of set separately. That ties two settings that only make sense together:
- Scoring `"candidate"` without the rejected quads would only count successful decodes with their ids ignored. That's almost the same as `"final"`, so it couldn't separate the stages.
- Keeping rejected quads but scoring `"final"` would throw them all away again, because their `id = -1` never matches a label.

Deriving one from the other means you can't run a half-configured experiment by flipping only one constant. This is the same idea as `PAD`: one constant per experiment, so every row of the results table comes from the same script.

**Line 55, line 58**
`label_records` used to hard-code `check_id=True`. Now the caller passes it in. This matters for the `per-label check` on line 97, which exists to confirm that the per-label `found` flags add up to `tp` from `evaluate`. Both are built on `match`. If `evaluate` matched without ids (candidate level) while `label_records` still demanded ids, every rejected quad would count as a hit in `tp` but as a miss in the records. The check would then fail, and the bins would describe a different metric from the headline number. With a shared `check_id`, both use the same matching rule.

**Line 87**
The header now also prints `level`. Pasted outputs from final and candidate runs look identical apart from the numbers, so this label stops them being confused, just as `pad` did last time.

**Line 88**
The detector is built in its own statement with `keep_rejected=KEEP_REJECTED`. Inside the wrapper, rejected quads come back with `id = -1` and `score = 0.0`. Since `match` is greedy and processes the highest score first, real detections always claim their label before any rejected quad. A rejected quad can only take a label that nothing else matched. So candidate recall is "final hits plus near-edge quads that were found but unreadable", and nothing gets double-counted.

**Line 90**
`evaluate` now uses `LEVEL`. At candidate level, expect a large `fp`. The rejected list holds every convex 4-sided blob that failed decoding, and most of those aren't markers. Precision means nothing here.

**Line 94**
`check_id=LEVEL == "final"` passes a boolean. `==` is evaluated first, and its result becomes the keyword value. This gives ids checked at final level and ignored at candidate level, in line with `evaluate`.

One weakness to keep in mind: `match` gates only on centre distance. A junk quad whose centre happens to sit near an unfound marker would count as a hit. That's why `err_p95_px` is the guard on this run. If the recovered matches are real marker outlines, p95 stays near 0.64 px. If it jumps to several px, some "candidates" are junk and the candidate recall is inflated.

### How it fits now
The script runs one of three experiments, set by two constants: the baseline (`PAD=0`, final), the frame test (`PAD=100`), and now the stage test (`KEEP_REJECTED=True`). Matching, records, the tally check and the three tables are measured the same way in each. The result splits the search in two. Candidate recall near 100% points at the bit-reading step, which is where the next step would look. Candidate recall near 96% points at thresholding and contour filtering near the frame.

### Check yourself
1. Suppose the rejected quads came back with `score = 1.0` instead of `0.0`. Which labels could end up matched differently, and how could that distort `err_p95_px` even if candidate recall stayed the same?
2. Suppose candidate recall in the 0.17–0.33 bin comes back at 100% but `err_p95_px` rises to 4 px. Can you conclude that decoding is the failing stage? What would you inspect before believing it?

---

## 2026-11-22 17:13 · Saved enlarged crops of every final-level miss

_Changes (+43 / −0 lines) · explained by Claude Opus 5.5_

### What changed
The tables showed *where* the 44 misses are: near the frame, and split roughly half and half between the candidate stage and the decode stage. They can't show *why*. You wanted to close this stage properly before the break, and the next step there is to look at the failures directly. The script now writes one PNG per final-level miss to `outputs/misses/`. Each crop is enlarged and shows the true quad in green, rejected candidates in red, accepted detections in yellow, and everything outside the image in dark blue. The printed numbers are unchanged. The script just leaves a folder of evidence behind.

### Walkthrough of the changes
**Line 15**
`MISS_DIR` sits next to the other module-level settings. `outputs/` is already git-ignored, so the crops never end up in a commit.

**Lines 86-88**
`to_crop` maps points from **image coordinates** to **crop pixel coordinates** in three steps:
1. Subtract `origin`, the crop's top-left corner in image coordinates, so that point is now (0, 0).
2. Add 0.5.
3. Multiply by `scale`.

The 0.5 comes from the pixel-centre convention, which `edge_distance` also uses through its `width - 1 - x`. In that convention, integer coordinate `i` is the *centre* of pixel `i`. After a nearest-neighbour upscale by `s`, pixel `i` becomes the block `[i·s, (i+1)·s)`, and that block's centre is at `(i + 0.5)·s`, not `i·s`. Without the 0.5, every outline would be drawn `s/2` crop pixels up and left. For a 20 px marker at `scale = 12` that's 6 screen pixels, enough to look like a detector error that isn't there. `np.round(...).astype(np.int32)` is needed because `cv2.polylines` only accepts integer point arrays of type int32.

**Lines 91-95**
`draw_miss` sizes everything from the marker's own side length:
- **`margin = int(side)`**: one side of context in every direction. Every miss has `edge_rel < 0.5`, so the frame is always within half a side of the marker. A one-side margin guarantees the frame is in the crop. A fixed pixel margin would be too much for 20 px markers and too little for 200 px ones.
- **`scale = max(1, int(240 // side))`**: the marker ends up about 240 px on screen whatever its true size. The whole crop is about three sides wide, so roughly 720 px. `max(1, …)` stops markers larger than 240 px from giving a scale of 0.

**Lines 97-98**
The colour image is padded by `margin` with BGR `(90, 0, 0)`, which is dark blue. This border is completely separate from `detect_padded`'s grey padding. That one is part of the experiment and has to be invisible to the detector, so it matches the canvas. This one is a drawing aid and has to stand out, so it's a colour that can't occur in a greyscale image. The padding also means the slice on the next lines can never run off the array, even for a marker touching the frame.

**Lines 99-102**
This is the one place where the coordinate bookkeeping needs care, because three coordinate systems are involved: image, padded `vis`, and crop.
- Image pixel `x` sits at `x + margin` in `vis`.
- You want image coordinates from `min - margin` to `max + margin`. In `vis` coordinates that's `min` to `max + 2·margin`. That's why line 99 has no margin term and line 100 has `+ 2 * margin`.
- `floor`/`ceil` round outward, so the slice never clips a fractional corner.
- `INTER_NEAREST` turns each pixel into a sharp block. Bilinear upscaling would smear exactly the black-to-white-to-frame transitions you're trying to inspect.
- Line 102 converts the slice's top-left from `vis` back to image coordinates (`x0 - margin`). That's the `origin` that `to_crop` subtracts. Predictions and labels are both in unpadded image coordinates, thanks to line 33, so one `origin` works for both.

**Lines 103-107**
Every prediction in the image is drawn. `id == -1` is how the wrapper marks rejected quads, which picks red versus yellow. Quads outside the crop are clipped by `polylines`, which costs nothing. The label is drawn **last**, so green sits on top wherever a red quad overlaps it. That overlap is exactly the comparison you're asked to judge. Thickness 1 keeps the lines from covering the pixels underneath.

**Lines 110-122**
`save_miss_crops` repeats the matching with **`check_id=True` hard-coded**. That's deliberate, and it's different from `label_records`.
- The rejected quads have `id = -1`, so they can never satisfy an id check. `missed` is therefore the 44 *final-level* misses even when the run scores at candidate level.
- The red quads on top then show which stage each miss died in: a red quad means decoding failed, and no red quad means it never became a candidate.
- If this followed `LEVEL`, you'd only get the 23 never-candidate crops and lose the decode failures entirely.

A few other details:
- `zip(labels_by_image, results)` iterates the dict's keys alongside the results list. It relies on `run_detector` having filled `results` in the same dict order, which Python guarantees for insertion order.
- The image is re-read unpadded. There's no `None` check because `run_detector` already confirmed each file exists.
- The filename packs in id, `edge` and `side`, so you can tell what a crop is before you open it. Note that it **starts with the image name**, so sorting by name groups crops by image, not by edge. To scan the misses in order of edge distance, put `edge` first and zero-pad it (`edge{edge:03.0f}`). Otherwise "edge9" sorts after "edge10".
- `name[:-4]` assumes a three-letter extension. `Path(name).stem` would be the robust version.
- `mkdir(exist_ok=True)` doesn't clear the folder, so crops from an earlier run with different settings stay mixed in. That's why the tutor said to delete the folder before rerunning.

**Lines 144-145**
The crops are written after all the tables, so a crash in drawing can't hide the numbers.

### How it fits now
The script measures (summary, tally check, three tables) and then shows (one crop per final miss), all from the same `results`. A crop always reflects exactly the configuration in the header line. With `KEEP_REJECTED = True`, the folder sorts itself into two visual groups that match the two stages. What you describe in those crops picks the targeted experiment for step 3, for example a misfit rough quad on the frame side versus a quiet zone cut off by the frame.

### Check yourself
1. Suppose you run with `KEEP_REJECTED = False`. How

---

## 2026-11-22 17:32 · Switched the script back to the frozen baseline

_Changes (+1 / −1 lines) · explained by Claude Opus 5.5_

### What changed
`KEEP_REJECTED` is back to `False`, so running the script with no edits now produces the frozen baseline row: final level, recall 0.963, `tp: 1156`, `fn: 44`. You asked whether all this diagnosis was quietly turning into improving the baseline. The answer was to separate *measure* from *diagnose*, and a script called `run_baseline` should default to *measure*. The pad sweep that was proposed got dropped before you typed it, so this one word is the only change. The crops in `outputs/misses/` are rewritten without red outlines.

### Walkthrough of the changes
**Line 17**
This is the only edited line. Because `LEVEL` is derived from it on line 18 (see the stage-test entry), flipping this one flag switches the whole run back into a consistent final-level configuration:
- **Line 18:** `LEVEL` becomes `"final"`, and the header on line 127 prints `level: final`. That header is how you tell a baseline paste apart from a diagnostic one.
- **Line 128:** the detector no longer returns rejected quads, so `results` contains only decoded markers. That's why `fp` drops back from 1020 and precision returns to 1.000. At candidate level, the junk quads were the false positives.
- **Line 130:** `evaluate` matches with ids again. Only correctly decoded markers count as `tp`.
- **Line 134:** `check_id` is `True`, so the per-label tally still has to agree with `tp`. You should see `per-label check: 1156 found of 1200`.

The crop folder is a nice illustration of why `save_miss_crops` hard-codes `check_id=True` (lines 110-122). At final level, the set of missed labels is the same 44 it already was, so the same 44 filenames get written again and overwrite the old ones. No stale files are left over, even though `mkdir(exist_ok=True)` doesn't clear the folder. Only the red overlays disappear, because there are no `id == -1` predictions left to draw on line 104.

The diagnosis switches are still there on purpose. `PAD` and `KEEP_REJECTED` stay as one-constant experiments. Their default values now describe the baseline, and any other value is an explicit, labelled deviation from it.

### How it fits now
The file has the shape of a finished baseline script. With default settings it measures the frozen row. It also explains that row with the side, edge and edge_rel tables and the 44 miss crops. Two constants reproduce the frame and stage experiments if you ever need them. Next session's `synthetic_v2` only needs a different `DATA_DIR`. The same script can then measure OpenCV on the new data and give a reference to compare your own detector against.

### Check yourself
1. With `KEEP_REJECTED = False`, would the `recall by edge_rel` table differ from the candidate run only in the near-edge bins, or could the 0.5-inf bin change too? Explain using what the stage test found.
2. Suppose you'd left `KEEP_REJECTED = True` and reported "recall 0.981" as the baseline. Why would that be an unfair number to compare a future detector against, and which line of the printed output would have warned you?

---

## 2026-11-24 13:24 · Script now takes the dataset folder as an argument

_Changes (+3 / −2 lines) · explained by Claude Opus 5.5_

### What changed
`DATA_DIR` used to be hard-coded to `synthetic_v1`. Now it comes from the command line, so the same script can measure OpenCV on `synthetic_v2` without any edits. Running it with no argument still gives v1, so the frozen 0.963 row from the previous entry still reproduces exactly as before. Miss crops now go into a subfolder named after the dataset, so v1 and v2 failures never end up in the same folder.

### Walkthrough of the changes
**Line 14**
The comment records *why* the default is v1. A later reader might "tidy up" the default to the newest dataset, and that would quietly change what a bare `python3 scripts/04_run_baseline.py` means. The baseline row is defined by the no-argument run, so that run has to stay fixed.

**Line 15**
`sys.argv` is the list of command-line words. `sys.argv[0]` is the script path and `sys.argv[1]` is the first word after it. The `len(sys.argv) > 1` guard is needed because indexing `[1]` on a one-element list raises `IndexError`.

The `A if cond else B` form is Python's **conditional expression**. It keeps the "argument or default" choice on one line, next to the other settings.

There's no check that the path exists. A typo fails on line 23 with a `FileNotFoundError` naming `labels.json`, which is loud enough.

If tab completion adds a trailing slash (`data/synthetic_v2/`), that's harmless. `Path` drops it, so `.name` is still `synthetic_v2`.

**Line 16**
`DATA_DIR.name` is the last path component, so crops go to `outputs/misses/synthetic_v1` or `outputs/misses/synthetic_v2`.

This fixes a problem the crops entry pointed out: `mkdir(exist_ok=True)` never clears the folder. With a shared folder, a v2 run would leave v2 crops mixed in with v1's 44. The filenames (`img_..._id.._edge.._side..`) don't say which dataset a crop came from, and both datasets use the same image names. A per-dataset folder makes the location carry that information.

The nested path also relies on `parents=True` in `mkdir` on line 112. That flag creates `outputs/misses/` too if it doesn't exist yet.

One leftover: the v1 crops from earlier runs are still loose in `outputs/misses/`. A no-argument run now writes to `outputs/misses/synthetic_v1/` and won't touch them. Delete the loose ones so there's only one copy of the truth.

**Line numbers below shifted by one**
The two-line edit added a line, so everything after line 15 moved down by one compared with earlier entries. For example, `KEEP_REJECTED` is now line 18 and the header print is line 128. Nothing else changed.

### How it fits now
The script is now a reusable measurement tool. The dataset is a run-time input, and the method (`PAD`, `KEEP_REJECTED`) stays as in-file constants with baseline defaults. The header on line 128 prints `meta`, and v2's `meta` includes `canvas` and `size_split`. A pasted v2 output therefore identifies itself, which is what lets v1 and v2 rows sit side by side in the results table without being confused. The next step is the v2 run itself, to check the predictions: overall recall rises, while the near-edge `edge_rel` bins keep similar recall but get a much smaller `n`.

### Check yourself
1. You run the script once with no argument and once with `data/synthetic_v1` explicitly. Should the printed numbers and the crop folder be identical? What would it mean if they weren't?
2. Suppose `MISS_DIR` had stayed `outputs/misses` and you ran v1 and then v2. How many files would the folder hold afterwards? Why couldn't you reliably sort them back into v1 and v2 from their filenames?
