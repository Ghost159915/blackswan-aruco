# Problem review: what went wrong, how it was fixed, and what to do instead

Written 26 Nov 2026 from the code, the lesson notes, the session notes and the git history.
Every number in this page was re-measured on a clean copy of the project (numpy 2.5.5, opencv-python 5.1.0.95). The frozen baseline reproduced exactly: recall 0.9633 on `synthetic_v1`, 0.9892 on `synthetic_v2`.

## 1. The aim, in one paragraph

Blackswan asked for a deep-learning detector for ArUco 4x4_50 markers, compared against OpenCV, with a method and analysis they can trust. It should be plausible at about 20 FPS on a Jetson Orin Nano. Reading the id and sub-pixel corners are optional. So far the project has built everything *around* the network: exact labels, a scorer with tests, two synthetic datasets, a frozen OpenCV baseline, and a reader that turns 4 corners into an id. The network itself did not exist yet.

## 2. Summary

| # | Problem | Your fix | Verdict | Better fix | State now |
|---|---|---|---|---|---|
| 1 | OpenCV misses markers near the image frame | Padding experiment, left as "mechanism unknown" | Right observation, wrong rule-out | Mechanism found: a frame rule applied to the wrong square. Report two OpenCV rows | **Closed** |
| 2 | "23 never became candidates, 21 failed decoding" | Kept as a lead | The split is not real | Stricter match rule at candidate level | **Closed** |
| 3 | OpenCV corners sit 0.2 px inside the labels | Blamed on the bilinear warp (unproven) | Wrong cause, right conclusion | It is OpenCV's own bias. Labels are fine | **Closed** |
| 4 | v1 has too many small markers | Keep size on collision, bigger canvas (v2) | Correct | Stratified sizes | Fixed in v2 |
| 5 | v2 has 26% small markers, theory says 30% | Left open | No bug | It is seed 0 plus a small jitter effect | **Closed** |
| 6 | Corner jitter stands in for perspective | Accepted as "cheap stand-in" | Fine for a baseline, weak for training | Real 3D poses | Fixed in new generator |
| 7 | Pasting markers leaves a dark rim | Not noticed | Hidden on grey, harmful on photos | Correct alpha blend | Fixed in new generator |
| 8 | The reader accepts about 5% of random patterns | Noted | True | Also check the black border ring | Fixed in new detector |
| 9 | Network corners must be good to 0.5 px on small markers | "We'll likely need a corner-polishing step" | Right, and OpenCV's own polish is not enough | Fit a line to each side of the border | **New**, in the detector |
| 10 | Clean grey images only | Planned for later | Biggest remaining gap | Backgrounds, lighting, blur, noise, occlusion | Fixed in new generator |
| 11 | Housekeeping | | | See section 13 | Open, small |

The first three are the ones that change what you can write in the report.

## 3. Problem 1: why the image frame breaks OpenCV

**What you saw.** On `synthetic_v1` OpenCV missed 44 of 1200 markers. All 44 had their nearest corner less than half a side from the frame. Padding the image by 100 px brought all 44 back.

**What you concluded.** The frame is the cause, the mechanism is unknown. You ruled out `minDistanceToBorder` because no marker corner came within 5 px of the frame.

**Where the reasoning slipped.** The rule-out assumed that `minDistanceToBorder` is tested on the marker's own corners. In the OpenCV you have installed, it is not. This was the right suspect, cleared on a wrong assumption.

**The mechanism.** It takes three steps.

1. *OpenCV finds several squares for every marker, not one.* Thresholding makes the black border one square. The white quiet zone on a darker background makes a second, bigger square (1.33x the marker). The threshold also marks a ring of background around the quiet zone as dark, and the outside of that ring is a third square. In the 44 misses the square that triggered the rule measured 1.33x to 1.67x the marker, which fits these two.
2. *It puts squares that lie on top of each other into one group.* It then tries the biggest square first and falls back to the smaller ones if that one can't be read. This normally works, which is why markers away from the frame are always found.
3. *The frame rule is applied to the biggest square of the group, and it throws away the whole group.* If the outer square comes within 3 px of the frame, the real marker inside it is dropped without ever being read.

![One missed marker and the squares OpenCV finds around it](figures/fig_frame_rule.png)

*Figure 1. One of the 44 misses (`00154.png`, side 19 px, 8 px from the bottom of the image). The marker's own square (green) is found. So is a larger one around it (blue). The larger one enters the 3 px band at the frame, and the whole group is dropped.*

**Why the effect grows with marker size.** Call the marker's side $s$ and the gap from its nearest corner to the frame $d$. The outer square is the marker blown up by a factor $r$ about its centre: $r = 8/6 \approx 1.33$ for the quiet zone outline, and up to 1.67 for the ring. A corner that lies a distance $e$ from the centre, measured towards the frame, moves out by $(r-1)\,e$. The rule fires when what is left of the gap is under 3 px:

$$d - (r-1)\,e < 3\ \text{px}$$

For a marker square to the frame $e = s/2$. Turned 45° it is $e = s/\sqrt{2}$. Dividing by $s$:

$$\frac{d}{s} < (r-1)\frac{e}{s} + \frac{3}{s}, \qquad (r-1)\frac{e}{s} \in [0.17,\ 0.47]$$

So markers are at risk when the gap is under roughly 0.17 to 0.47 sides, plus a little for small markers. That is what was measured: every miss has $d/s < 0.5$, none above, and the relative gap sorts the misses better than the gap in pixels.

**Evidence.** Each line is one experiment in `scripts/07_frame_effect.py`.

![Evidence for the frame rule](figures/fig_frame_evidence.png)

*Figure 2. Misses on v1 against the rule's setting, against padding, and against the OpenCV version.*

| Experiment | Result |
|---|---|
| `minDistanceToBorder` 3 → 0, nothing else changed | 44 misses → **0**, still 0 false positives, corner error unchanged (0.25 px) |
| `minDistanceToBorder` 1 / 10 | 21 / 111 misses. The miss count follows the rule |
| Pad by 2 / 4 / 8 / 12 px (edge pixels repeated) | 24 / 14 / 2 / **0** misses. 12 px fits the reach of the largest threshold window (11 px) |
| Rebuild OpenCV's grouping in Python, predict each of the 1200 markers | Predicts **44 of 44 misses and 1156 of 1156 hits**. No exceptions |
| Same data on older OpenCV | 4.10 and 4.11: **0 misses**. 4.12, 4.13, 4.14, 5.0, 5.1: 44 misses |
| Source code | In 4.11 the check sits in `_findMarkerContours`, once per square. From 4.12 it sits in `filterTooCloseCandidates`, on the group's biggest square |
| `synthetic_v2` | 13 misses → 1 with the rule off |

**Why the padding experiment could not find this.** Padding changed the distance to the frame and the image size together, and both are consistent with many causes. Changing one OpenCV setting changes exactly one thing. When a suspect is a parameter, change the parameter. That is a cheaper and sharper experiment than changing the image.

**Why theory and measurement seemed to disagree.** Your note predicted that padding changes nothing, because thresholding repeats the edge pixels. That prediction was correct for thresholding: the thresholded images are identical. The difference comes two steps later, in grouping. The puzzle was a sign that the list of steps was incomplete, and it was (the lesson note describes the 4.7 pipeline).

**The one remaining miss.** With the rule off, OpenCV still misses 1 marker in v2 (`00187.png`, side 20 px, turned 45°). Its black border never forms a clean square at that size. This is a real small-marker limit and has nothing to do with the frame.

**Is it only a synthetic artefact?** Partly. The outer squares need a clear white quiet zone on a darker, fairly even background. A marker printed on white paper lying on a desk gives exactly that. On a busy background the ring is ragged and may not form a square, so the effect should be weaker. This needs measuring on the new test sets, which have busy backgrounds.

**Conclusion and what to do.**

- Write in the report: "From OpenCV 4.12 on, the default detector drops a marker when a larger square around it (the quiet zone outline) comes within `minDistanceToBorder` = 3 px of the frame. Setting it to 0 recovers every such marker on our data, with no false positives."
- Keep the frozen baseline row as it is. Add a second row, **OpenCV with the frame rule off**. This is not tuning on the test set: it is one change with a known cause, reported next to the default.
- **Stop planning the frame as the place where the CNN wins.** A one-line setting gives OpenCV 0.999 recall there. The honest comparison is against the fixed OpenCV. The CNN has to earn its place on blur, noise, poor light and partly covered markers, where a detector that needs one closed outline is fragile by design.
- The brief says "detection algorithms" in the plural. You now have a good reason for several rows: default, frame rule off, AprilTag-style refinement, ArUco3.

## 4. Problem 2: the candidate / decoding split was not real

**What you saw.** Scoring OpenCV's rejected squares at candidate level gave recall 0.981. You read that as 23 markers that never became candidates and 21 that became candidates but failed decoding. A later note added: "our reader decodes those 21, so OpenCV's corners are the likely cause".

**What is true.** All 44 were dropped before decoding, by the rule in section 3. OpenCV never tried to read any of them.

**Evidence.** For the 21 "candidates", the matched square is 0.15 to 0.46 times the size of the marker, with a corner error of 0.50 to 0.70 sides. These are white cells inside the bit pattern. They sit near the marker's centre, so the loose match rule accepts them. The rule only asks for

$$\lVert \bar{\mathbf{p}} - \bar{\mathbf{g}} \rVert < 0.5\,s$$

where $\bar{\mathbf{p}}$ and $\bar{\mathbf{g}}$ are the centres of the prediction and the label. Any small quad inside the marker passes.

**Why the check did not catch it.** The sanity check was "p95 corner error only rose from 0.64 to 0.67 px". 21 bad matches out of 1177 is 1.8%, which is below the 95th percentile. A percentile can't see a problem smaller than its tail.

**Better fix.** At candidate level, a match must also be about the right shape: corner error $e < 0.15\,s$. A sloppy but correct quad is a few percent off. The quiet zone outline is $\sqrt{2}/6 = 24\%$ off and an inner cell is 50% or more, so 15% separates them. `src/evaluation/report.py` reports this as **strict recall** next to the loose one. Your `metrics.py` is unchanged. This matters more for the CNN than for OpenCV, because a network can put a sloppy quad on every marker and score full loose recall.

## 5. Problem 3: OpenCV's corners sit about 0.2 px inside the labels

**Your hypothesis.** Bilinear warping rounds the corners, which pulls sub-pixel refinement inwards.

**Test.** Render the same markers two ways: your bilinear warp, and an 8x oversampled render averaged down, where every pixel holds its true area coverage. Then run OpenCV on both.

| Render | Refinement | Inward shift per edge (side 24 / 48 / 96 / 180 px) |
|---|---|---|
| bilinear (yours) | SUBPIX | 0.19 / 0.11 / 0.08 / 0.08 px |
| area-exact | SUBPIX | 0.19 / 0.13 / 0.09 / 0.09 px |
| bilinear (yours) | none | 0.41 / 0.37 / 0.37 / 0.35 px |
| area-exact | none | 0.42 / 0.39 / 0.37 / 0.36 px |

![Inward bias for two ways of rendering](figures/fig_bias.png)

*Figure 3. The same numbers as bars. If the warp caused the bias, the orange bars would be near zero.*

**Result.** The shift is the same for both renders. The warp is not the cause.

**Explanation.** OpenCV traces the outline through the centres of the outermost *black* pixels, which lie about half a pixel inside the true edge. Sub-pixel refinement recovers most of that, not all.

**Conclusion.** Your labels are right and your rule stands: score against the labels, never against OpenCV. Two things follow for the CNN. First, a network trained on these labels should have no such bias, so the perimeter ratio is a fair metric to report for both. Second, OpenCV's median error on 24 px markers is about 0.45 px, close to the 0.5 px where your noise test says reading starts to fail. Small markers are tight for OpenCV too.

## 6. Problem 4: too many small markers in v1

**Your fix.** Keep the size on a collision, place the largest first, and move to a 1920x1080 canvas. You showed that only the canvas removed the cause, because two 200 px markers can never fit on 640x480.

**Verdict.** Correct, and well argued. Keeping v1 frozen was also right.

**Better fix for new data.** Random sizes give random bin counts. Decide the count per bin first and sample inside each bin (stratified sampling). Then each bin has the error bar you planned for. The new test set `test_edge` uses the same idea for distance to the frame: every marker is pushed against the frame, so each fine `edge_rel` bin holds about 300 markers, where v2 had 12.

## 7. Problem 5: 26% small markers in v2 where theory says 30%

**Status in your notes.** Unexplained, "could be noise plus measuring the side from jittered corners".

**Test.** Replay the v2 generator for six seeds and record the size that was drawn next to the size that was measured.

| Seed | Drawn < 40 px | Measured < 40 px |
|---|---|---|
| 0 (v2) | 26.8% | 26.3% |
| 1 | 31.4% | 31.2% |
| 2 | 33.1% | 32.8% |
| 3 | 30.5% | 30.3% |
| 4 | 29.2% | 28.7% |
| 5 | 32.4% | 31.9% |

![Share of small markers per seed](figures/fig_size_split.png)

*Figure 4. Drawn and measured share of markers under 40 px, per seed.*

**Result.** Seed 0 simply drew few small markers. With $p = 0.301$ and $n = 1200$ the standard error is

$$SE = \sqrt{\frac{0.301 \times 0.699}{1200}} = 1.3\%$$

so 26.8% is $(30.1 - 26.8) / 1.3 \approx 2.5$ standard errors low. Unusual, not suspicious, and the other five seeds straddle 30.1%. Jitter makes the measured side 0.7% longer on average, which moves another 0.5 points out of the bin.

**Conclusion.** No bug. Both your guesses were right, and the first one carries almost all of it. Your sampler check used a different order of random draws, so it could not show this. Record the split, as you already do.

## 8. Problem 6: corner jitter is not perspective

**Your choice.** Move each corner by up to 15% of the side.

**Why it is weak for training.** Every convex quad is a possible view of a square, as you noted. The *mix* of quads is what is off. A marker tilted by an angle $\theta$ away from the camera is squeezed to $\cos\theta$ of its width, so at 60° it is half as wide as it is tall. Jitter never produces that.

![Jitter against real poses](figures/fig_poses.png)

*Figure 5. 60 outlines from each method, spun upright and overlaid. Jitter makes every marker a little crooked (shortest side 0.77 of the longest in the middle case) and never squeezes one below 0.64. Real poses are mostly mild (0.86) with a tail of strongly squeezed markers, down to 0.39.*

So jitter gets it wrong in both directions: too crooked on the typical marker, and never steep.

**Better fix.** `pose_corners` in `src/data/scene.py` turns a square in 3D (tilt up to 65°, any spin), views it through a pinhole camera at a random distance, and scales it to the wanted size. The tilt angle is saved with each label, so recall can be reported by tilt.

## 9. Problem 7: pasting markers leaves a dark rim (new)

**What happens.** `paste_warped` warps the patch, which already fades to black at its rim, and then multiplies it by alpha again. The rim is darkened twice.

In symbols: let $P$ be the patch value, $B$ the background and $\alpha$ the share of a pixel the patch covers. The warp already returns $W = \alpha P$. The right blend and the one in the code are

$$I_{\text{right}} = W + (1-\alpha)B = \alpha P + (1-\alpha)B, \qquad I_{\text{code}} = \alpha W + (1-\alpha)B = \alpha^2 P + (1-\alpha)B$$

The difference is $-\alpha(1-\alpha)P$. It is zero inside the patch ($\alpha = 1$) and outside it ($\alpha = 0$), and largest on the rim at $\alpha = 0.5$, where it is $-P/4$. For white paper that is $-64$ grey levels, which is the 191 in the table below.

![The dark rim](figures/fig_alpha_rim.png)

*Figure 6. A marker's white margin on a white background, zoomed in. Left: the current `paste_warped`. Right: the corrected blend.*

**Evidence.**

| Background | Rim pixels, current code | With the fix | Valid range |
|---|---|---|---|
| white 255 | 191 to 249 | 255 | 255 |
| grey 128 | 112 to 246 | 131 to 252 | 128 to 255 |
| dark 30 | 29 to 244 | 35 to 250 | 30 to 255 |

**Why it matters.** On grey 128 it is almost invisible, which is why v1 and v2 look fine. On a photo it draws a thin dark line around every pasted marker. A network will happily learn "dark outline = marker". That works on synthetic images and fails on real ones.

**Fix.** `paste` in `src/data/scene.py` uses `warped + (1 - alpha) * background`. `paste_warped` is left alone so v1 and v2 stay reproducible.

## 10. Problem 8: the reader lets through about 5% of random patterns

**Your note.** About 200 x 17 / 65,536 = 5% of random 16-bit patterns pass the 1-wrong-bit cut-off.

**Why it matters now.** OpenCV rarely hands junk to its reader. A network will, because it has no built-in filter.

**Fix.** A real marker has 20 black border cells. `read_marker` in `src/detectors/cnn.py` rejects a quad when more than 4 of them read white. For random cells:

$$P(\text{bits pass}) = \frac{200 \times 17}{65536} = 5.2\%, \qquad P(\text{border passes}) = \frac{1}{2^{20}}\sum_{k=0}^{4}\binom{20}{k} = \frac{6196}{1048576} = 0.59\%$$

200 is the 50 markers in 4 turns, and 17 is each pattern plus its 16 one-bit neighbours. Both must pass, so junk gets through with probability $0.052 \times 0.0059 = 0.03\%$: about 1 time in 3,000, down from 1 in 20. Your `decoder.py` is unchanged. Checked on 820 clean reads: none rejected.

## 11. Problem 9: how to get corners good enough to read small markers

**Your finding.** Reading starts to fail when corners are about 1 px off on markers under 40 px. Target: 0.5 px. You expected to need a polishing step after the network.

**The obvious polish is too weak.** OpenCV's `cornerSubPix` looks at a small window around each corner. On a small marker that window is 3x3 px, so it can only fix a corner that is already within about 1 px. It also carries the inward bias from section 5.

**Better fix.** A corner is where two sides meet, and a side is long. `polish_edges` in `src/decoding/polish.py` walks along each side, finds the dark-to-bright step at many points to a fraction of a pixel, fits a straight line through them, and crosses neighbouring lines. A 30 px side gives 30 measurements where a corner window gives one.

![How the edge polish works](figures/fig_polish_concept.png)

*Figure 7. Left: short probes are laid across each side of the rough quad. Middle: along one probe the brightness steps from black border to white margin; the centre of that step is the edge. Right: a line through the edge points of each side, and the corners where the lines cross.*

**The maths.** Take one probe, starting at a point $\mathbf{b}$ on the guessed side and running along the outward direction $\mathbf{n}$. Sample the brightness $I(t)$ at $t = -r, \dots, r$ in half-pixel steps. Going outward the edge is dark to bright, so only rises count:

$$g(t) = \max\big(0,\ I(t + 0.5) - I(t - 0.5)\big)^2, \qquad t^\ast = \frac{\sum_t t\,g(t)}{\sum_t g(t)}, \qquad \mathbf{e} = \mathbf{b} + t^\ast \mathbf{n}$$

$t^\ast$ is where the step is, to a fraction of a pixel, and $\mathbf{e}$ is one edge point. A side of length $L$ px gives about $N = L$ such points. A line is fitted through them (with a Huber loss, so a probe that hit an occluder does not drag it), and each corner is the crossing of two neighbouring lines. The reach is $r = 0.6$ cells, kept between 2 and 6 px, so a probe stays inside the black border on one side and the white margin on the other.

If each edge point is off by a random $\sigma_e$, the fitted line is off by about $\sigma_e / \sqrt{N}$. With 30 points that is 5 to 6 times better than any single measurement, which is the gain a corner window can't have.

**Evidence.** `scripts/13_corner_polish.py`: the same test as your `06_corner_noise.py`, with each polish applied to the same bad starting corners.

![Corner polish results](figures/fig_polish_results.png)

*Figure 8. Markers under 40 px.*

Median corner error in px, with the share of markers read correctly in brackets. Markers under 40 px, the hard case:

| Data | Start error (sigma) | No polish | `cornerSubPix` | Edge fit |
|---|---|---|---|---|
| `synthetic_v2` (clean) | 0 px | 0.00 (100%) | 0.32 (100%) | 0.04 (100%) |
| | 0.5 px | 0.61 (100%) | 0.40 (100%) | 0.04 (100%) |
| | 1 px | 1.20 (97%) | 0.84 (97%) | **0.04 (100%)** |
| | 2 px | 2.48 (60%) | 2.27 (63%) | **0.08 (83%)** |
| `test_hard` (blur, noise, light, cover) | 0 px | 0.00 (94%) | 0.33 (94%) | 0.16 (93%) |
| | 1 px | 1.19 (87%) | 1.04 (89%) | **0.16 (93%)** |
| | 2 px | 2.44 (57%) | 2.28 (58%) | **0.30 (80%)** |

Three things to read from it. Starting from perfect corners, `cornerSubPix` makes them *worse* (0.00 to 0.32 px): that is its inward bias. From 1 px off it barely helps a small marker. The edge fit brings a 2 px error down to under 0.1 px on clean images and 0.3 px on hard ones.

For markers of 40 px and more, both methods work from 1 px off, and the edge fit is still about 7 times more precise on clean images (0.03 against 0.22 px). On `test_hard` about 6% of markers can't be read even with perfect corners; that is the reader's own limit under blur and cover, not a corner problem.

**Explanation.** The line fit averages many edge points, so noise on any one of them matters little, and it has no inward bias because it finds the edge itself and not the black pixels next to it.

**Conclusion.** With this polish the network only has to get within about 2 px. That is a far easier job than 0.5 px, and it is the main reason the design in `docs/03-detector-design.md` is expected to read small markers. The polish also works on OpenCV's corners, so `11_evaluate.py` has a row for "OpenCV + edge polish". Any gain must be credited to the polish and not to the network.

**Limit.** This is measured on synthetic images, where sides are perfectly straight. A real lens bends them slightly. Expect less on real photos, and measure it there.

## 12. Problem 10: clean grey images only

This was already on your list as the sim-to-real gap. The new generator adds, each with its own switch: busy backgrounds with marker-like distractors (and photos from any folder), ink and paper levels, light gradients, shadows, glare, things lying across the marker, focus and motion blur, sensor noise and JPEG. See `docs/03-detector-design.md`.

## 13. Housekeeping

- **Three session notes for one session.** `notes/sessions/2026-11-22-1355-*` exists three times with near-identical text. Keep one.
- **"13/13 pass".** `scripts/02_test_metrics.py` runs 14 checks, all passing.
- **`requirements.txt` has no PyTorch.** Added `requirements-train.txt` with the install line for the RTX 5070 Ti.
- **`synthetic_v2` is not on the PC.** `data/` is git-ignored and v2 was made on the Mac. Running `scripts/03_make_dataset.py` rebuilds it. Checked: it reproduces the same 0.989 baseline.
- **Session guide run commands are macOS only.** On Windows: `BlackswanSpace\Scripts\activate` and `python`, not `python3`.
- **Public data uses another dictionary.** Flying-ArUco v2, the DeepArUco++ training set, is built from `DICT_6X6_250`, not 4x4_50. Shadow-ArUco comes from the same group, so check it the way your note says before relying on it. At best these sets test detection without reading, and only if a network trained on 4x4 markers transfers. Your own photos are the real-data test.
- **OpenCV confidence.** OpenCV 5 has `detectMarkersWithConfidence`. That answers the parked question: OpenCV can be drawn as a short curve, not just a point.

## 14. What you did well

Worth keeping exactly as they are: labels from the generator and never from OpenCV, testing the scorer before trusting it, freezing the baseline, printing n next to every recall, the oracle test for the reader, and writing down what is observed separately from what is guessed. The frame problem was solvable precisely because your note listed what was ruled out and why, so the wrong assumption was easy to find.
