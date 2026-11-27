# Results

Every number measured so far, with what produced it. New results go in as new rows; nothing here is overwritten.

All runs: numpy 2.5.5, opencv-python 5.1.0.95, 26 Nov 2026. Times are from a 2-core CPU with no graphics card, so they only show proportions.

**Read this first.** The CNN rows in sections 9 and 10 come from a *smoke run*: 4,500 steps of 8 images at 320 px on a CPU, about 45 minutes. Its job was to prove the code works end to end. Treat those numbers as "the pipeline works and roughly where it stands", not as the result. The first GPU run, `v0` (section 12), saw about 20 times more images at a larger size; its `dev` results arrive from the overnight queue.

## 1. How to read the tables

- **Recall**: of the real markers, the share found. **Precision**: of the detections, the share that are real.
- **Error bar**: one standard error,
  $$SE = \sqrt{\frac{p(1-p)}{n}}$$
  so a recall of 0.80 on 900 markers is good to about ±0.013, and on 100 markers to ±0.04.
- **Final level**: found *and* read with the right id. **Candidate level**: found, id ignored.
- **Strict recall**: found, and the quad's corner error is under 15% of the marker side.
- **Median / p95**: corner error in px, for the markers that were found. p95 is the error that 95% of them stay under.

## 2. OpenCV baseline

| Data | Detector | Precision | Recall | Missed | Median err | p95 err |
|---|---|---|---|---|---|---|
| `synthetic_v1` (1200) | default + sub-pixel (**frozen**, `381ee1e`) | 1.000 | 0.963 ± 0.005 | 44 | 0.25 px | 0.64 px |
| | frame rule off | 1.000 | 1.000 | 0 | 0.25 px | 0.64 px |
| `synthetic_v2` (1200) | default + sub-pixel | 1.000 | 0.989 ± 0.003 | 13 | 0.22 px | 0.57 px |
| | frame rule off | 1.000 | 0.999 ± 0.001 | 1 | 0.22 px | 0.57 px |
| | frame rule off + edge polish | 1.000 | 0.999 ± 0.001 | 1 | 0.03 px | 0.10 px |
| | AprilTag mode | 1.000 | 0.998 ± 0.001 | 2 | 0.60 px | 0.66 px |
| `test_clean` (900) | default + sub-pixel | 1.000 | 0.968 ± 0.006 | 29 | 0.24 px | 0.59 px |
| | frame rule off | 1.000 | 0.999 ± 0.001 | 1 | 0.24 px | 0.58 px |
| | frame rule off + edge polish | 1.000 | 0.999 ± 0.001 | 1 | 0.04 px | 0.15 px |
| | AprilTag mode | 1.000 | 0.980 ± 0.005 | 18 | 0.60 px | 0.67 px |
| `test_hard` (898) | default + sub-pixel | 1.000 | 0.767 ± 0.014 | 209 | 0.36 px | 1.79 px |
| | frame rule off | 1.000 | 0.784 ± 0.014 | 194 | 0.36 px | 1.80 px |
| | frame rule off + edge polish | 1.000 | 0.784 ± 0.014 | 194 | 0.09 px | 0.72 px |
| | AprilTag mode | 0.999 | 0.755 ± 0.014 | 220 | 0.65 px | 1.41 px |
| `test_edge` (900) | default + sub-pixel | 1.000 | 0.807 ± 0.013 | 174 | 0.23 px | 0.61 px |
| | frame rule off | 1.000 | 1.000 | 0 | 0.24 px | 0.65 px |
| | AprilTag mode | 1.000 | 0.931 ± 0.008 | 62 | 0.60 px | 0.67 px |

Commands: `python scripts/04_run_baseline.py [dir]` for the frozen rows, `python scripts/11_evaluate.py <dirs>` for the rest. The test sets here were built with `10_make_testsets.py --images 150`.

What it shows:

- On clean images OpenCV with the frame rule off misses 1 marker in 900 to 1200. That is the bar on clean data, and a network will not clear it by much, if at all.
- On hard images it loses about 1 marker in 5.
- The frame rule also costs recall on busy backgrounds (`test_clean` 0.968, `test_edge` 0.807). It is not an artefact of the flat grey canvas.

## 3. The frame rule

![Evidence for the frame rule](figures/fig_frame_evidence.png)

*Figure 1. Left: the number of missed markers on v1 follows `minDistanceToBorder` and nothing else. Middle: padding the image by 12 px removes every miss. Right: the same data on seven OpenCV versions.*

![One missed marker and the squares OpenCV finds around it](figures/fig_frame_rule.png)

*Figure 2. Marker 3 of `00154.png`, 8 px from the bottom of the image. Left: OpenCV's candidate stage finds the marker's own square (green) and larger squares around it (blue: the largest). The largest one enters the 3 px band at the frame, and OpenCV drops the whole group. Right: the thresholded image, where the ring around the white margin is what creates the outer squares.*

| Check | Result |
|---|---|
| Model "the group's largest square is within 3 px of the frame" against OpenCV, per marker | 44 of 44 misses and 1156 of 1156 hits predicted |
| Size of the square that triggered the rule | 1.33x to 1.67x the marker |
| Rejected squares that "matched" a missed marker under the loose rule | 21, sized 0.15x to 0.46x the marker, corner error 0.50 to 0.70 sides |

Command: `python scripts/07_frame_effect.py`.

With enough markers in each bin (`test_edge`):

![Recall against the frame](figures/fig_edge_recall.png)

*Figure 3. Recall by gap to the frame, 142 to 256 markers per bin. OpenCV's default loses up to 38% of markers in the worst bin. With the rule off it finds all 900. The CNN (smoke run) is flat at about 0.85 to 0.90: it has no frame problem to speak of, and it is also not yet as good as the fixed OpenCV anywhere on clean data.*

## 4. OpenCV's inward bias

![Inward bias for two ways of rendering](figures/fig_bias.png)

*Figure 4. How far OpenCV's corners sit inside the true ones. The two renders agree, so the bias is OpenCV's and not the render's.*

On every dataset in section 2 the perimeter ratio of OpenCV's quads is 0.990 to 0.995 (under 1 = shrunk). After the edge polish it is 1.0000 to 1.0005.

## 5. Size split in v2

![Share of small markers per seed](figures/fig_size_split.png)

*Figure 5. The share of markers under 40 px for six seeds of the v2 generator. Seed 0 is low by chance; measuring from jittered corners removes another half point.*

## 6. Reader

| Test | Result |
|---|---|
| Perfect corners, v2 and v1 (`05_decode_oracle.py`) | 1200 / 1200, all with 0 wrong bits |
| Shifted starting corner, 205 clean markers x 4 starts (`08_check_targets.py`) | 820 right, 0 wrong, 0 rejected |
| Perfect corners on `test_hard` (`13_corner_polish.py`, sigma 0) | 94% to 95% read. The rest are too blurred or covered to read at all |

## 7. Corner polish

![Corner polish on corners with known error](figures/fig_polish_results.png)

*Figure 6. Markers under 40 px. Corners are moved by a known random amount, then polished. `cornerSubPix` barely helps from 1 px off and adds 0.3 px to corners that were perfect. The edge fit stays under 0.1 px on clean images from 2 px off.*

| Data | Start (sigma) | No polish | `cornerSubPix` | Edge fit |
|---|---|---|---|---|
| `synthetic_v2`, under 40 px | 0 | 0.00 px (100%) | 0.32 (100%) | 0.04 (100%) |
| | 0.5 | 0.61 (100%) | 0.40 (100%) | 0.04 (100%) |
| | 1 | 1.20 (97%) | 0.84 (97%) | 0.04 (100%) |
| | 2 | 2.48 (60%) | 2.27 (63%) | 0.08 (83%) |
| `synthetic_v2`, 40 to 80 px | 1 | 1.22 (100%) | 0.22 (100%) | 0.03 (100%) |
| | 2 | 2.45 (97%) | 1.24 (97%) | 0.03 (100%) |
| `synthetic_v2`, 80 px and up | 2 | 2.46 (100%) | 0.21 (100%) | 0.03 (100%) |
| `test_hard`, under 40 px | 0 | 0.00 (94%) | 0.33 (94%) | 0.16 (93%) |
| | 1 | 1.19 (87%) | 1.04 (89%) | 0.16 (93%) |
| | 2 | 2.44 (57%) | 2.28 (58%) | 0.30 (80%) |
| `test_hard`, 40 to 80 px | 2 | 2.48 (92%) | 1.60 (93%) | 0.11 (95%) |

Median corner error, with the share read correctly in brackets. Command: `python scripts/13_corner_polish.py [dir]`.

## 8. Checks on the network's plumbing

| Check | Result |
|---|---|
| Labels → targets → decoder, 300 training scenes (`08_check_targets.py`) | 707 markers: recall 1.0000, precision 1.0000, error 0.0000 px |
| Parameters | 1.83 M (7.3 MB) |
| Operations | 6.1 / 18.4 / 41.6 GFLOPs at 640x480 / 1280x720 / 1920x1088 |
| Network time on the 2-core CPU | 37 / 115 / 284 ms |
| ONNX export (`12_benchmark.py --onnx`) | Works |

## 9. First network: the CPU smoke run

Command: `python scripts/09_train.py --out runs/cpu_v0 --steps 4500 --batch 8 --size 320 --workers 1 --val-every 500 --val-scenes 60`. Best checkpoint at step 4,000. Its weights are in the folder as `runs/cpu_smoke/best.pt` (network only, 7 MB), so every command below can be tried before any training: use `--weights runs/cpu_smoke/best.pt`.

![Training curves](figures/fig_training.png)

*Figure 7. Left: the four parts of the loss. Middle: validation. The network finds almost every marker after 1,000 steps; reading them takes longer because it needs good corners. Right: the network's own corner error, before any polish, falls from 7 px to 0.4 px.*

| Step | Found | Precision | Corner error (no polish) | Found and read |
|---|---|---|---|---|
| 500 | 0.919 | 0.822 | 7.14 px | 0.130 |
| 1000 | 0.988 | 0.803 | 2.49 px | 0.460 |
| 2000 | 0.994 | 0.958 | 0.62 px | 0.807 |
| 3000 | 0.994 | 0.941 | 0.49 px | 0.845 |
| 4000 | 0.994 | 0.982 | 0.41 px | 0.888 |
| 4500 | 0.994 | 0.964 | 0.41 px | 0.888 |

The curves had not flattened. It was still improving when it stopped.

### 9.1 Main table

| Data | Detector | Level | Precision | Recall | Strict | Median err | p95 err |
|---|---|---|---|---|---|---|---|
| `synthetic_v2` | OpenCV, frame rule off | final | 1.000 | 0.999 ± 0.001 | 0.999 | 0.22 | 0.57 |
| | CNN | candidate | 1.000 | 1.000 | 0.983 | 0.03 | 0.20 |
| | CNN | final | 0.998 | 0.962 ± 0.006 | 0.961 | 0.03 | 0.11 |
| `test_clean` | OpenCV, frame rule off | final | 1.000 | 0.999 ± 0.001 | 0.999 | 0.24 | 0.58 |
| | CNN | candidate | 0.986 | 1.000 | 0.938 | 0.04 | 19.6 |
| | CNN | final | 0.996 | 0.888 ± 0.011 | 0.882 | 0.04 | 0.26 |
| `test_hard` | OpenCV, frame rule off | final | 1.000 | 0.784 ± 0.014 | 0.784 | 0.36 | 1.80 |
| | OpenCV, accepted + rejected | candidate | 0.435 | 0.916 ± 0.009 | 0.839 | 0.47 | 35.7 |
| | CNN | candidate | 0.987 | 0.999 ± 0.001 | 0.922 | 0.14 | 22.0 |
| | CNN | final | 0.997 | 0.813 ± 0.013 | 0.812 | 0.10 | 1.12 |
| `test_edge` | OpenCV, frame rule off | final | 1.000 | 1.000 | 1.000 | 0.24 | 0.65 |
| | CNN | candidate | 0.989 | 1.000 | 0.938 | 0.04 | 17.3 |
| | CNN | final | 0.994 | 0.876 ± 0.011 | 0.873 | 0.04 | 0.17 |

Command: `python scripts/11_evaluate.py data/test_clean data/test_hard data/test_edge data/synthetic_v2 --weights runs/cpu_v0/best.pt --ablate --pr`.

What it shows:

1. **The network spots almost every marker.** Loose candidate recall is 0.999 to 1.000 on all four sets, with 1 to 1.4% false alarms before reading.
2. **About 6% of its quads are the wrong shape** (strict 0.92 to 0.94 on the new sets). The p95 error of 17 to 22 px is that tail: one corner of a large or steeply tilted marker lands far off.
3. **Reading then loses a few more.** Final recall is 0.81 to 0.96.
4. **On clean images OpenCV is clearly better** (0.999 against 0.89). On `test_clean`, of the 101 markers the CNN failed, OpenCV found 100, and the CNN found none that OpenCV missed.
5. **On hard images the two are level**: 0.813 against 0.784.

### 9.2 Is 0.813 against 0.784 a real difference?

Both detectors saw the same 898 markers:

| | OpenCV found | OpenCV missed |
|---|---|---|
| **CNN found** | 617 | 113 |
| **CNN missed** | 87 | 81 |

Only the 200 markers they disagree on carry information. If the detectors were equally good, each of those would be a coin flip. Getting a split at least as uneven as 113 to 87 from a fair coin has probability

$$p = 2\sum_{k=0}^{87}\binom{200}{k}\left(\tfrac12\right)^{200} \approx 0.077$$

That is not small enough to call. **The honest statement: on the hard set this smoke-run network is level with OpenCV, and they fail on different markers.** 113 + 87 markers found by only one of them also says that using both together would beat either.

### 9.3 Where each one fails

![Recall on the hard set by cover, tilt and size](figures/fig_conditions.png)

*Figure 8. `test_hard`, final level. Error bars are one standard error.*

| | n | OpenCV, frame rule off | CNN |
|---|---|---|---|
| Nothing on the marker | 679 | **0.937** | 0.859 |
| Small cover | 104 | 0.538 | **0.769** |
| Large cover | 115 | 0.104 | **0.583** |
| Tilt 0 to 30° | 435 | 0.789 | **0.913** |
| Tilt 30 to 50° | 278 | 0.788 | **0.888** |
| Tilt over 50° | 185 | **0.768** | 0.465 |
| Side under 40 px | 275 | 0.742 | **0.869** |
| Side 40 to 80 px | 262 | 0.794 | **0.863** |
| Side over 80 px | 361 | **0.809** | 0.734 |

This is the pattern the design predicted. OpenCV needs one closed outline, so anything lying across the border is fatal: 10% recall with a large cover. The network degrades gently. The network's own weak spots are steep tilt and large markers. Both were rare in this run's small 320 px training images, so they are the first things to re-check after proper training.

### 9.4 One condition at a time

![Robustness sweeps](figures/fig_sweeps.png)

*Figure 9. Final-level recall as one condition gets worse and everything else stays clean. 640x480 images, markers 30 to 120 px, about 300 markers per point.*

| Condition | Level | n | OpenCV default | OpenCV, frame rule off | OpenCV AprilTag mode | CNN (smoke run) |
|---|---|---|---|---|---|---|
| blur sigma px | 0 | 300 | 0.957 | **1.000** | 0.983 | 0.847 |
|  | 1 | 298 | 0.960 | **1.000** | 0.993 | 0.889 |
|  | 2 | 300 | 0.897 | 0.910 | 0.873 | 0.900 |
|  | 3 | 299 | 0.692 | 0.699 | 0.659 | **0.809** |
|  | 4 | 299 | 0.485 | 0.488 | 0.455 | **0.605** |
| motion blur px | 0 | 300 | 0.973 | **1.000** | 0.990 | 0.843 |
|  | 5 | 300 | 0.913 | **0.967** | 0.960 | 0.877 |
|  | 9 | 299 | 0.669 | 0.682 | 0.776 | **0.880** |
|  | 15 | 297 | 0.131 | 0.145 | 0.391 | **0.636** |
| noise sigma | 0 | 300 | 0.957 | **1.000** | 0.990 | 0.890 |
|  | 10 | 300 | 0.960 | **1.000** | 0.970 | 0.877 |
|  | 20 | 299 | 0.980 | **1.000** | 0.980 | 0.916 |
|  | 40 | 299 | 0.970 | **1.000** | 0.990 | 0.856 |
| contrast (paper - ink) | 255 | 300 | 0.973 | **1.000** | 0.983 | 0.887 |
|  | 120 | 298 | 0.980 | **1.000** | 0.977 | 0.896 |
|  | 60 | 300 | 0.973 | **1.000** | 0.860 | 0.827 |
|  | 30 | 299 | 0.903 | **0.916** | 0.686 | 0.632 |
| occluder size / side | 0 | 299 | 0.963 | **0.997** | 0.983 | 0.880 |
|  | 0.1 | 300 | 0.453 | 0.463 | 0.530 | **0.797** |
|  | 0.2 | 300 | 0.093 | 0.097 | 0.113 | **0.577** |
|  | 0.3 | 299 | 0.010 | 0.010 | 0.020 | **0.385** |
| tilt deg | 0-10 | 300 | 0.953 | 1.000 | 0.983 | 0.977 |
|  | 30-40 | 298 | 0.946 | 1.000 | 0.973 | 0.973 |
|  | 50-60 | 299 | 0.953 | **1.000** | 0.993 | 0.702 |
|  | 65-75 | 295 | 0.956 | **0.986** | 0.953 | 0.125 |
| shadow | 0 | 298 | 0.963 | **1.000** | 0.987 | 0.859 |
|  | 1 | 299 | 0.967 | **0.990** | 0.936 | 0.893 |
| glare | 0 | 300 | 0.970 | **1.000** | 0.980 | 0.907 |
|  | 1 | 300 | 0.947 | **1.000** | 0.967 | 0.877 |
| side px | 12-16 | 300 | 0.897 | **0.907** | 0.473 | 0.860 |
|  | 16-24 | 300 | 0.950 | 0.980 | 0.857 | 0.953 |
|  | 24-40 | 300 | 0.973 | 1.000 | 0.983 | 0.970 |
|  | 40-80 | 300 | 0.960 | **1.000** | 0.977 | 0.933 |
|  | 80-160 | 201 | 0.960 | **1.000** | 0.960 | 0.776 |

Bold marks a lead of more than 0.03 between the fixed OpenCV and the CNN. Command: `python scripts/11_evaluate.py --sweep --weights runs/cpu_v0/best.pt`.

Reading it:

- **CNN ahead:** focus blur from sigma 3, motion blur from 9 px, anything lying on the marker.
- **OpenCV ahead:** clean images, noise (OpenCV is untouched by noise up to sigma 40), low contrast, steep tilt, large markers.
- **Low contrast and tilt over 65° are outside what this network was trained on** (training contrast is at least 90 grey levels and tilt at most 65°). The network does not extrapolate. That is a lesson about training ranges, and it is cheap to fix.
- **Shadow and glare** as generated here do not trouble OpenCV. If they are to be a talking point, they need to be harsher, or measured on real photos.
- **False positives.** OpenCV's precision never fell below 0.997. The CNN's stayed above 0.977 except at tilt 65 to 75°, where it was 0.77: beyond its training range it reads wrong ids from badly placed quads.

### 9.5 What each part of the detector adds

![Ablation](figures/fig_ablation.png)

*Figure 10. `test_clean`, candidate level. Switching on one part at a time.*

| Detector parts | Strict recall | Median corner error | Final recall |
|---|---|---|---|
| Network steps only | 0.840 | 4.50 px | n/a |
| + snap to corner peaks | 0.948 | 0.36 px | 0.890 |
| + `cornerSubPix` | n/a | 0.24 px | 0.888 |
| + edge polish | 0.938 | 0.04 px | 0.888 |

- **Snapping is essential.** The rough steps alone are 4.5 px off. The second heatmap brings that to 0.36 px.
- **The edge polish brings 0.36 px down to 0.04 px.** That is 6 times better than OpenCV's 0.24 px on the same images.
- **The polish does not raise recall here.** The markers that fail have a corner far off, beyond the polish's reach. It even costs 1 point of strict recall: on 9 quads of 900 it pulled a rough quad onto a wrong edge. The polish fixes fine errors. Gross errors have to be fixed by training.
- **Credit where due:** the same polish on OpenCV's corners gives the same 0.04 px (section 2). The accuracy gain belongs to the polish, not to the network.

### 9.6 An example

![Example detections](figures/fig_detections.png)

*Figure 11. A scene built to be hard in the way OpenCV dislikes: every marker is blurred and has something lying across it. It was chosen to show the difference and is not a typical image; on a clean image the picture is the other way round.*

## 10. Time

| | 1280x720 image, 6 markers, 2-core CPU |
|---|---|
| OpenCV default | about 5 ms (13 ms on hard images) |
| Edge polish | 8 to 11 ms, so under 2 ms per marker |
| Network alone | 115 ms |
| Whole CNN detector | about 135 ms |

These say nothing about a Jetson. See `03-detector-design.md`, section 6.

## 11. Not measured yet

- ~~A properly trained network~~: trained 26 Nov (section 12). Its `dev` evaluation runs overnight.
- Real photos. Every number above is from generated images, and the hard test set comes from the same generator the network trained on, which flatters the network.
- Photo backgrounds in training.
- ~~Spread between training runs with different seeds~~: measured 27 Nov (section 13.7).
- Time on a Jetson.

## 12. v0, the first GPU run (26 Nov)

30,000 steps, batch 24, 512 px, seed 1, on the RTX 5070 Ti, in 2 h 04 min. Commit `7958f56`; the full record is in `02-plan.md`, section 6.4. Validation is the check built into training: 80 scenes drawn the same way as the training scenes (seed 2001), 228 markers, scored without the corner polish.

| Step | Loss | Recall | Precision | Corner error, median (px) | p95 (px) | Ids read |
|---|---|---|---|---|---|---|
| 1,000 | 0.988 | 0.991 | 0.930 | 0.555 | 12.0 | 0.846 |
| 3,000 | 0.672 | 0.996 | 0.978 | 0.371 | 1.61 | 0.934 |
| 5,000 | 0.568 | 0.996 | 1.000 | 0.319 | 1.50 | 0.952 |
| 10,000 | 0.480 | 0.996 | 0.996 | 0.297 | 1.16 | 0.952 |
| 20,000 | 0.337 | 1.000 | 1.000 | 0.217 | 0.99 | 0.952 |
| 28,000 | 0.276 | 1.000 | 1.000 | 0.197 | 0.85 | 0.961 |
| 30,000 | 0.289 | 1.000 | 1.000 | 0.207 | 0.89 | 0.961 |

Every row is in `runs/v0/log.csv`.

What it shows:

- **Finding markers is solved on scenes like the training ones.** One miss in 228 (recall 0.996) until step 17,000, none after.
- **The worst corners improved most.** p95 went from 12 px at step 1,000 (some quads badly wrong) to under 1 px from step 20,000.
- **Corner error kept falling but slowly at the end:** 0.217 → 0.207 px over the last 10,000 steps, with 0.197 at step 28,000. On about 900 corners that's close to the check's own noise. C20 (`v0_long`) tests it properly.
- **Reading is the bottleneck.** 0.961 = 219 of 228: 9 markers found but not read. It has been flat since step 15,000.
- **The check has saturated.** v0 scores 1.000 here, so it can no longer rank runs. The `dev` sets (harder, and with shadows) do that.
- **Compared with the smoke run** (section 9): that run's corners were 0.36 px raw on `test_hard`. These numbers are on easier scenes, so the real comparison comes from the `dev` evaluation.

The `dev` results, the noise floor, the screening runs and the 60,000-step run are in section 13.

## 13. The first overnight queue (26-27 Nov)

`python scripts/17_queue.py` (plan `night1`), 16:36 to 05:49, 47 jobs, none failed. Code at the queue's own commit (26 Nov, 16:37). Every number below is on the `dev` sets (about 1,800 markers each, so ±0.006 at 0.94 and ±0.008 at 0.87), never the test sets. Logs: `outputs/queue/`; numbers: `outputs/eval/<run>/`.

### 13.1 v0 against OpenCV

Final level (found and read with the right id):

| Detector | `dev_clean` | `dev_edge` | `dev_hard` | `dev_shadow` | Precision (lowest of the four) | ms per image |
|---|---|---|---|---|---|---|
| OpenCV default | 0.974 | 0.819 | 0.731 | 0.547 | 0.999 | 3 to 7 |
| OpenCV, frame rule off | 0.999 | 0.999 | 0.744 | 0.556 | 0.999 | 3 to 7 |
| OpenCV, frame rule off + edge polish | 0.999 | 0.999 | 0.744 | 0.556 | 0.999 | 9 to 15 |
| OpenCV AprilTag mode | 0.984 | 0.943 | 0.729 | 0.281 | 0.998 | 146 to 182 |
| **CNN (v0)** | **1.000** | **0.999** | **0.939** | **0.872** | 0.999 | 20 to 22 |

Paired, on the same markers (CNN against OpenCV with the frame rule off):

| Set | Both read | Only CNN | Only OpenCV | Neither |
|---|---|---|---|---|
| `dev_clean` | 1796 | 2 | 0 | 0 |
| `dev_edge` | 1798 | 1 | 1 | 0 |
| `dev_hard` | 1334 | 354 | 3 | 106 |
| `dev_shadow` | 985 | 583 | 15 | 215 |

- **Clean and near the frame: a tie** once OpenCV's frame rule is off. The default OpenCV loses 18% of markers near the frame (section 3).
- **Hard and shadow: the CNN reads 354 and 583 markers OpenCV doesn't, and loses 3 and 15.**
- Corner error after polish, `dev_hard`: CNN 0.11 px median (p95 0.88), OpenCV 0.38 px (p95 1.91); OpenCV with the edge polish 0.09 px. Precision on corners comes from the polish, not from the network.
- Times are on the PC (network on the RTX 5070 Ti, the rest on the processor) and only show proportions. Half the CNN's 20 ms is the edge polish (`cnn_raw`: about 10 ms).

By condition, `dev_hard`, final level:

| | OpenCV, frame rule off | CNN |
|---|---|---|
| Side under 40 px (533) | 0.645 | 0.912 |
| Side 40 to 80 px (570) | 0.793 | 0.954 |
| Side over 80 px (694) | 0.780 | 0.948 |
| Not covered (1335) | 0.912 | 0.981 |
| Covered 1 to 15% (231) | 0.463 | 0.939 |
| Covered over 15% (231) | 0.056 | 0.697 |

`dev_shadow` by side: OpenCV 0.633 / 0.548 / 0.499, CNN 0.922 / 0.870 / 0.833. Larger markers suffer more, because a shadow is more likely to cross them.

OpenCV's rejected squares contain most of the markers it fails to read: candidate recall with rejected squares included is 0.902 on `dev_hard` and 0.949 on `dev_shadow` (precision 0.42 and 0.23). So OpenCV mostly *finds* the square and fails to *read* it. That makes C23 (our reader on OpenCV's squares) worth running.

### 13.2 What each decoding part adds, on trained weights

Same network, one part changed (`--ablate`):

| Row | `dev_clean` | `dev_edge` | `dev_hard` | `dev_shadow` | Corner error `dev_hard` (median / p95) |
|---|---|---|---|---|---|
| CNN, all parts (edge polish, snap, regroup, adaptive reader) | 1.000 | 0.999 | 0.939 | 0.872 | 0.11 / 0.88 |
| Polish: `cornerSubPix` instead of edges | 1.000 | 0.999 | 0.940 | 0.869 | 0.40 / 1.46 |
| No polish (`cnn_raw`) | 1.000 | 0.999 | **0.945** | 0.870 | 0.23 / 0.84 |
| No polish, no snap: candidate level, strict | 0.999 | 0.996 | 0.999 | 0.918 | 1.08 / 4.22 |
| No regroup (C12 off) | 0.999 | 0.997 | 0.939 | 0.869 | 0.11 / 0.89 |
| One cut-off for the whole marker (C11 off) | 1.000 | 0.999 | 0.933 | **0.478** | 0.10 / 0.88 |
| Old decoding (both off) | 0.999 | 0.997 | 0.933 | 0.479 | 0.10 / 0.88 |

- **The adaptive reader (C11) is the largest single part:** 0.478 → 0.872 on shadow. The one-cut-off reader also gets ids *wrong* under shadow: its precision drops to 0.975, against 0.999.
- **Snapping still matters:** without it the raw corners are about 1.1 px off (median), with it 0.23 px.
- **Regroup (C12) barely matters now:** at most 0.003. It fixed the smoke run's 45° quads; v0 hardly makes them (2 wrong-shape quads in 1,797 on `dev_hard`).
- **The edge polish makes reading slightly worse on `dev_hard`** (0.939 against 0.945 without polish, about 11 markers), while making corners twice as precise. Pulled corners near an occluder or blur are the likely cause. Reading with both sets of corners and keeping whichever reads is a free fix to test (C35 in the plan).

### 13.3 Where v0 still loses markers (`15_failures.py`)

| Set | Read | Not spotted | Weak peak | Wrong shape | Not read | Wrong id |
|---|---|---|---|---|---|---|
| `dev_clean` (1798) | 1.000 | 0 | 0 | 0 | 0 | 0 |
| `dev_hard` (1797) | 0.939 | 0 | 0 | 2 | 107 (0.060) | 0 |
| `dev_shadow` (1798) | 0.872 | 82 (0.046) | 36 (0.020) | 14 (0.008) | 97 (0.054) | 1 |

- **`dev_hard`: everything is found; every loss is reading.** Not read by cover: 1.9% uncovered, 5.6% at 1 to 15% covered, 29.9% over 15% covered. By size: 8.6% under 40 px, 4 to 5% above.
- **`dev_shadow`: half the loss is not finding the marker,** mostly under blinds: by shadow kind, read / not spotted is edge 0.959 / 0.000, dapple 0.916 / 0.014, blinds 0.738 / 0.124. Blinds put many parallel edges across the marker, the hardest shadow for a network that never saw one.
- Wrong ids: 1 in 5,393 markers. One false alarm on a background in `dev_clean`.

### 13.4 Pose (`dev_pose`, 1,029 markers every detector found)

| Detector | Rotation, median | Rotation, p95 | Position error, median (% of distance) | Flipped |
|---|---|---|---|---|
| OpenCV, frame rule off | 0.35° | 4.35° | 0.41% | 3.6% |
| OpenCV, frame rule off + edge polish | 0.09° | 0.83° | 0.03% | 1.1% |
| OpenCV AprilTag mode | 0.16° | 1.94° | 0.07% | 3.0% |
| **CNN (v0)** | **0.09°** | 0.95° | **0.03%** | **1.0%** |
| CNN with `cornerSubPix` | 0.35° | 5.34° | 0.41% | 4.2% |
| CNN, no polish | 0.43° | 21.0° | 0.17% | 6.5% |

The same as the smoke run's picture, now on trained weights: the pose is as good as the corners, and the edge polish makes the corners. OpenCV with the same polish matches the CNN. Flips are almost all on markers under 40 px (CNN 2.6%, OpenCV 9.5% there; none above 80 px).

### 13.5 One condition at a time (sweeps, clean scenes, about 300 markers per level)

| Condition | Level | OpenCV, frame rule off | CNN (v0) |
|---|---|---|---|
| Blur σ | 3 px / 4 px | 0.699 / 0.488 | 0.980 / 0.860 |
| Motion blur | 9 px / 15 px | 0.682 / 0.145 | 0.930 / 0.687 |
| Noise σ | 40 | 1.000 | 1.000 |
| Contrast | 60 / 30 | 1.000 / 0.916 | 0.980 / **0.886** |
| Occluder size / side | 0.1 / 0.2 / 0.3 | 0.463 / 0.097 / 0.010 | 0.937 / 0.770 / 0.488 |
| Tilt | 65 to 75° | 0.986 | 0.980 |
| Side | 12 to 16 px | 0.907 | 0.977 |
| Shadow edge strength | 0.7 / 0.85 | 0.184 / 0.030 | 0.943 / 0.662 |
| Shadow kind | edge / blinds / dapple | 0.532 / 0.593 / 0.592 | 0.953 / 0.803 / 0.916 |

- **The CNN wins clearly on blur, motion, cover, small size and shadow.**
- **OpenCV wins only at very low contrast (30)**, which is outside the training range (paper minus ink is at least 90 in training). The smoke run got 0.63 there, so training helped, but the range limit shows. Tilt beyond the training range (65 to 75°) is now fine (smoke run: 0.13).

### 13.6 Longer training (C20, `v0_long`, 60,000 steps from scratch)

| | Validation corner error, median / p95 | Ids read (validation) | `dev_hard` | `dev_shadow` |
|---|---|---|---|---|
| v0 (30k) | 0.207 / 0.89 px | 0.961 | 0.939 | 0.872 |
| v0_seed2 (30k) | 0.214 / 0.78 px | 0.974 | 0.938 | 0.867 |
| v0_long (60k) | **0.179 / 0.66 px** | 0.969 | 0.939 | **0.858** |

The network's own corners improved as predicted (about 0.18 px). The detector didn't: the polish redoes the corners (`dev_hard` median 0.11 → 0.10 px), `dev_hard` is unchanged, and `dev_shadow` fell 0.014 (16 gained, 42 lost; bigger than the 0.006 between the two 30k seeds). The likeliest reason is that longer training specialises further on scenes without thrown shadows. **30,000 steps stays.**

### 13.7 The noise floor

| Pair (same setup, seeds 1 and 2) | `dev_hard` | `dev_shadow` |
|---|---|---|
| v0 vs v0_seed2 (30k) | −0.001 (+4 / −6, p = 0.75) | −0.006 (+17 / −27, p = 0.17) |
| s_base vs s_base_seed2 (8k) | +0.002 (+9 / −6, p = 0.61) | **+0.011 (+39 / −20, p = 0.018)** |

**Changing only the seed gave a "significant" sign test.** The sign test across markers asks whether these two sets of weights differ, and they always do a little. It doesn't ask whether the *change* helps, because the training run itself is random. So a screening result counts only if it is clearly bigger than the seed-to-seed gap, about **0.011 on `dev_shadow` at 8k steps**, and it should be repeated with a second seed. `dev_hard` is much steadier (±0.002), and `dev_clean` sits at 1.000 for every run.

### 13.8 Screening runs (8,000 steps, one change each from `s_base`)

| Run | Change | `dev_hard` vs base | `dev_shadow` vs base | Verdict |
|---|---|---|---|---|
| s_base | | 0.935 | 0.861 | |
| s_base_seed2 | seed 2 | +0.002 | +0.011 | the noise |
| **s_c10_shadow** | thrown shadows in training, 30%, all three kinds | +0.003 | **+0.064** (+116 / −1) | **large gain** (but see the note below) |
| **s_c8_ranges** | ink 0 to 110, paper 140 to 255, tilt to 75° | 0.000 | **−0.053** (+17 / −112) | **large loss**, cause unknown yet |
| s_c9_size640 | 640 px crops, batch 16 | +0.001 | −0.002 | no effect |
| s_c33_ema | EMA 0.999 | +0.004 | +0.005 | within noise |
| s_c24_silu | SiLU | 0.000 | +0.012 | at the noise |
| s_c25_hardswish | Hardswish | +0.002 | +0.011 | at the noise |
| s_c28_repvgg | RepVGG blocks | +0.001 | +0.004 | within noise |
| s_c31_coord | coordinate attention | +0.001 | +0.008 | within noise |
| s_c29_inverted | inverted bottleneck | +0.004 | +0.015 | at the noise; cheaper |
| s_c30_convnext | ConvNeXt + GELU | +0.001 | +0.017 | at the noise; cheaper |

All runs: `dev_clean` 0.999 to 1.000; `dev_hard` median corner error 0.10 to 0.11 px. Full table with sign tests: `outputs/queue/compare_screens.md`.

- **Data changes are the only big effects,** in both directions. This matches the expectation written down before the runs (D80).
- **Note on `s_c10_shadow`:** it trained with all three shadow kinds, so blinds and dapple in `dev_shadow` were *not* unseen, unlike the plan (D74). The +0.064 measures "shadows it has seen". `s_c10_edge` (edge shadows only) in the second queue answers the unseen question.
- **`s_c8_ranges` hurt shadow**, the condition its changes don't target. A failure breakdown is queued.
- **No network part beats the noise yet.** Second seeds of SiLU, inverted and ConvNeXt are queued.

### 13.9 What the parts cost

| Network | Parameters | GFLOPs at 1280x720 |
|---|---|---|
| basic (v0), SiLU, Hardswish | 1.83 M | 18.4 |
| RepVGG, once merged | 1.83 M | 18.4 |
| coordinate attention | 1.86 M | 18.4 |
| inverted bottleneck | **1.03 M** | **13.8** |
| ConvNeXt | **1.03 M** | **13.9** |

`12_benchmark.py` printed 3.52 M for RepVGG because the merged network still held its unused training branches. Fixed on 27 Nov (the merge now drops them); outputs agree to 5e-7.

GPU times are not usable: every variant takes 4 to 6 ms at every input size, so the time is launch overhead, not computation. Only a Jetson (or at least a CPU) timing can rank the parts on speed. Depthwise convs (inverted, ConvNeXt) often run slower per GFLOP than plain convs, so fewer GFLOPs doesn't guarantee faster.

### 13.10 What the queue showed, in short

1. **The CNN detector beats OpenCV wherever the outline is damaged** (blur, cover, shadow, small size) **and ties it on clean images.** OpenCV is better only at very low contrast, outside our training range.
2. **Pose is a corner-polish story**, now confirmed on trained weights.
3. **What's left is reading** on `dev_hard` (all markers are found) and **finding plus reading under unseen shadows**, especially blinds.
4. **Data is the lever.** Thrown shadows in training: +0.064. Wider ranges: −0.053. Longer training: none. Network parts: within the noise so far.
5. **One seed is not enough** to judge changes under about 0.015 on `dev_shadow`.

### 13.11 Why the data changes did what they did (failure breakdowns, from q2, 27 Nov)

`dev_shadow`, share of markers, 8k-step runs unless marked:

| Run | Read | Not spotted | Weak peak | Wrong shape | Not read | Wrong id |
|---|---|---|---|---|---|---|
| s_base | 0.861 | 0.038 | 0.025 | 0.016 | 0.060 | 0.001 |
| s_c10_shadow | **0.925** | **0.000** | **0.000** | 0.001 | 0.074 | 0.001 |
| s_c8_ranges | 0.808 | 0.054 | 0.048 | 0.033 | 0.057 | 0 |
| v0 (30k) | 0.872 | 0.046 | 0.020 | 0.008 | 0.054 | 0.001 |
| v0_long (60k) | 0.858 | 0.053 | 0.026 | 0.009 | 0.054 | 0 |

Read by shadow kind:

| Run | Edge (629) | Dapple (574) | Blinds (595) | Blinds: not spotted / not read |
|---|---|---|---|---|
| s_base | 0.957 | 0.906 | 0.716 | 0.101 / 0.077 |
| s_c10_shadow | 0.960 | 0.943 | **0.871** | **0.000** / 0.126 |
| s_c8_ranges | 0.954 | 0.883 | **0.582** | **0.148** / 0.067 |
| v0 (30k) | 0.959 | 0.916 | 0.738 | 0.124 / 0.066 |
| v0_long (60k) | 0.960 | 0.913 | 0.696 | 0.151 / 0.064 |

`dev_hard` is the same for all of them: 0.935 to 0.939 read, everything found, 6.0 to 6.4% not read.

- **Shadow training removes every finding failure under shadow** (not spotted, weak peak, wrong shape: 0.079 → 0.001). What's left is reading: 7.4%, and 12.6% under blinds. So after shadow training, **the reader is the bottleneck under shadow as well as under cover**. That strengthens the case for C19.
- **The loss from wider ranges (C8) and from longer training (C20) is all under blinds, and all in finding.** Not spotted under blinds: 10.1% (s_base) → 14.8% (wider ranges); 12.4% (v0) → 15.1% (v0_long). Edge and dapple shadows hardly move. A likely reason, not yet tested: blinds lay many parallel dark-light edges across the marker, and a network trained on fainter markers (C8), or trained longer on a world without such patterns (C20), is more ready to treat them as part of the background. Shadow training removes the problem entirely, so neither result is worth chasing on its own.
- **Edge shadows leave 4% unread in every run,** whatever the training. That is a reader limit, not a network one.

