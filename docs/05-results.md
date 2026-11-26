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
- Spread between training runs with different seeds.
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

Waiting on the queue (`02-plan.md`, C.4): `dev` recall against OpenCV, the failure breakdown, pose, sweeps, the noise floor (`v0_seed2`), 12 screening runs and the 60,000-step run.

