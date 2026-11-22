# Evaluating a marker detector

## 1. Three separate questions
For each image: a set of **labels** (4 corners + ID) and a set of **predictions** (4 corners + ID, and for the CNN a confidence score). Keep three questions separate:

1. Did it find the markers? → **recall**
2. Did it invent markers? → **precision**
3. How accurate are the corners of the ones it found? → **corner error**

Merging them into one number hides the difference between "finds everything sloppily" and "finds half perfectly", which matters a lot for pose.

Another way to see it: evaluation grades a **classification** job (precision/recall) and a **regression** job (corner error). Matching is the bookkeeping that decides which predictions get graded on which job.

## 2. Matching (one-to-one)
- **Match test (loose):** centre distance $< 0.5 \times$ marker side (side of the *label*, so a huge prediction can't widen its own gate). It only asks "same marker?". Accuracy is measured separately.
- **Greedy:** predictions sorted by confidence; each takes the nearest unmatched label. Markers rarely overlap, so greedy ≈ optimal matching.
- **Duplicates:** two predictions on one marker → 1 TP + 1 FP (the label can only be claimed once).

$$\text{precision} = \frac{TP}{TP+FP}, \qquad \text{recall} = \frac{TP}{TP+FN}$$

### Why loose matching
With strict matching (e.g. corners within 1 px), a detection 3 px off would:
1. count as FP **and** FN (one sloppy detection hurts both precision and recall);
2. never enter the corner-error stats, so the reported accuracy only includes the good detections (**survivorship bias**).

Loose matching keeps recall honest *and* puts the 3 px into the 95th-percentile error.

## 3. Two levels
- **Candidate level:** position only (did it find marker-shaped things?).
- **Final level:** position **and** correct ID. A wrong ID = 1 FP + 1 FN.

### Worked example
5 labels (A-E). Predictions: p1 on A (ID ok), p2 on B (ID ok), p3 on C (**wrong ID**), p4 on background. D, E missed.

| level | TP | FP | FN | precision | recall |
|---|---|---|---|---|---|
| candidate | 3 | 1 | 2 | 0.75 | 0.60 |
| final | 2 | 2 | 3 | 0.50 | 0.40 |

The gap between levels shows what decoding loses.

## 4. Corner error, not IoU
IoU saturates:
- 40 px marker, 1 px shift: $\frac{39\cdot40}{1600+1600-1560} = \frac{1560}{1640} = 0.95$
- 200 px marker, 4 px shift: $\frac{196\cdot200}{80000-39200} = \frac{39200}{40800} = 0.96$

The second error is 4× bigger in pixels but scores *higher*. So for matched pairs report:

$$e = \frac{1}{4}\sum_{k=1}^{4}\lVert \mathbf{p}_k - \mathbf{g}_k \rVert, \qquad e_{\text{norm}} = \frac{e}{\text{side}}$$

- **median** and **95th percentile** (the mean is dragged by outliers)
- **mean signed offset** $\bar{\mathbf{d}}$ → catches shifts (opposite arrows cancel, so blind to shrinks)
- **perimeter ratio** pred / label → catches shrink (<1) or grow (>1)

### Corner order ambiguity
Before decoding, a square border is the same under 90° rotation, so the start corner is unknown. At candidate level use
$$e = \min_{r\in\{0,1,2,3\}} \frac{1}{4}\sum_{k}\lVert \mathbf{p}_{(k+r)\bmod 4} - \mathbf{g}_k\rVert$$
At final level the decoded ID fixes the order, so there is no min. Example: a perfect 100 px square listed from TR has naive error 100 px, aligned error 0 px.

## 5. Scored vs unscored detectors
- CNN: confidence threshold → a **precision-recall curve**.
- OpenCV: no score → a **single point**.
- Compare by plotting both; for tables, fix the CNN at an operating point (e.g. precision matched to OpenCV) and compare recall.

## 6. Weak spots
- Loose matching hides gross corner failures from P/R, so the 95th-percentile corner error is mandatory.
- Real-photo labels are hand-clicked (~0.5-1 px noise), so sub-pixel claims only hold on synthetic data.
- Overall averages hide conditions: also plot recall vs blur, marker size, lighting.

## 7. How it's built
**Shared format** for every detector (OpenCV, CNN) and for labels: a dict per marker
`{"corners": (4, 2) float array, clockwise from TL, "id": int (-1 = not decoded), "score": float}` (OpenCV gets score 1.0).

`src/evaluation/metrics.py`:
| function | job |
|---|---|
| `as_corners` | force float64, shape (4, 2); fail loudly otherwise (avoids silent broadcasting bugs) |
| `corner_error`, `align_start_corner` | mean corner distance; try all 4 `np.roll` start corners |
| `signed_offset`, `perimeter_ratio` | shift and shrink pattern checks |
| `nearest_free_label`, `match` | greedy, loose, one-to-one; `check_id=True` for final level |
| `evaluate(images, level)` | counts **pooled over all images** then divided once (an image with 1 marker shouldn't weigh as much as one with 20); returns `nan` when undefined (e.g. precision with no predictions) |

`scripts/02_test_metrics.py`: hand-worked cases with known answers, **13/13 pass**:

| test | expected |
|---|---|
| 45 found of 50, 5 fake | precision 0.9, recall 0.9 |
| perfect square listed from TR | candidate 0 px, final 100 px |
| two predictions on one marker | TP 1, FP 1, FN 0 |
| right place, wrong ID | candidate TP; final FP + FN |
| shift (+0.5, +0.5) | offset (0.5, 0.5), ratio 1, error 0.707 |
| shrink 0.3 px inwards | offset (0, 0), ratio 0.994 |
| no predictions | precision nan, recall 0 |

Rule: test the scorer before trusting any score it produces.

## 8. Check questions
1. A detector finds 45 of 50 markers and outputs 5 false ones. Precision and recall? *(0.90, 0.90: FN = 5 missed, FP = 5 fake)*
2. A CNN outputs perfect corners but starting from TR instead of TL. What would naive corner error be on a 100 px marker, and how does the candidate-level metric fix it?
3. Why is matching deliberately loose?
4. Why pool TP/FP/FN over all images instead of averaging per-image precision?
