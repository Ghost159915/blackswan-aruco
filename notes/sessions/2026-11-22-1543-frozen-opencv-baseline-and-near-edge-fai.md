# Frozen OpenCV baseline and near-edge failure diagnosis

*11/22/2026, 3:43:04 PM · 25 messages · summarized by Claude Opus 5.5*

## What we did
Built `scripts/04_run_baseline.py` to run OpenCV ArUco on all 200 images of `data/synthetic_v1` and froze the baseline: precision 1.000, recall 0.963 ± 0.005 (1156/1200), median corner error 0.25 px, p95 0.64 px. We stratified recall by size, by edge distance in px, and by `edge_rel`. All 44 misses have `edge_rel < 0.5`, meaning the nearest corner is less than half a side from the frame. A padding experiment showed the frame is the cause, not tilt. Candidate-level scoring split the misses into 23 that never became candidates and 21 that failed decoding. Committed and pushed as `381ee1e`.

## Files
- `scripts/04_run_baseline.py`: loads `labels.json`, runs the detector, and calls `evaluate()`. `label_records` uses `match()` to compute per-label found, `side`, `edge` and `edge_rel`. `recall_by_bin` prints n, recall, SE and missed per bin. `save_miss_crops` writes enlarged crops of the misses to `outputs/misses/` (git-ignored). The defaults `PAD = 0` and `KEEP_REJECTED = False` reproduce the frozen baseline.
- `src/detectors/opencv_aruco.py`: added a `keep_rejected` constructor flag, off by default. Rejected quads are returned with `id=-1, score=0.0`. Removed the `if ids is None: return []` early exit.
- `notes/lessons/running-and-diagnosing-the-opencv-baseline.md`: lesson notes with 5 check questions.

## Decisions
- Baseline stays frozen. Diagnosis explains it, and any improvement becomes a new row. Tuning OpenCV on these 200 images would overfit the test set.
- Padding (100 px of grey 128) is not adopted as a fix yet, because the mechanism is not understood and real frame cut-offs can't be padded away.
- Pad sweep (0/5/10/25/50/100) was dropped as nice-to-know.
- v1 is kept untouched. The size bug gets fixed in a new `synthetic_v2`.
- Rejected quads get score 0 so real detections claim labels first in greedy `match`.
- Miss crops use `INTER_NEAREST`, `scale = 240 // side`, a 1-side margin, a +0.5 half-pixel shift, and dark blue for outside the image.

## Concepts
- **Stratified recall:** recall per bin of a label property, which shows where failures concentrate.
- **SE = sqrt(p(1−p)/n):** bins with small n have huge error bars.
- **Rule of three:** 0 misses in n means the true miss rate can be up to about 3/n.
- **Confounding:** near-edge markers were also small and tilted, so the padding test was used to isolate the edge.
- **Candidate vs final level:** separates the detection stage from the decoding stage.

## Open questions
- Why the frame breaks OpenCV. The effect scales with marker size, and it is not `minDistanceToBorder`.
- Perimeter ratio 0.992: is it a small constant inward shrink?
- Size-sampling bug: `find_free_spot` redraws size on collision, giving 612/381/207 markers instead of about 360/360/480.
- Parked: does changing `max_jitter` with the same seed give the same dataset? What could serve as an OpenCV confidence score?

## Next step
Fix `find_free_spot` in `src/data/synthetic.py` so a collision redraws only the position and keeps the size. Generate `data/synthetic_v2/` and check that the size split is about 30/30/40%. Then start our own detector and compare it with the baseline, overall and in the `edge_rel < 0.5` bins.
