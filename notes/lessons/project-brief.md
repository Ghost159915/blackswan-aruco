# Project brief

## Official brief (verbatim)

> Implement a deep-learning-based detector for ArUco markers. Analyze its performance and compare it with the detection algorithms implemented in OpenCV. Feel free to focus only on the initial detection phase. Marker ID recognition and subpixel corner refinement are optional. The task is intentionally underspecified and open-ended. If you need more guidance or clarification, feel free to message me.
>
> Additional comments:
> - ArUco dictionary: 4x4_50.
> - Expected output: a git repository and a discussion of the execution and results.
> - Compute resources: imagine that the final algorithm needs to run on an edge device, e.g. a Jetson Orin Nano, at ~20 FPS (no need to prepare it for deployment in this task).
> - We care more about methodology and analysis than about beating the existing algorithms.
> - The choices of data, model, metrics, and evaluation conditions are yours.

## What the brief requires vs leaves open

| | Required | Optional / our choice |
|---|---|---|
| Detector | deep-learning based | architecture, input size |
| Scope | initial detection phase | ID decoding, subpixel refinement |
| Comparison | against OpenCV's ArUco detection | which OpenCV configs, which conditions |
| Dictionary | 4x4_50 | |
| Compute | must be plausible for ~20 FPS on Jetson Orin Nano | no deployment needed |
| Deliverable | git repo + discussion of execution and results | report format |
| Emphasis | methodology and analysis | beating OpenCV is **not** the goal |

The brief explicitly allows the candidate-level comparison: our model's corners against OpenCV's candidates (accepted + `rejectedImgPoints`), before decoding.

## Our decisions so far

- **Output:** 4 ordered corners per marker, not boxes. Corners allow pose estimation and a direct comparison with OpenCV.
- **Two comparison levels:**
  - candidate level: CNN vs OpenCV accepted + rejected quads
  - final level: CNN + decoding vs full OpenCV, if time allows
- **Labels:** always the corners we generated, never OpenCV output. Using OpenCV output would make the comparison circular.
- **Data:**
  - train on synthetic markers pasted onto COCO val2017 backgrounds
  - test on held-out synthetic data, public real datasets, and our own photos later
- **Metrics:**
  - precision, recall with standard error $\sqrt{p(1-p)/n}$
  - corner error in px (median, p95)
  - recall stratified by marker size and distance to the image edge
  - FPS / model size for the edge budget
- **Method:**
  - build evaluation before any model
  - freeze baselines
  - change one thing per experiment, with a prediction before and a comparison after
  - don't tune on the test set

## Constraints

- Code must run on cuda / mps / cpu.
- 30-day plan, 3–5 h/day. Training freeze on day 24, because the PC is sold on 22 Dec.

## Results so far

| Run | Data | Precision | Recall | Median corner err | p95 corner err |
|---|---|---|---|---|---|
| OpenCV default + subpix (frozen, `381ee1e`) | synthetic_v1 (200 img, 1200 markers) | 1.000 | 0.963 ± 0.005 | 0.25 px | 0.64 px |

Finding:
- All 44 OpenCV misses lie near the image frame ($\text{edge\_rel} < 0.5$).
- Padding the image recovers them, so the frame is the cause.
- Of the 44 misses, 23 never became candidates and 21 failed decoding.

## Open items for the discussion

- "Detection algorithms" is plural: compare against more than one OpenCV config, e.g. corner refinement modes or ArUco3 detection, not just the default.
- Explain why the image frame breaks OpenCV.
- Sim-to-real gap: clean synthetic results are a best case, so the real test sets matter for the conclusions.
- Speed: measure the model's FPS / FLOPs and argue whether ~20 FPS on Orin Nano is plausible.
