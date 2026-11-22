# Project kickoff: ArUco theory, homographies, environment setup

*11/20/2026, 9:02:41 PM · 8 messages · summarized by Claude Opus 5.5*

## What we did
We framed the take-home task: a deep-learning ArUco (4x4_50) detector compared against OpenCV, with ~20 FPS on a Jetson Orin Nano as the target. We agreed a 30-day plan (3-5 h/day) and covered how OpenCV's ArUco pipeline works and where it fails. We then covered homographies and synthetic data. The first script was loaded as ghost text but not typed yet. The session ended while setting up the virtual environment and moving the project out of OneDrive.

## Files
- `notes/lessons/aruco-markers-and-opencv-detection.md`: marker structure, OpenCV's 6-step pipeline with default parameters, failure modes.
- `notes/lessons/data-homographies-and-synthetic-markers.md`: data sources, homography maths with a worked example, synthetic sample recipe, three traps.
- `scripts/01_homography_check.py`: ghost text only, ~75 lines, not typed yet. It renders marker ID 7, warps it with `getPerspectiveTransform`/`warpPerspective`, runs the detector with `CORNER_REFINE_SUBPIX`, and compares label corners with OpenCV's. It writes `outputs/01_homography_check.png`.

## Decisions
- **Predict 4 corners, not boxes.** Corners allow pose estimation and a direct comparison with OpenCV. Boxes are the fallback.
- **Compare at two levels.** Candidate level: CNN vs OpenCV accepted + `rejectedImgPoints`. Final level: CNN + decoding vs full OpenCV.
- **Data split.** Train on synthetic markers over COCO val2017 backgrounds. Test on held-out synthetic, public real sets, and the student's own photos later ("real test set v2").
- **Labels are the corners we chose, never OpenCV output.** OpenCV labels would be circular and would drop the markers it misses.
- **Schedule.**
  - Build evaluation before any model.
  - Change one thing per experiment.
  - Training freeze on day 24 (PC is sold 22 Dec).
  - Code must run on cuda/mps/cpu.
- **Teaching format:** concept → small code → see it work.
- **Environment.**
  - Venv named `BlackswanSpace`, Python 3.11/3.12.
  - Move the project to `C:\dev\BlackswanSpace` (OneDrive sync breaks venvs, datasets and checkpoints).
  - Back up with git + GitHub.
  - Install only `opencv-python`, not contrib.

## Concepts
- **OpenCV pipeline:** adaptive threshold (k = 3/13/23, C = 7) → contours → 4-sided convex polygon fit → unwarp → bit decoding. Decoding removes almost all false positives.
- **Broken border:** the contour fails the polygon fit, so the marker vanishes. It does not appear in `rejectedImgPoints`.
- **Small window on a large marker:** the border goes hollow and becomes a fragile thin outline. Cost depends on how many window sizes are used, not on k.
- **Homography:** a 3×3 matrix with 8 degrees of freedom. 4 corners determine it. Dividing by w creates perspective. Straight lines stay straight, but midpoints shift.
- **Half-pixel convention:** pixel centres sit at integer coordinates, so marker edges are at −0.5 and S−0.5.
- **Label error effects:** a 0.5 px offset barely changes IoU (≈0.95 on a 40 px marker) but adds ~0.7 px to corner error.

## Open questions
- Which dictionary does Shadow-ArUco (DeepArUco++) use? Check by running OpenCV 4x4_50 on it.
- Were the move and venv setup completed, and which OpenCV version was installed?
- The ghost text for script 01 may need reloading after the move.

## Next step
1. Finish the move to `C:\dev\BlackswanSpace`.
2. Create and activate the venv, run `pip install numpy opencv-python`, and confirm `cv2.__version__` ≥ 4.7.
3. Select the venv interpreter in VS Code.
4. Run `git init` and add a `.gitignore` covering `BlackswanSpace/`, `outputs/` and `data/`.
5. Type `scripts/01_homography_check.py` and run it. Expect the per-corner errors to be < 0.5 px.
6. Experiment: change `lo = quiet_px - 0.5` to `quiet_px` (and `hi` the same way) and compare the errors.
