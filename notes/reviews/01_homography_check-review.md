# Review: scripts/01_homography_check.py

11/22/2026, 11:55:44 AM · explained by Claude Opus 5.5

## Typing

| Time | Speed | Accuracy | Slips | Hints | Lines |
|---|---|---|---|---|---|
| 20m 24s | 25 WPM | 86% | 119 | 0 | 57 |

**Where you slipped**

| Line | You typed | Expected | Type |
|---|---|---|---|
| 1 | `i` | `om pathlib import Path` | Names & spelling |
| 1 | `r` | `thlib import Path` | Names & spelling |
| 4 | `y` | `t numpy as np` | Names & spelling |
| 6 | `)` | `_ID = 7` | Brackets |
| 6 | `8` | `7` | Numbers |
| 7 | `+` | `_PX = 200` | Names & spelling |
| 7 | ` ` | `PX = 200` | Indentation |
| 8 | `I` | `UIET_PX = 40` | Names & spelling |
| 9 | `O` | `ANVAS_W, CANVAS_H = 640, 480` | Names & spelling |
| 9 | `c` | `CANVAS_H = 640, 480` | Names & spelling |
| 9 | `W` | `VAS_H = 640, 480` | Names & spelling |
| 9 | `)` | `_H = 640, 480` | Brackets |
| 10 | `p` | `Path("outputs/01_homography_check.png")` | Names & spelling |
| 10 | `p")` | `tputs/01_homography_check.png")` | Names & spelling |
| 10 | `j")` | `homography_check.png")` | Names & spelling |

**Where you slowed down**

- Line 43 (+35s): `label = np.array([[220, 140], [430, 170], [410, 360], [200, 330]], dtype=np.float32)`
- Line 44 (+28s): `H = cv2.getPerspectiveTransform(src, label)`
- Line 1 (+12s): `from pathlib import Path`

## What this code does
This script checks the labelling idea before you build anything on top of it. It renders ArUco marker 7 with a white quiet zone, warps it onto a grey canvas with a homography you chose, then runs OpenCV's detector on the result. It prints how far OpenCV's four corners are from the corners you asked for. If the half-pixel convention is right, every error should be under 0.5 px. That would show that "labels come from the corners we chose" gives labels OpenCV itself agrees with.

## How it fits together
This is step one of the synthetic-data pipeline from last session. Later, the dataset generator will do exactly what `main()` does: pick 4 destination corners, compute `H`, warp a marker onto a background, and save those corners as the label. The only differences are random corners and COCO backgrounds instead of flat grey. If this script shows a systematic offset, every training label you generate later carries that offset too. Your network would then learn to be wrong by a fixed amount, and the comparison against OpenCV would be unfair.

Next step: run it, report the per-corner errors, then make the `lo = quiet_px` / `hi = quiet_px + size_px` change and watch the error grow. Also still outstanding: your `cv2.__version__`. You need 4.7 or newer, because `generateImageMarker`, `DetectorParameters()` and `ArucoDetector` are the new API.

## Walkthrough
**Lines 1-10** Imports and constants. `MARKER_PX = 200` is the marker itself, including its black border. `QUIET_PX = 40` is white padding on each side, so the patch ends up 280×280. `CANVAS_W, CANVAS_H` are written width-first because that's how you think about screens. NumPy, though, will want `(H, W)`, as you'll see on line 46. `Path` gives you `.parent.mkdir(...)` later without any string fiddling.

**Lines 13-17** `generateImageMarker(dictionary, id, sidePixels)` returns a square uint8 image of the marker. `copyMakeBorder(src, top, bottom, left, right, borderType, value=)` pads it with constant white (255). The quiet zone matters because the detector finds the marker by its black border contrasting with what's around it. Without white padding, the border would sit directly against the grey canvas.

**Lines 20-24** This block is the core idea of the script. OpenCV's convention is that pixel `(i, j)` has its centre at integer coordinates `(i, j)`. Each pixel covers the area from `i-0.5` to `i+0.5`. The first black pixel is at index `quiet_px`, so its outer edge is at `quiet_px - 0.5`. The last black pixel is at `quiet_px + size_px - 1`, so its outer edge is at `quiet_px + size_px - 0.5`. The corners are listed TL, TR, BR, BL, which is clockwise in image coordinates (y points down). That is the same order ArUco reports corners in. The array is `float32` because `getPerspectiveTransform` refuses anything else.

**Lines 27-34** `warpPerspective(src, M, dsize)` takes `dsize` as `(width, height)`. That's why `(w, h)` is flipped from `canvas.shape`, which is `(rows, cols)`. Warping an all-255 image with the same `H` gives a coverage mask. Bilinear interpolation makes its edge fractional, so `alpha` is a soft 0-1 value. Line 33 is standard alpha compositing: `out = α·fg + (1-α)·bg`. You round back to uint8 at the end, because a plain cast would truncate.

One subtle point to remember for the real generator. `warped` is also interpolated against a black (0) outside, so edge pixels get dimmed twice. Here that only touches the outer edge of the quiet zone, 40 px from the marker, so it doesn't matter. On real backgrounds you'd want to fix it, for example with `borderMode=cv2.BORDER_REPLICATE` on the patch warp.

**Lines 37-44** Line 41 gives the source corners in patch coordinates. Line 43 gives the destination corners in canvas coordinates, and these are the ground truth. They're arbitrary, but they form a convex, sensibly ordered quad. `getPerspectiveTransform(src, dst)` solves the 8-DOF homography that maps src→dst exactly. Four point pairs give 8 equations, which is precisely enough. Because `warpPerspective` uses the same pixel-centre convention, the border's outer corners land exactly on `label`.

**Lines 46-52** The canvas is created as `(CANVAS_H, CANVAS_W)`, rows first. `CORNER_REFINE_SUBPIX` turns on `cornerSubPix` refinement. The default is no refinement, which gives corners from the polygon fit that are only good to about a pixel. `detectMarkers` returns three things:
- `corners`: a tuple of `(1, 4, 2)` float32 arrays.
- `ids`: an `(N, 1)` int array, or `None` if nothing was found.
- `rejected`: quads that failed decoding.

**Lines 54-63** The `None` check has to come first, because `ids.flatten()` would crash on `None`. `.index` finds which detection is marker 7. `reshape(4, 2)` drops the leading 1. `np.linalg.norm(..., axis=1)` gives the Euclidean distance per row, so you get one error per corner. This line only makes sense because `found` and `label` use the same TL/TR/BR/BL order.

**Lines 65-75** These lines save a visual check. The image is converted to BGR so colour can be drawn on it. `drawDetectedMarkers` outlines OpenCV's detection. The red circles show your labels; red is `(0, 0, 255)` because OpenCV is BGR. `cv2.circle` needs integer coordinates. `mkdir(parents=True, exist_ok=True)` makes `outputs/` if it's missing. `imwrite` gets `str(OUT_PATH)` to be safe across OpenCV versions.

## Your typing
- **Lines 1-10 (most of the 119 slips):** These were mostly keyboard mechanics, not concepts.
  - `)` for `_` on lines 6 and 9 means Shift landed on the 0 key instead of the minus key. `8` for `7` is a neighbouring key.
  - The `i`/`y` slips on lines 1 and 4 look like your fingers heading for `import` before `from …` or `numpy`.
  - One thing on line 10 is worth fixing on purpose: you started `p`
