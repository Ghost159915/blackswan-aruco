from pathlib import Path

import cv2
import numpy as np

MARKER_ID = 7
MARKER_PX = 200
QUIET_PX = 40
CANVAS_W, CANVAS_H = 640, 480
HALF_PIXEL = 0.5  # set to 0.0 to see what ignoring the convention costs
OUT_PATH = Path("outputs/01_homography_check.png")


def render_marker(dictionary, marker_id, size_px, quiet_px):
    marker = cv2.aruco.generateImageMarker(dictionary, marker_id, size_px)
    # white quiet zone so the black border stands out
    return cv2.copyMakeBorder(marker, quiet_px, quiet_px, quiet_px, quiet_px,
                              cv2.BORDER_CONSTANT, value=255)


def border_corners(size_px, quiet_px):
    # pixel centres are integers, so the outer edge sits half a pixel out
    lo = quiet_px - HALF_PIXEL
    hi = quiet_px + size_px - HALF_PIXEL
    return np.array([[lo, lo], [hi, lo], [hi, hi], [lo, hi]], dtype=np.float32)


def paste_warped(canvas, patch, H):
    h, w = canvas.shape
    warped = cv2.warpPerspective(patch, H, (w, h))
    mask = cv2.warpPerspective(np.full_like(patch, 255), H, (w, h))
    # soft alpha keeps the anti-aliased edge from the warp
    alpha = mask.astype(np.float32) / 255.0
    blended = alpha * warped + (1.0 - alpha) * canvas
    return np.round(blended).astype(np.uint8)


def main():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    patch = render_marker(dictionary, MARKER_ID, MARKER_PX, QUIET_PX)

    src = border_corners(MARKER_PX, QUIET_PX)
    # TL, TR, BR, BL clockwise in the image; this is the ground truth
    label = np.array([[220, 140], [430, 170], [410, 360], [200, 330]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, label)

    canvas = np.full((CANVAS_H, CANVAS_W), 128, dtype=np.uint8)
    image = paste_warped(canvas, patch, H)

    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    corners, ids, rejected = detector.detectMarkers(image)

    if ids is None or MARKER_ID not in ids.flatten():
        print(f"marker {MARKER_ID} not found, {len(rejected)} rejected candidates")
        return

    idx = list(ids.flatten()).index(MARKER_ID)
    found = corners[idx].reshape(4, 2)  # (1, 4, 2) -> (4, 2)
    errors = np.linalg.norm(found - label, axis=1)
    for name, lab, det, err in zip(["TL", "TR", "BR", "BL"], label, found, errors):
        print(f"{name}  label {lab}  opencv {det.round(2)}  error {err:.2f} px")
    print(f"mean corner error: {errors.mean():.2f} px")

    vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    cv2.aruco.drawDetectedMarkers(vis, corners, ids)
    for x, y in label:
        cv2.circle(vis, (int(round(x)), int(round(y))), 6, (0, 0, 255), 1)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT_PATH), vis)
    print(f"saved {OUT_PATH}")


if __name__ == "__main__":
    main()