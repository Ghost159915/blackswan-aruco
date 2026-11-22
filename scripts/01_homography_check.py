import sys
from pathlib import Path

import cv2
import numpy as np

# running from scripts/ hides the project root, so add it for "src" imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.synthetic import border_corners, paste_warped, render_marker

MARKER_ID = 7
MARKER_PX = 200
QUIET_PX = 40
CANVAS_W, CANVAS_H = 640, 480
HALF_PIXEL = 0.5  # set to 0.0 to see what ignoring the convention costs
OUT_PATH = Path("outputs/01_homography_check.png")

def main():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    patch = render_marker(dictionary, MARKER_ID, MARKER_PX, QUIET_PX)

    src = border_corners(MARKER_PX, QUIET_PX, HALF_PIXEL)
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