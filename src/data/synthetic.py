import cv2
import numpy as np


def render_marker(dictionary, marker_id, size_px, quiet_px):
    marker = cv2.aruco.generateImageMarker(dictionary, marker_id, size_px)
    # white quiet zone so the black border stands out
    return cv2.copyMakeBorder(marker, quiet_px, quiet_px, quiet_px, quiet_px,
                              cv2.BORDER_CONSTANT, value=255)


def border_corners(size_px, quiet_px, half_pixel=0.5):
    # pixel centres are integers, so the outer edge sits half a pixel out
    lo = quiet_px - half_pixel
    hi = quiet_px + size_px - half_pixel
    return np.array([[lo, lo], [hi, lo], [hi, hi], [lo, hi]], dtype=np.float32)


def paste_warped(canvas, patch, H):
    h, w = canvas.shape
    warped = cv2.warpPerspective(patch, H, (w, h))
    mask = cv2.warpPerspective(np.full_like(patch, 255), H, (w, h))
    # soft alpha keeps the anti-aliased edge from the warp
    alpha = mask.astype(np.float32) / 255.0
    blended = alpha * warped + (1.0 - alpha) * canvas
    return np.round(blended).astype(np.uint8)