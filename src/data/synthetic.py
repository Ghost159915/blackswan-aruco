import cv2
import numpy as np

CELLS = 6  # 4x4 bits plus a 1-cell black border on each side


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


def sample_side(rng, min_px, max_px):
    # log-uniform so every doubling of size gets the same share
    return float(np.exp(rng.uniform(np.log(min_px), np.log(max_px))))


def random_corners(rng, side, canvas_w, canvas_h, max_jitter=0.15):
    half = side / 2
    square = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    angle = rng.uniform(-np.pi, np.pi)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    # moving each corner on its own = a perspective tilt
    jitter = rng.uniform(-max_jitter, max_jitter, size=(4, 2)) * side
    # a full side of margin keeps the tilted marker on the canvas
    centre = rng.uniform([side, side], [canvas_w - side, canvas_h - side])
    return square @ rotation.T + jitter + centre


def footprint_radius(corners):
    centre = corners.mean(axis=0)
    # quiet zone makes it 8 cells across instead of 6
    return np.linalg.norm(corners - centre, axis=1).max() * (CELLS + 2) / CELLS


def overlaps(corners, placed):
    centre, radius = corners.mean(axis=0), footprint_radius(corners)
    for other in placed:
        gap = np.linalg.norm(centre - other.mean(axis=0))
        if gap < radius + footprint_radius(other):
            return True
    return False


def find_free_spot(rng, side, placed, canvas_w, canvas_h, max_tries=50):
    for _ in range(max_tries):
        corners = random_corners(rng, side, canvas_w, canvas_h)
        if not overlaps(corners, placed):
            return corners
    return None


def make_image(rng, dictionary, n_markers, canvas_w=640, canvas_h=480, min_px=20, max_px=200):
    image = np.full((canvas_h, canvas_w), 128, dtype=np.uint8)
    labels = []
    ids = rng.choice(50, size=n_markers, replace=False)
    # biggest first, they are the hardest to fit
    sides = sorted((sample_side(rng, min_px, max_px) for _ in range(n_markers)), reverse=True)
    for marker_id, side in zip(ids, sides):
        corners = find_free_spot(rng, side, [l["corners"] for l in labels], canvas_w, canvas_h)
        if corners is None:
            continue  # canvas is full, skip this marker
        # render near the final size so the warp barely resamples
        size_px = CELLS * max(2, int(np.ceil(side / CELLS)))
        quiet_px = size_px // CELLS
        patch = render_marker(dictionary, int(marker_id), size_px, quiet_px)
        H = cv2.getPerspectiveTransform(border_corners(size_px, quiet_px), corners.astype(np.float32))
        image = paste_warped(image, patch, H)
        labels.append({"corners": corners, "id": int(marker_id)})
    return image, labels


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    image, labels = make_image(rng, dictionary, n_markers=6)
    vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for label in labels:
        pts = label["corners"].round().astype(np.int32)
        cv2.polylines(vis, [pts], True, (0, 255, 0), 1)
        # red dot on the marker's own TL to check corner order
        cv2.circle(vis, (int(pts[0][0]), int(pts[0][1])), 4, (0, 0, 255), -1)
    cv2.imwrite("outputs/synthetic_preview.png", vis)
    print(f"placed {len(labels)} of 6 markers")