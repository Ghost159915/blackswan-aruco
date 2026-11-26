import cv2
import numpy as np

TILE = 256  # px height of each panel, keeps the picture small for tensorboard
GREEN, RED, YELLOW, GREY = (0, 200, 0), (0, 0, 230), (0, 210, 255), (150, 150, 150)  # bgr


def heat_overlay(image, heat, colour):
    # heat is (h/4, w/4) in 0..1, blow it up to image size and tint a dimmed copy
    big = cv2.resize(heat, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    base = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR).astype(np.float32) * 0.45
    tint = big[..., None] * np.array(colour, dtype=np.float32)
    return np.clip(base + tint, 0, 255).astype(np.uint8)


def draw_markers(image, markers, labels):
    vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for label in labels:
        cv2.polylines(vis, [np.round(label["corners"]).astype(np.int32)], True, GREY, 1, cv2.LINE_AA)
    true_ids = {label["id"] for label in labels}
    for marker in markers:
        if marker["id"] < 0:
            colour = YELLOW  # found but not read
        elif marker["id"] in true_ids:
            colour = GREEN
        else:
            colour = RED  # read as a marker that isn't in the picture
        corners = np.round(marker["corners"]).astype(np.int32)
        cv2.polylines(vis, [corners], True, colour, 2, cv2.LINE_AA)
        # small dot on the corner the reader says is the top-left
        cv2.circle(vis, tuple(int(v) for v in corners[0]), 3, colour, -1, cv2.LINE_AA)
    return vis


def to_tile(picture):
    scale = TILE / picture.shape[0]
    return cv2.resize(picture, (int(round(picture.shape[1] * scale)), TILE), interpolation=cv2.INTER_AREA)


def preview(detector, scenes):
    # one row per scene: detections | centre heatmap | corner heatmap, returned as bgr
    rows = []
    for image, labels in scenes:
        centre, corner, _, _ = detector.heads(image)
        markers = detector.detect(image)
        panels = [draw_markers(image, markers, labels), heat_overlay(image, centre, GREEN),
                  heat_overlay(image, corner, (255, 120, 0))]
        rows.append(np.hstack([to_tile(p) for p in panels]))
    return np.vstack(rows)
