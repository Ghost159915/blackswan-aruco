import cv2
import numpy as np

from src.data.scene import CLEAN, CELLS, camera, light, make_background, marker_patch, paste, sample_side

# a camera like a phone's main lens at 1280x720: about 65 degrees across
FOCAL_PX = 1000.0
MARKER_M = 0.05  # printed marker side, 5 cm; pose errors are reported in % of distance, so this is arbitrary


def camera_matrix(h, w, focal=FOCAL_PX):
    return np.array([[focal, 0, (w - 1) / 2], [0, focal, (h - 1) / 2], [0, 0, 1]], dtype=np.float64)


def object_points(size=MARKER_M):
    # opencv's order for SOLVEPNP_IPPE_SQUARE: tl, tr, br, bl with y up and z out of the marker
    half = size / 2
    return np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]], dtype=np.float64)


def random_rotation(rng, max_tilt, min_tilt=0.0):
    # start facing the camera (marker y up = image up, marker z towards the camera), then spin and tilt
    facing = np.diag([1.0, -1.0, -1.0])
    spin = cv2.Rodrigues(np.array([0.0, 0.0, rng.uniform(-np.pi, np.pi)]))[0]
    tilt = np.radians(rng.uniform(min_tilt, max_tilt))
    axis = rng.uniform(0, 2 * np.pi)
    lean = cv2.Rodrigues(np.array([np.cos(axis), np.sin(axis), 0.0]) * tilt)[0]
    return facing @ lean @ spin, float(np.degrees(tilt))


def make_pose_scene(rng, dictionary, h, w, cfg=CLEAN, n_markers=(1, 4), side=(20.0, 200.0), max_tilt=65.0,
                    backgrounds=None, max_tries=50):
    K = camera_matrix(h, w)
    canvas = make_background(rng, backgrounds, h, w)
    labels, placed = [], []
    ids = rng.choice(50, size=int(rng.integers(n_markers[0], n_markers[1] + 1)), replace=False)
    for marker_id in ids:
        for _ in range(max_tries):
            rotation, tilt = random_rotation(rng, max_tilt)
            # pick the size it should look and where it should appear, then work out how far away that is
            side_px = sample_side(rng, *side)
            depth = K[0, 0] * MARKER_M / side_px
            pixel = rng.uniform([0.1 * w, 0.1 * h], [0.9 * w, 0.9 * h])
            translation = depth * np.linalg.solve(K, np.array([pixel[0], pixel[1], 1.0]))
            rvec = cv2.Rodrigues(rotation)[0]
            corners = cv2.projectPoints(object_points(), rvec, translation, K, None)[0].reshape(4, 2)
            centre = corners.mean(axis=0)
            reach = np.linalg.norm(corners - centre, axis=1).max() * (CELLS + 2) / CELLS
            inside = (corners.min(axis=0) > reach * 0.2).all() and (corners.max(axis=0) < [w - reach * 0.2, h - reach * 0.2]).all()
            free = all(np.linalg.norm(centre - c) >= reach + r for c, r in placed)
            if inside and free:
                break
        else:
            continue  # canvas is full, skip this marker
        placed.append((centre, reach))
        edges = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
        cell_px = max(2, int(np.ceil(edges.max() / CELLS)))
        patch, source = marker_patch(dictionary, int(marker_id), cell_px, 1.0, 0.0, 255.0)
        paste(canvas, patch, source, corners)
        labels.append({"corners": corners, "id": int(marker_id), "rvec": rvec.ravel(), "tvec": translation,
                       "tilt": tilt, "distance_m": float(np.linalg.norm(translation))})
    light(rng, canvas, cfg)
    return camera(rng, canvas, cfg), labels, K
