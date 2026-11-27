import cv2
import numpy as np

STRIDE = 4  # one output cell covers 4x4 input pixels
QUAD_UNIT = 16.0  # the network predicts corner steps in units of 16 cells


def to_input(image):
    # grey 127.5 becomes 0, the same value the conv layers pad with at the frame
    return (image.astype(np.float32) - 127.5) / 64.0


def to_grid(points):
    # pixel centres are integers in both spaces, so the half pixel has to move with the scale
    return (np.asarray(points, dtype=np.float64) + 0.5) / STRIDE - 0.5


def to_image(points):
    return (np.asarray(points, dtype=np.float64) + 0.5) * STRIDE - 0.5


def splat(heat, cx, cy, sigma):
    # paint a gaussian bump that is exactly 1 at the cell, keeping the max where bumps overlap
    h, w = heat.shape
    radius = int(np.ceil(3 * sigma))
    x0, x1 = max(cx - radius, 0), min(cx + radius + 1, w)
    y0, y1 = max(cy - radius, 0), min(cy + radius + 1, h)
    if x0 >= x1 or y0 >= y1:
        return
    ys, xs = np.mgrid[y0:y1, x0:x1]
    bump = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma ** 2))
    heat[y0:y1, x0:x1] = np.maximum(heat[y0:y1, x0:x1], bump)


def neighbourhood(cx, cy, h, w, reach):
    for y in range(max(cy - reach, 0), min(cy + reach + 1, h)):
        for x in range(max(cx - reach, 0), min(cx + reach + 1, w)):
            yield x, y


def encode(labels, ignored, height, width):
    h, w = height // STRIDE, width // STRIDE
    target = {
        "centre": np.zeros((1, h, w), dtype=np.float32),  # bright spot at each marker centre
        "corner": np.zeros((1, h, w), dtype=np.float32),  # bright spot at each marker corner
        "quad": np.zeros((8, h, w), dtype=np.float32),  # steps from a centre cell to the 4 corners
        "quad_weight": np.zeros((1, h, w), dtype=np.float32),  # 1 / side where quad is defined
        "sub": np.zeros((2, h, w), dtype=np.float32),  # step from a corner cell to the exact corner
        "sub_mask": np.zeros((1, h, w), dtype=np.float32),
        "ignore": np.zeros((1, h, w), dtype=np.float32),  # no heatmap loss here
    }
    nearest = np.full((h, w), np.inf)  # squared distance from each cell to the corner its sub step points at
    for record in ignored:
        # blank out the whole footprint, with room for the quiet zone
        quad = to_grid(record["corners"])
        grown = quad.mean(axis=0) + (quad - quad.mean(axis=0)) * 1.5
        cv2.fillConvexPoly(target["ignore"][0], np.round(grown).astype(np.int32), 1.0)
    for record in labels:
        quad = to_grid(record["corners"])  # (4, 2) in cells
        side = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1).mean()
        centre = quad.mean(axis=0)
        cx, cy = int(round(centre[0])), int(round(centre[1]))
        if not (0 <= cx < w and 0 <= cy < h):
            continue
        splat(target["centre"][0], cx, cy, max(0.7, 0.05 * side))
        # the cells next to the centre learn the same corners, so a peak one cell off still works
        for x, y in neighbourhood(cx, cy, h, w, 1 if side >= 4 else 0):
            target["quad"][:, y, x] = ((quad - [x, y]) / QUAD_UNIT).reshape(8)
            target["quad_weight"][0, y, x] = 1.0 / side
        for px, py in quad:
            kx, ky = int(round(px)), int(round(py))
            if not (0 <= kx < w and 0 <= ky < h):
                continue
            splat(target["corner"][0], kx, ky, max(0.6, 0.02 * side))
            for x, y in neighbourhood(kx, ky, h, w, 1):
                # a cell between two close corners learns the step to the nearer one, whatever order they come in
                distance = (px - x) ** 2 + (py - y) ** 2
                if distance < nearest[y, x]:
                    nearest[y, x] = distance
                    target["sub"][:, y, x] = [px - x, py - y]
                    target["sub_mask"][0, y, x] = 1.0
    return target
