import cv2
import numpy as np


def side_of(corners):
    return float(np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1).mean())


def polish_subpix(image, corners):
    # the sub-pixel polish opencv uses, with a window that fits inside one cell
    side = side_of(corners)
    win = int(np.clip(round(0.3 * side / 6), 1, 5))
    h, w = image.shape
    # cornerSubPix refuses a starting point outside the image
    points = np.clip(corners, [0, 0], [w - 1, h - 1]).astype(np.float32).reshape(-1, 1, 2)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    polished = cv2.cornerSubPix(image, points, (win, win), (-1, -1), criteria).reshape(4, 2).astype(np.float64)
    return keep_close(polished, corners, max(1.5, 0.08 * side))


def polish_edges(image, corners, rounds=2):
    # use the whole border, not just the corner: find each side's edge, fit a line, cross the lines
    start = np.asarray(corners, dtype=np.float64)
    corners = start.copy()
    side = side_of(corners)
    # how far to look either side of the guessed edge; must stay inside the border and the quiet zone
    reach = float(np.clip(0.6 * side / 6, 2.0, 6.0))
    steps = np.arange(-reach, reach + 0.25, 0.5)
    for _ in range(rounds):
        lines = []
        for k in range(4):
            p0, p1 = corners[k], corners[(k + 1) % 4]
            along = p1 - p0
            length = np.linalg.norm(along)
            direction = along / max(length, 1e-6)
            # corners go clockwise, so this points away from the marker
            outward = np.array([direction[1], -direction[0]])
            # probes along the middle of the side; the ends are too close to the next side
            t = np.linspace(0.12, 0.88, int(np.clip(length, 6, 48)))
            base = p0 + t[:, None] * along  # (n, 2)
            grid = base[:, None, :] + steps[None, :, None] * outward  # (n, steps, 2)
            probe = cv2.remap(image, grid[..., 0].astype(np.float32), grid[..., 1].astype(np.float32),
                              cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float64)
            # going outward the edge is dark to bright, so only rises count
            rise = np.clip(probe[:, 2:] - probe[:, :-2], 0, None) ** 2
            weight = rise.sum(axis=1)
            good = weight > 0.25 * np.median(weight)
            if weight.max() <= 0 or good.sum() < 4:
                lines.append((p0, direction))  # nothing to see here, keep the guess
                continue
            # centre of the rise = where the edge is, to a fraction of a pixel
            offset = (rise * steps[1:-1]).sum(axis=1)[good] / weight[good]
            points = (base[good] + offset[:, None] * outward).astype(np.float32)
            # huber: a probe that hit an occluder shouldn't drag the line
            vx, vy, x0, y0 = cv2.fitLine(points, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
            lines.append((np.array([x0, y0], dtype=np.float64), np.array([vx, vy], dtype=np.float64)))
        crossed = corners.copy()
        for k in range(4):
            (a, da), (b, db) = lines[k - 1], lines[k]
            system = np.array([da, -db]).T
            if abs(np.linalg.det(system)) > 1e-6:
                crossed[k] = a + np.linalg.solve(system, b - a)[0] * da
        corners = crossed
    return keep_close(corners, start, max(3.0, 0.15 * side))


def keep_close(polished, corners, limit):
    # a corner that ran far away has locked onto something else
    moved = np.linalg.norm(polished - corners, axis=1)
    polished[moved > limit] = corners[moved > limit]
    return polished


POLISH = {"edges": polish_edges, "subpix": polish_subpix}
