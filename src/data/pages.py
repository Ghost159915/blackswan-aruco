import cv2
import numpy as np

from src.data.scene import camera, cast_shadow, inside, light, make_background, occlude
from src.data.synthetic import CELLS, sample_side

FINE = 2  # small pages are drawn at twice the size and averaged down, the way a camera pixel averages light
EDGE = 2.0  # px a whole page keeps from the frame, as scene.place does for a whole marker


def page_layout(rng, kind, gap_range, text):
    # where the markers sit, in units of the smallest marker's cell: [(x, y, scale)], page width, page height
    gap = rng.uniform(*gap_range)
    if kind == "single":
        rows = [(1, 1)]
    elif kind == "row":
        rows = [(int(rng.integers(2, 8)), 1)]
    elif kind == "grid":
        rows = [(int(rng.integers(2, 7)), 1)] * int(rng.integers(2, 4))
    else:
        # three sizes on one page, like the print sheet and the phone picture
        rows = [(int(rng.integers(1, 3)), 4), (int(rng.integers(2, 5)), 2)]
        rows += [(int(rng.integers(3, 8)), 1)] * int(rng.integers(1, 3))
    gaps = [max(1, round(gap * CELLS * scale)) for _, scale in rows]
    widths = [n * CELLS * scale + (n - 1) * g for (n, scale), g in zip(rows, gaps)]
    margin = max(1, round(rng.uniform(0.3, 2.5) * CELLS * max(scale for _, scale in rows)))
    page_w = max(widths) + 2 * margin
    spots, y = [], margin
    for (n, scale), g, width in zip(rows, gaps, widths):
        side = CELLS * scale
        x0 = (page_w - width) // 2
        spots += [(x0 + i * (side + g), y, scale) for i in range(n)]
        # room for a label under the row, then the gap to the next row
        y += side + (3 * scale if text else 0) + g
    return spots, page_w, y - gaps[-1] + margin


def nearest_gap(spots):
    # distance to the nearest other marker, edge to edge, as a share of this marker's side
    gaps = []
    for i, (x, y, scale) in enumerate(spots):
        side, best = CELLS * scale, np.inf
        for j, (x2, y2, scale2) in enumerate(spots):
            if i != j:
                side2 = CELLS * scale2
                dx = max(x2 - (x + side), x - (x2 + side2), 0)
                dy = max(y2 - (y + side), y - (y2 + side2), 0)
                best = min(best, float(np.hypot(dx, dy)))
        # json can't store infinity, so a marker on its own gets a large number
        gaps.append(best / side if np.isfinite(best) else 99.0)
    return gaps


def page_quad(rng, page_w, page_h, max_tilt, min_tilt=0.0):
    # the page turned in 3d and seen by a pinhole camera, as scene.pose_corners does for one marker
    flat = np.array([[0.0, 0.0, 0.0], [page_w, 0.0, 0.0], [page_w, page_h, 0.0], [0.0, page_h, 0.0]])
    flat -= [page_w / 2, page_h / 2, 0.0]
    tilt = np.radians(rng.uniform(min_tilt, max_tilt))
    axis_angle = rng.uniform(0, 2 * np.pi)
    tilt_axis = np.array([np.cos(axis_angle), np.sin(axis_angle), 0.0]) * tilt
    spin = np.array([0.0, 0.0, rng.uniform(-np.pi, np.pi)])
    rotation = cv2.Rodrigues(spin)[0] @ cv2.Rodrigues(tilt_axis)[0]
    points = flat @ rotation.T
    # camera distance in page lengths: a page is looked at from further off than its own size
    distance = max(page_w, page_h) * float(np.exp(rng.uniform(np.log(2.5), np.log(15.0))))
    quad = points[:, :2] / (points[:, 2:3] + distance)
    return quad - quad.mean(axis=0), float(np.degrees(tilt))


def marker_quads(spots, H, per_unit=1.0, shift=0.0):
    # each marker's outer black edge, pushed through the page-to-picture map: (n, 4, 2)
    quads = []
    for x, y, scale in spots:
        lo_x, lo_y, side = x * per_unit + shift, y * per_unit + shift, CELLS * scale * per_unit
        flat = np.array([[[lo_x, lo_y]], [[lo_x + side, lo_y]], [[lo_x + side, lo_y + side]], [[lo_x, lo_y + side]]])
        quads.append(cv2.perspectiveTransform(flat, H).reshape(4, 2))
    return np.array(quads)


def edge_lengths(quads):
    return np.linalg.norm(quads - np.roll(quads, -1, axis=1), axis=2)  # (n, 4)


def paste_page(canvas, page, quad, fine):
    # scene.paste for a whole page; fine > 1 warps at that many times the size, then averages down
    h, w = canvas.shape
    ph, pw = page.shape
    outline = np.array([[-0.5, -0.5], [pw - 0.5, -0.5], [pw - 0.5, ph - 0.5], [-0.5, ph - 0.5]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(outline, quad.astype(np.float32))
    x0, y0 = np.maximum(np.floor(quad.min(axis=0)).astype(int) - 2, 0)
    x1, y1 = np.minimum(np.ceil(quad.max(axis=0)).astype(int) + 3, [w, h])
    if x1 <= x0 or y1 <= y0:
        return H
    # pixel centres are whole numbers in both sizes, so the half pixel has to move with the scale
    zoom = np.array([[fine, 0, (fine - 1) / 2 - fine * x0], [0, fine, (fine - 1) / 2 - fine * y0], [0, 0, 1.0]])
    window = (int(x1 - x0), int(y1 - y0))
    size = (window[0] * fine, window[1] * fine)
    warped = cv2.warpPerspective(page, zoom @ H, size, flags=cv2.INTER_LINEAR)
    alpha = cv2.warpPerspective(np.ones_like(page), zoom @ H, size, flags=cv2.INTER_LINEAR)
    if fine > 1:
        warped = cv2.resize(warped, window, interpolation=cv2.INTER_AREA)
        alpha = cv2.resize(alpha, window, interpolation=cv2.INTER_AREA)
    # warped already fades to 0 at the rim, so it must not be multiplied by alpha again
    canvas[y0:y1, x0:x1] = warped + (1.0 - alpha) * canvas[y0:y1, x0:x1]
    return H


def draw_page(rng, dictionary, spots, ids, page_w, page_h, per_unit, bezel, text, black, white):
    page = np.full((page_h * per_unit, page_w * per_unit), white, dtype=np.float32)
    if bezel:
        # a dark frame round the page, like the edge of a phone
        b, dark = bezel * per_unit, rng.uniform(0, 60)
        page[:b], page[-b:], page[:, :b], page[:, -b:] = dark, dark, dark, dark
    letters = np.zeros(page.shape, dtype=np.uint8)
    for (x, y, scale), marker_id in zip(spots, ids):
        cell = scale * per_unit
        # 6 px wide = 1 px per cell, so the pixels are the cells, black border included
        cells = cv2.aruco.generateImageMarker(dictionary, int(marker_id), CELLS) > 127
        block = np.kron(cells, np.ones((cell, cell), dtype=np.float32))
        top, left = y * per_unit, x * per_unit
        page[top:top + CELLS * cell, left:left + CELLS * cell] = black + (white - black) * block
        if text:
            # putText only draws on 8-bit images, so the words go on a mask first
            height = 1.2 * cell
            origin = (x * per_unit, int(y * per_unit + (CELLS + 1.5) * cell + height))
            cv2.putText(letters, f"id {marker_id}", origin, cv2.FONT_HERSHEY_SIMPLEX, height / 22, 255,
                        max(1, int(height / 8)), cv2.LINE_AA)
    if text:
        cover = letters.astype(np.float32) / 255.0
        page = cover * rng.uniform(black, (black + white) / 2) + (1.0 - cover) * page
    return page


def make_page_scene(rng, dictionary, h, w, cfg, backgrounds=None):
    # several markers printed close together on one white page: a sheet, a board, a phone screen
    canvas = make_background(rng, backgrounds, h, w, cfg.get("photo_share", 0.7))
    kind = cfg["page_kinds"][rng.integers(len(cfg["page_kinds"]))]
    text = bool(rng.uniform() < 0.5)
    spots, page_w, page_h = page_layout(rng, kind, cfg["page_gap"], text)
    bezel = int(rng.integers(3, 10)) if rng.uniform() < 0.25 else 0
    if bezel:
        spots = [(x + bezel, y + bezel, scale) for x, y, scale in spots]
        page_w, page_h = page_w + 2 * bezel, page_h + 2 * bezel
    quad, tilt = page_quad(rng, page_w, page_h, cfg["max_tilt"], cfg["min_tilt"])
    # size the page so its smallest markers come out at the side asked for
    units = np.array([[0, 0], [page_w, 0], [page_w, page_h], [0, page_h]], dtype=np.float32)
    seen = edge_lengths(marker_quads(spots, cv2.getPerspectiveTransform(units, quad.astype(np.float32))))
    smallest = min(scale for _, _, scale in spots)
    small = np.array([scale == smallest for _, _, scale in spots])
    quad = quad * (sample_side(rng, *cfg["page_side"]) / seen[small].mean())
    extent = quad.max(axis=0) - quad.min(axis=0)
    # a page far larger than the picture would show almost none of its markers
    quad = quad * min(1.0, 1.3 * max(h, w) / extent.max())
    may_cut = bool(rng.uniform() < cfg["cut"])
    frame = np.array([w - 1 - 2 * EDGE, h - 1 - 2 * EDGE])
    if not may_cut:
        # a whole page must fit, or its markers would be cut by the frame
        quad = quad * min(1.0, float((frame / (quad.max(axis=0) - quad.min(axis=0))).min()))
    extent = quad.max(axis=0) - quad.min(axis=0)
    room = frame - extent  # below zero where the page is wider than the picture
    over = extent * (0.3 if may_cut else 0.0)
    corner = EDGE + rng.uniform(np.minimum(room, 0) - over, np.maximum(room, 0) + over)
    quad = quad - quad.min(axis=0) + corner

    # draw the page with a whole number of px per cell, at least as fine as its largest marker is seen
    seen = edge_lengths(marker_quads(spots, cv2.getPerspectiveTransform(units, quad.astype(np.float32))))
    scales = np.array([scale for _, _, scale in spots], dtype=np.float64)
    fine = FINE if seen[small].mean() / CELLS < 4 else 1
    per_unit = int(np.clip(np.ceil(fine * (seen.max(axis=1) / (CELLS * scales)).max()), 2, 24))
    black, white = rng.uniform(*cfg["black"]), rng.uniform(*cfg["white"])
    ids = rng.choice(50, size=len(spots), replace=False)
    page = draw_page(rng, dictionary, spots, ids, page_w, page_h, per_unit, bezel, text, black, white)
    H = paste_page(canvas, page, quad, fine)

    records, labels, ignored = [], [], []
    # the outer edge of the black border sits half a pixel outside the pixel centres
    for corners, marker_id, gap in zip(marker_quads(spots, H, per_unit, -0.5), ids, nearest_gap(spots)):
        record = {"corners": corners, "id": int(marker_id), "tilt": tilt, "occluded": 0.0, "gap": gap, "page": kind}
        records.append(record)
        if rng.uniform() < cfg["occlusion"]:
            record["occluded"] = float(rng.uniform(*cfg["occlusion_size"]))
            occlude(rng, canvas, corners, record["occluded"])
        edges = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
        # cut off or squashed markers are neither rewarded nor punished in training
        if inside(corners, h, w) and edges.min() >= cfg["min_edge"]:
            labels.append(record)
        else:
            ignored.append(record)
    if cfg["cast_shadow"] > 0:
        for record in records:
            if rng.uniform() < cfg["cast_shadow"]:
                record["shadow"] = cfg["cast_kinds"][rng.integers(len(cfg["cast_kinds"]))]
                cast_shadow(rng, canvas, record["corners"], record["shadow"], cfg)
    light(rng, canvas, cfg)
    return camera(rng, canvas, cfg), labels, ignored
