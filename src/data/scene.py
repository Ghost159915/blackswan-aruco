from pathlib import Path

import cv2
import numpy as np

from src.data.synthetic import CELLS, sample_side

# every knob of the scene generator; a range is (low, high), a chance is 0..1
TRAIN = {
    "n_markers": (0, 6),
    "side": (14.0, 220.0),  # px, log-uniform
    "min_tilt": 0.0,
    "max_tilt": 65.0,  # degrees away from facing the camera
    "quiet": (0.6, 2.0),  # quiet zone width in cells
    "black": (0, 70),  # ink level
    "white": (160, 255),  # paper level
    "cut": 0.25,  # chance a marker may hang over the frame
    "near_frame": 0.0,  # chance a marker is pushed right up to the frame
    "near_frame_range": (0.03, 0.6),  # gap to the frame as a share of the side
    "min_edge": 8.0,  # px, shorter sides than this are unreadable
    "gain": (0.6, 1.1),
    "bias": (-30, 30),
    "gradient": (0.0, 0.6),
    "shadow": 0.35,
    "glare": 0.15,
    "occlusion": 0.25,
    "occlusion_size": (0.05, 0.25),  # share of the marker side
    "blur": (0.0, 2.0),
    "blur_chance": 0.5,
    "motion": (3, 9),
    "motion_chance": 0.2,
    "noise": (0.0, 10.0),
    "jpeg": (35, 95),
    "jpeg_chance": 0.3,
    "cast_shadow": 0.0,  # chance a marker gets a shadow thrown right across it; off in training for now
    "cast_kinds": ("edge", "blinds", "dapple"),
    "cast_strength": (0.4, 0.85),  # share of the light the shadow takes away
    "cast_softness": (0.3, 3.0),  # px, blur of the shadow's edge
    "page": 0.0,  # chance the scene is a white page of markers set close together (pages.py); 0 = off
    "page_kinds": ("row", "grid", "sheet", "single"),
    "page_side": (10.0, 64.0),  # px, side of the page's smallest markers, log-uniform
    "page_gap": (0.25, 1.0),  # gap between neighbours on a page, as a share of the side
    "lens_blur": (0.0, 0.0),  # px of blur every picture gets, as from a real lens; (0, 0) = off
}

# same generator with every degradation switched off and markers fully in view
CLEAN = dict(TRAIN, n_markers=(6, 6), side=(20.0, 200.0), quiet=(1.0, 1.0), black=(0, 0),
             white=(255, 255), cut=0.0, gain=(1.0, 1.0), bias=(0, 0), gradient=(0.0, 0.0),
             shadow=0.0, glare=0.0, occlusion=0.0, blur_chance=0.0, motion_chance=0.0,
             noise=(0.0, 0.0), jpeg_chance=0.0)


def load_backgrounds(folder, limit=None):
    # any folder of photos works, e.g. coco val2017
    paths = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    return paths[:limit] if limit else paths


def photo_background(rng, paths, h, w):
    image = cv2.imread(str(paths[rng.integers(len(paths))]), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    # scale so the photo covers the canvas, then cut a random window
    scale = max(h / image.shape[0], w / image.shape[1]) * rng.uniform(1.0, 1.5)
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    y = rng.integers(0, image.shape[0] - h + 1)
    x = rng.integers(0, image.shape[1] - w + 1)
    return image[y:y + h, x:x + w].astype(np.float32)


def value_noise(rng, h, w, octaves=4):
    # smooth random blobs at several scales, a cheap stand-in for real texture
    out = np.zeros((h, w), dtype=np.float32)
    for octave in range(octaves):
        cells = 2 ** (octave + 1) + 1
        grid = rng.uniform(-1, 1, size=(cells, cells)).astype(np.float32)
        out += cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC) / (octave + 1)
    return out


def random_quad(rng, h, w, size):
    centre = rng.uniform([0, 0], [w, h])
    angle = rng.uniform(0, np.pi)
    half = size * rng.uniform(0.5, 1.0, size=2)
    box = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half
    c, s = np.cos(angle), np.sin(angle)
    return (box @ np.array([[c, -s], [s, c]]).T + centre).astype(np.int32)


def draw_distractor(rng, canvas):
    # things that look a bit like markers but are not: the network has to learn to skip them
    h, w = canvas.shape
    size = float(np.exp(rng.uniform(np.log(8), np.log(120))))
    dark, light = rng.uniform(0, 80), rng.uniform(150, 255)
    kind = rng.integers(5)
    quad = random_quad(rng, h, w, size)
    if kind == 0:  # solid dark square
        cv2.fillConvexPoly(canvas, quad, dark, cv2.LINE_AA)
    elif kind == 1:  # hollow frame
        cv2.fillConvexPoly(canvas, quad, light, cv2.LINE_AA)
        cv2.polylines(canvas, [quad], True, dark, max(1, int(size / 8)), cv2.LINE_AA)
    elif kind == 2:  # checkerboard patch
        n = int(rng.integers(3, 7))
        cell = max(2, int(size / n))
        x0, y0 = int(rng.integers(0, max(1, w - n * cell))), int(rng.integers(0, max(1, h - n * cell)))
        for i in range(n):
            for j in range(n):
                level = dark if (i + j) % 2 else light
                canvas[y0 + i * cell:y0 + (i + 1) * cell, x0 + j * cell:x0 + (j + 1) * cell] = level
    elif kind == 3:  # random bits with no black border
        n = int(rng.integers(3, 7))
        cell = max(2, int(size / n))
        bits = rng.integers(0, 2, size=(n, n)).astype(np.float32)
        patch = cv2.resize(dark + (light - dark) * bits, (n * cell, n * cell), interpolation=cv2.INTER_NEAREST)
        x0, y0 = int(rng.integers(0, max(1, w - n * cell))), int(rng.integers(0, max(1, h - n * cell)))
        region = canvas[y0:y0 + n * cell, x0:x0 + n * cell]
        region[:] = patch[:region.shape[0], :region.shape[1]]
    else:  # text
        text = "".join(chr(int(c)) for c in rng.integers(48, 91, size=int(rng.integers(2, 8))))
        origin = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        # putText only draws on 8-bit images, so draw a mask and blend it in
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.putText(mask, text, origin, cv2.FONT_HERSHEY_SIMPLEX, size / 30, 255, max(1, int(size / 15)), cv2.LINE_AA)
        cover = mask.astype(np.float32) / 255.0
        canvas[:] = cover * dark + (1.0 - cover) * canvas


def procedural_background(rng, h, w):
    canvas = np.full((h, w), rng.uniform(40, 215), dtype=np.float32)
    canvas += value_noise(rng, h, w) * rng.uniform(0, 60)
    for _ in range(int(rng.integers(0, 12))):
        cv2.fillConvexPoly(canvas, random_quad(rng, h, w, rng.uniform(10, 200)), rng.uniform(0, 255), cv2.LINE_AA)
    for _ in range(int(rng.integers(0, 6))):
        p, q = rng.uniform([0, 0], [w, h], size=(2, 2)).astype(int)
        cv2.line(canvas, tuple(map(int, p)), tuple(map(int, q)), rng.uniform(0, 255), int(rng.integers(1, 6)), cv2.LINE_AA)
    for _ in range(int(rng.integers(0, 8))):
        draw_distractor(rng, canvas)
    # fine grain so flat areas are never perfectly flat
    canvas += rng.normal(0, rng.uniform(0, 4), size=(h, w)).astype(np.float32)
    return np.clip(canvas, 0, 255)


def make_background(rng, backgrounds, h, w, photo_share=0.7):
    # same single draw whatever the share, so older datasets stay reproducible
    if backgrounds and rng.uniform() < photo_share:
        photo = photo_background(rng, backgrounds, h, w)
        if photo is not None:
            return photo
    return procedural_background(rng, h, w)


def pose_corners(rng, side, max_tilt, min_tilt=0.0):
    # a unit square turned in 3d and seen by a pinhole camera, so the tilt is one a real camera could see
    square = np.array([[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]])
    tilt = np.radians(rng.uniform(min_tilt, max_tilt))
    axis_angle = rng.uniform(0, 2 * np.pi)
    tilt_axis = np.array([np.cos(axis_angle), np.sin(axis_angle), 0.0]) * tilt
    spin = np.array([0.0, 0.0, rng.uniform(-np.pi, np.pi)])
    rotation = cv2.Rodrigues(spin)[0] @ cv2.Rodrigues(tilt_axis)[0]
    points = square @ rotation.T
    # camera distance in marker sides: close means strong perspective
    distance = float(np.exp(rng.uniform(np.log(1.5), np.log(15.0))))
    flat = points[:, :2] / (points[:, 2:3] + distance)
    flat -= flat.mean(axis=0)
    mean_side = np.linalg.norm(flat - np.roll(flat, -1, axis=0), axis=1).mean()
    return flat * (side / mean_side), float(np.degrees(tilt))


def marker_patch(dictionary, marker_id, cell_px, quiet_cells, black, white):
    size = CELLS * cell_px
    quiet = max(1, int(round(quiet_cells * cell_px)))
    marker = cv2.aruco.generateImageMarker(dictionary, marker_id, size)
    patch = cv2.copyMakeBorder(marker, quiet, quiet, quiet, quiet, cv2.BORDER_CONSTANT, value=255)
    patch = black + (white - black) * patch.astype(np.float32) / 255.0
    # outer edge of the black border, half a pixel outside the pixel centres
    lo, hi = quiet - 0.5, quiet + size - 0.5
    return patch, np.array([[lo, lo], [hi, lo], [hi, hi], [lo, hi]], dtype=np.float32)


def paste(canvas, patch, source, corners):
    # warp only into the marker's own window, the rest of the canvas is untouched
    h, w = canvas.shape
    H = cv2.getPerspectiveTransform(source, corners.astype(np.float32))
    ph, pw = patch.shape
    outline = np.array([[[-0.5, -0.5]], [[pw - 0.5, -0.5]], [[pw - 0.5, ph - 0.5]], [[-0.5, ph - 0.5]]], dtype=np.float32)
    box = cv2.perspectiveTransform(outline, H).reshape(4, 2)
    x0, y0 = np.maximum(np.floor(box.min(axis=0)).astype(int) - 2, 0)
    x1, y1 = np.minimum(np.ceil(box.max(axis=0)).astype(int) + 3, [w, h])
    if x1 <= x0 or y1 <= y0:
        return
    shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], dtype=np.float64)
    size = (int(x1 - x0), int(y1 - y0))
    warped = cv2.warpPerspective(patch, shift @ H, size, flags=cv2.INTER_LINEAR)
    alpha = cv2.warpPerspective(np.ones_like(patch), shift @ H, size, flags=cv2.INTER_LINEAR)
    # warped already fades to 0 at the rim, so it must not be multiplied by alpha again
    canvas[y0:y1, x0:x1] = warped + (1.0 - alpha) * canvas[y0:y1, x0:x1]


def inside(corners, h, w, margin=0.0):
    x, y = corners[:, 0], corners[:, 1]
    return bool((x >= margin - 0.5).all() and (y >= margin - 0.5).all()
                and (x <= w - 0.5 - margin).all() and (y <= h - 0.5 - margin).all())


def place(rng, flat, placed, h, w, reach, allow_cut, gap=None, max_tries=50):
    # reach = how far the marker plus quiet zone sticks out from its centre
    for _ in range(max_tries):
        if allow_cut:
            centre = rng.uniform([-0.2 * reach, -0.2 * reach], [w + 0.2 * reach, h + 0.2 * reach])
        else:
            centre = rng.uniform([0, 0], [w, h])
        if gap is not None:
            # slide the marker until its nearest corner sits exactly gap px from one side of the frame
            wall = rng.integers(4)
            if wall == 0:
                centre[0] = gap - flat[:, 0].min()
            elif wall == 1:
                centre[0] = w - 1 - gap - flat[:, 0].max()
            elif wall == 2:
                centre[1] = gap - flat[:, 1].min()
            else:
                centre[1] = h - 1 - gap - flat[:, 1].max()
        corners = flat + centre
        if not allow_cut and not inside(corners, h, w, margin=min(2.0, gap) if gap is not None else 2.0):
            continue
        if all(np.linalg.norm(centre - c) >= reach + r for c, r in placed):
            return corners, centre
    return None, None


def occlude(rng, canvas, corners, share):
    # something lying across the marker: a strap, a blob, or a covered corner
    side = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1).mean()
    level = float(rng.uniform(0, 255))
    centre = corners.mean(axis=0)
    kind = rng.integers(3)
    if kind == 0:
        angle = rng.uniform(0, np.pi)
        direction = np.array([np.cos(angle), np.sin(angle)]) * side
        middle = centre + rng.uniform(-0.3, 0.3, size=2) * side
        p, q = (middle - direction).astype(int), (middle + direction).astype(int)
        cv2.line(canvas, tuple(map(int, p)), tuple(map(int, q)), level, max(1, int(share * side * 0.6)), cv2.LINE_AA)
    elif kind == 1:
        middle = centre + rng.uniform(-0.4, 0.4, size=2) * side
        axes = (max(1, int(share * side)), max(1, int(share * side * rng.uniform(0.5, 1.0))))
        cv2.ellipse(canvas, tuple(map(int, middle)), axes, float(rng.uniform(0, 180)), 0, 360, level, -1, cv2.LINE_AA)
    else:
        corner = corners[rng.integers(4)]
        middle = corner + (centre - corner) * rng.uniform(0.0, 0.2)
        half = max(1, int(share * side))
        cv2.rectangle(canvas, tuple(map(int, middle - half)), tuple(map(int, middle + half)), level, -1)


def cast_shadow(rng, canvas, corners, kind, cfg):
    # a shadow falling across this marker: a hard edge, blind slats, or leafy blotches
    h, w = canvas.shape
    side = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1).mean()
    cx, cy = corners.mean(axis=0)
    reach = side * rng.uniform(0.9, 1.6)  # radius of the shadowed patch
    fade = 0.4 * side
    x0, x1 = int(max(cx - reach - fade, 0)), int(min(cx + reach + fade + 1, w))
    y0, y1 = int(max(cy - reach - fade, 0)), int(min(cy + reach + fade + 1, h))
    if x1 <= x0 or y1 <= y0:
        return
    # a row and a column, numpy spreads them over the patch
    ys, xs = np.ogrid[y0:y1, x0:x1]
    xs, ys = xs.astype(np.float32) - cx, ys.astype(np.float32) - cy
    angle = rng.uniform(0, np.pi)
    across = xs * np.cos(angle) + ys * np.sin(angle)  # px, measured across the shadow lines
    if kind == "edge":
        # the line passes near the centre, so it always cuts the marker
        hard = across > rng.uniform(-0.25, 0.25) * side
    elif kind == "blinds":
        period = max(4.0, rng.uniform(0.25, 0.9) * side)
        hard = (across / period + rng.uniform()) % 1.0 < rng.uniform(0.3, 0.6)
    else:
        # blobs about a third of a marker wide, cut at a random level
        cells = max(4, int(round(2 * reach / (0.3 * side))))
        grid = rng.uniform(-1, 1, size=(cells, cells)).astype(np.float32)
        blobs = cv2.resize(grid, (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
        hard = blobs > rng.uniform(-0.3, 0.3)
    mask = np.broadcast_to(hard, (y1 - y0, x1 - x0)).astype(np.float32)
    softness = rng.uniform(*cfg["cast_softness"])
    if softness > 0.05:
        mask = cv2.GaussianBlur(mask, (0, 0), softness)
    # fade the patch out at its rim so it doesn't end in a hard circle
    mask *= np.clip((reach + fade - np.sqrt(xs ** 2 + ys ** 2)) / fade, 0.0, 1.0)
    canvas[y0:y1, x0:x1] *= 1.0 - rng.uniform(*cfg["cast_strength"]) * mask


def soft_region(rng, h, w):
    # a half plane with a blurred edge, used for shadows
    angle = rng.uniform(0, 2 * np.pi)
    normal = np.array([np.cos(angle), np.sin(angle)])
    point = rng.uniform([0.2 * w, 0.2 * h], [0.8 * w, 0.8 * h])
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    signed = (xs - point[0]) * normal[0] + (ys - point[1]) * normal[1]
    # far from the edge exp() overflows to inf, and 1 / inf = 0 is the right answer, so no warning
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-signed / rng.uniform(1.0, 15.0)))


def light(rng, canvas, cfg):
    h, w = canvas.shape
    strength = rng.uniform(*cfg["gradient"])
    if strength > 0:
        angle = rng.uniform(0, 2 * np.pi)
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        ramp = ((xs - w / 2) * np.cos(angle) + (ys - h / 2) * np.sin(angle)) / np.hypot(h, w)
        canvas *= 1.0 + strength * 2.0 * ramp
    if rng.uniform() < cfg["shadow"]:
        canvas *= 1.0 - rng.uniform(0.3, 0.75) * soft_region(rng, h, w)
    if rng.uniform() < cfg["glare"]:
        centre = rng.uniform([0, 0], [w, h])
        radius = rng.uniform(15, 80)
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        canvas += rng.uniform(80, 220) * np.exp(-((xs - centre[0]) ** 2 + (ys - centre[1]) ** 2) / (2 * radius ** 2))
    canvas *= rng.uniform(*cfg["gain"])
    canvas += rng.uniform(*cfg["bias"])


def motion_kernel(rng, length):
    kernel = np.zeros((length, length), dtype=np.float32)
    angle = rng.uniform(0, np.pi)
    half = (length - 1) / 2
    p = (int(round(half - half * np.cos(angle))), int(round(half - half * np.sin(angle))))
    q = (int(round(half + half * np.cos(angle))), int(round(half + half * np.sin(angle))))
    cv2.line(kernel, p, q, 1.0, 1)
    return kernel / kernel.sum()


def camera(rng, canvas, cfg):
    # what the lens and sensor do, applied after the scene is lit
    if cfg.get("lens_blur", (0.0, 0.0))[1] > 0:
        # checked first so no random numbers are drawn when it's off
        canvas = cv2.GaussianBlur(canvas, (0, 0), rng.uniform(*cfg["lens_blur"]))
    if rng.uniform() < cfg["blur_chance"]:
        sigma = rng.uniform(*cfg["blur"])
        if sigma > 0.05:
            canvas = cv2.GaussianBlur(canvas, (0, 0), sigma)
    if rng.uniform() < cfg["motion_chance"]:
        length = int(rng.integers(cfg["motion"][0], cfg["motion"][1] + 1))
        if length >= 2:
            canvas = cv2.filter2D(canvas, -1, motion_kernel(rng, length), borderType=cv2.BORDER_REPLICATE)
    sigma = rng.uniform(*cfg["noise"])
    if sigma > 0:
        canvas = canvas + rng.normal(0, sigma, size=canvas.shape).astype(np.float32)
    image = np.clip(np.round(canvas), 0, 255).astype(np.uint8)
    if rng.uniform() < cfg["jpeg_chance"]:
        quality = int(rng.integers(cfg["jpeg"][0], cfg["jpeg"][1] + 1))
        ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            image = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE)
    return image


def make_scene(rng, dictionary, h, w, cfg=TRAIN, backgrounds=None):
    # checked first so no random numbers are drawn when it's off, which keeps older datasets reproducible
    if cfg.get("page", 0.0) > 0 and rng.uniform() < cfg["page"]:
        # imported here because pages.py imports this file
        from src.data.pages import make_page_scene
        return make_page_scene(rng, dictionary, h, w, cfg, backgrounds)
    canvas = make_background(rng, backgrounds, h, w, cfg.get("photo_share", 0.7))
    labels, ignored, placed = [], [], []
    records = []  # every pasted marker, in the order it was placed
    n_markers = int(rng.integers(cfg["n_markers"][0], cfg["n_markers"][1] + 1))
    ids = rng.choice(50, size=n_markers, replace=False)
    # biggest first, they are the hardest to fit
    sides = sorted((sample_side(rng, *cfg["side"]) for _ in range(n_markers)), reverse=True)
    for marker_id, side in zip(ids, sides):
        flat, tilt = pose_corners(rng, side, cfg["max_tilt"], cfg["min_tilt"])
        quiet = rng.uniform(*cfg["quiet"])
        reach = np.linalg.norm(flat, axis=1).max() * (CELLS + 2 * quiet) / CELLS
        gap = None
        if rng.uniform() < cfg["near_frame"]:
            gap = max(1.0, rng.uniform(*cfg["near_frame_range"]) * side)
        corners, centre = place(rng, flat, placed, h, w, reach, rng.uniform() < cfg["cut"], gap)
        if corners is None:
            continue  # canvas is full, skip this marker
        placed.append((centre, reach))
        edges = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
        # render at the longest side so the warp only ever shrinks
        cell_px = max(2, int(np.ceil(edges.max() / CELLS)))
        black, white = rng.uniform(*cfg["black"]), rng.uniform(*cfg["white"])
        patch, source = marker_patch(dictionary, int(marker_id), cell_px, quiet, black, white)
        paste(canvas, patch, source, corners)
        record = {"corners": corners, "id": int(marker_id), "tilt": tilt, "occluded": 0.0}
        records.append(record)
        if rng.uniform() < cfg["occlusion"]:
            record["occluded"] = float(rng.uniform(*cfg["occlusion_size"]))
            occlude(rng, canvas, corners, record["occluded"])
        # cut off or squashed markers are neither rewarded nor punished in training
        if inside(corners, h, w) and edges.min() >= cfg["min_edge"]:
            labels.append(record)
        else:
            ignored.append(record)
    # checked first so no random numbers are drawn when it's off, which keeps older datasets reproducible
    if cfg["cast_shadow"] > 0:
        for record in records:
            if rng.uniform() < cfg["cast_shadow"]:
                record["shadow"] = cfg["cast_kinds"][rng.integers(len(cfg["cast_kinds"]))]
                cast_shadow(rng, canvas, record["corners"], record["shadow"], cfg)
    light(rng, canvas, cfg)
    return camera(rng, canvas, cfg), labels, ignored


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    tiles = []
    for _ in range(6):
        image, labels, ignored = make_scene(rng, dictionary, 384, 512)
        vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        for record, colour in [(r, (0, 255, 0)) for r in labels] + [(r, (0, 165, 255)) for r in ignored]:
            pts = record["corners"].round().astype(np.int32)
            cv2.polylines(vis, [pts], True, colour, 1, cv2.LINE_AA)
            # red dot on the marker's own top-left
            cv2.circle(vis, (int(pts[0][0]), int(pts[0][1])), 3, (0, 0, 255), -1)
        tiles.append(vis)
    grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    cv2.imwrite("outputs/scene_preview.png", grid)
    print("saved outputs/scene_preview.png")
