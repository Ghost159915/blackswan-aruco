from contextlib import nullcontext
from itertools import combinations

import cv2
import numpy as np
import torch

from src.data.targets import QUAD_UNIT, STRIDE, to_image, to_input
from src.decoding.decoder import all_rotations, dictionary_bits, match_bits, read_cells, unwarp
from src.decoding.learned import LearnedReader
from src.decoding.polish import POLISH, side_of
from src.decoding.reader import read_cells_adaptive
from src.models.markernet import MarkerNet

PAD_TO = 32  # the network halves the image 5 times


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def half_precision(device, enabled):
    # 16-bit floats roughly double the speed on a gpu; other devices run as they are
    return torch.autocast(device.type) if enabled and device.type == "cuda" else nullcontext()


def find_peaks(heat, threshold, top_k):
    # a peak is a cell that beats its 8 neighbours
    is_max = heat == cv2.dilate(heat, np.ones((3, 3), dtype=np.uint8))
    ys, xs = np.nonzero(is_max & (heat >= threshold))
    order = np.argsort(-heat[ys, xs])[:top_k]
    return xs[order], ys[order], heat[ys[order], xs[order]]


def snap(corners, points, taken_radius):
    # move each rough corner onto the nearest sharp corner peak, each peak used once
    if len(points) == 0:
        return corners, 0
    out, used, n_snapped = corners.copy(), set(), 0
    for k in range(4):
        dist = np.linalg.norm(points - corners[k], axis=1)
        for j in np.argsort(dist):
            if dist[j] > taken_radius:
                break
            if j not in used:
                used.add(int(j))
                out[k] = points[j]
                n_snapped += 1
                break
    return out, n_snapped


def regroup(centre, rough, points, strengths, max_candidates=8):
    # build the quad from the corner peaks around the centre, ignoring the order of the rough corners
    reach = np.linalg.norm(rough - centre, axis=1).mean()
    # a 45 degree mix-up puts rough corners on the side midpoints, 1/sqrt(2) of the true reach
    dist = np.linalg.norm(points - centre, axis=1)
    near = np.nonzero((dist > 0.5 * reach) & (dist < 2.0 * reach))[0]
    if len(near) < 4:
        return None
    near = near[np.argsort(-strengths[near])][:max_candidates]
    best, best_score = None, -np.inf
    for four in combinations(near, 4):
        quad = points[list(four)]
        offsets = quad - centre
        # clockwise on screen, because image y points down
        quad = quad[np.argsort(np.arctan2(offsets[:, 1], offsets[:, 0]))]
        angles = np.sort(np.arctan2(offsets[:, 1], offsets[:, 0]))
        gaps = np.diff(np.append(angles, angles[0] + 2 * np.pi))
        radii = np.linalg.norm(quad - centre, axis=1)
        # a plausible view of a square: corners spread round the centre, no corner much further out than another
        if gaps.min() < np.radians(35) or gaps.max() > np.radians(145) or radii.max() > 3 * radii.min():
            continue
        if not cv2.isContourConvex(quad.astype(np.float32).reshape(-1, 1, 2)):
            continue
        drift = np.linalg.norm(quad.mean(axis=0) - centre) / radii.mean()
        score = strengths[list(four)].sum() - 4 * drift
        if score > best_score:
            best, best_score = quad, score
    if best is None:
        return None
    # start from the corner nearest the rough first corner, so the order stays close to what was predicted
    return np.roll(best, -int(np.argmin(np.linalg.norm(best - rough[0], axis=1))), axis=0)


def decode_heads(centre, corner, quad, sub, score_thr=0.3, corner_thr=0.2, top_k=100, use_snap=True,
                 use_regroup=True, snap_floor=4.0, keep_plain=False):
    # centre, corner: (H, W) probabilities; quad: (8, H, W); sub: (2, H, W)
    cx, cy, scores = find_peaks(centre, score_thr, top_k)
    kx, ky, strengths = find_peaks(corner, corner_thr, 4 * top_k)
    # corner peaks in image px, sharpened by the sub-cell step
    points = to_image(np.stack([kx + sub[0, ky, kx], ky + sub[1, ky, kx]], axis=1)) if len(kx) else np.zeros((0, 2))
    markers = []
    for x, y, score in zip(cx, cy, scores):
        steps = quad[:, y, x].reshape(4, 2) * QUAD_UNIT
        corners = to_image(steps + [x, y])
        side = side_of(corners)
        n_snapped = 0
        if use_snap:
            # snap_floor: on a small marker 4 px reaches across to the marker next door
            corners, n_snapped = snap(corners, points, max(snap_floor, 0.25 * side))
        regrouped, plain = False, corners
        if use_regroup and n_snapped < 4:
            # some corners found no peak nearby: try building the quad from the peaks instead
            better = regroup(to_image(np.array([x, y], dtype=np.float64)), corners, points, strengths)
            if better is not None:
                corners, regrouped = better, True
        markers.append({"corners": corners, "id": -1, "score": float(score), "snapped": n_snapped,
                        "regrouped": regrouped})
        if regrouped and keep_plain:
            # the quad from before regrouping, for a second try at reading
            markers[-1]["plain"] = plain
    return suppress(markers)


def suppress(markers):
    # two peaks on one marker give two quads on the same spot: keep the more confident
    kept = []
    for marker in sorted(markers, key=lambda m: -m["score"]):
        centre, side = marker["corners"].mean(axis=0), side_of(marker["corners"])
        if all(np.linalg.norm(centre - k["corners"].mean(axis=0)) > 0.5 * min(side, side_of(k["corners"])) for k in kept):
            kept.append(marker)
    return kept


def read_marker(image, corners, reference, max_border_wrong=4, reader="adaptive"):
    if reader == "adaptive":
        cells = read_cells_adaptive(image, corners)
    else:
        # the original: one cut-off for the whole marker
        cells = read_cells(unwarp(image, corners))
    ring = np.concatenate([cells[0], cells[-1], cells[1:-1, 0], cells[1:-1, -1]])
    # the 20 border cells must be black; junk rarely gets that right
    if int(ring.sum()) > max_border_wrong:
        return None
    return match_bits(cells[1:-1, 1:-1], reference)


class CNNDetector:
    def __init__(self, weights=None, model=None, device=None, score_thr=0.3, corner_thr=0.2, polish="edges",
                 read_ids=True, use_snap=True, use_regroup=True, reader="adaptive", half=False, snap_floor=4.0,
                 both_quads=False, reader_weights=None):
        self.device = torch.device(device) if device else pick_device()
        if model is None:
            checkpoint = torch.load(weights, map_location="cpu")
            model = MarkerNet(**checkpoint.get("model_args", {}))
            model.load_state_dict(checkpoint["model"])
            # merges repvgg branches; a no-op for other blocks. never on a model that is still training
            model.eval().deploy()
        self.model = model.to(self.device).eval()
        self.half = half and self.device.type == "cuda"
        self.score_thr, self.corner_thr = score_thr, corner_thr
        self.polish, self.read_ids, self.use_snap = polish, read_ids, use_snap
        self.use_regroup, self.reader = use_regroup, reader
        # both off by default, so results from before 27 nov stay as they were
        self.snap_floor, self.both_quads = snap_floor, both_quads
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.reference = all_rotations(dictionary_bits(dictionary))
        # reader="learned" reads with the small network from scripts/24_train_reader.py
        self.learned = LearnedReader(reader_weights, self.reference, self.device) if reader == "learned" else None

    def read(self, image, corners):
        if self.learned is not None:
            return self.learned.read(image, corners)
        return read_marker(image, corners, self.reference, reader=self.reader)

    @torch.no_grad()
    def heads(self, image):
        h, w = image.shape
        # pad right and bottom with mid grey up to a size the network can halve 5 times
        ph, pw = (-h) % PAD_TO, (-w) % PAD_TO
        padded = cv2.copyMakeBorder(image, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=127)
        x = torch.from_numpy(to_input(padded))[None, None].to(self.device)
        with half_precision(self.device, self.half):
            out = self.model(x)
        gh, gw = h // STRIDE, w // STRIDE
        centre = torch.sigmoid(out["centre"])[0, 0, :gh, :gw].float().cpu().numpy()
        corner = torch.sigmoid(out["corner"])[0, 0, :gh, :gw].float().cpu().numpy()
        quad = out["quad"][0, :, :gh, :gw].float().cpu().numpy()
        sub = out["sub"][0, :, :gh, :gw].float().cpu().numpy()
        return centre, corner, quad, sub

    def detect(self, image):
        centre, corner, quad, sub = self.heads(image)
        markers = decode_heads(centre, corner, quad, sub, self.score_thr, self.corner_thr, use_snap=self.use_snap,
                               use_regroup=self.use_regroup, snap_floor=self.snap_floor, keep_plain=self.both_quads)
        for marker in markers:
            if self.polish:
                marker["corners"] = POLISH[self.polish](image, marker["corners"])
            if self.read_ids:
                result = self.read(image, marker["corners"])
                plain = marker.pop("plain", None)
                if result is None and plain is not None:
                    # regrouping can borrow a corner from the marker next door, so the quad from before it gets a go
                    if self.polish:
                        plain = POLISH[self.polish](image, plain)
                    result = self.read(image, plain)
                    if result is not None:
                        marker["corners"] = plain
                if result is not None:
                    marker["id"], turns, _ = result
                    # the reader says how many quarter turns off we are, so put the real top-left first
                    marker["corners"] = np.roll(marker["corners"], turns, axis=0)
        return markers
