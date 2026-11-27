import cv2
import numpy as np

from src.data.bank import BASE
from src.data.scene import make_scene
from src.decoding.decoder import CELLS
from src.decoding.learned import CROP, crop
from src.decoding.polish import POLISH, side_of

# the bank's recipes, with sizes down to 7 px so the reader also learns what it can't read
RECIPES = {
    "base": (0.35, BASE),
    "page": (0.30, dict(BASE, page=1.0, page_side=(7.0, 64.0), min_edge=4.0)),
    "small": (0.20, dict(BASE, side=(7.0, 28.0), min_edge=4.0)),
    "soft": (0.15, dict(BASE, lens_blur=(0.5, 1.3))),
}
POSITIVE, NEAR_MISS, BACKGROUND, OPENCV = 0, 1, 2, 3
GOOD, BAD = 0.10, 0.18  # corner error as a share of the side: a marker's outline below, not one above
_opencv = {}  # one detector per worker process


def marker_cells(dictionary, marker_id):
    return (cv2.aruco.generateImageMarker(dictionary, int(marker_id), CELLS) > 127).astype(np.uint8)


def corner_error(quad, true):
    return float(np.linalg.norm(quad - true, axis=1).mean()) / side_of(true)


def nudge(rng, corners):
    # off by about as much as the network's corners are: a fraction of a pixel, a bit more on big markers
    side = side_of(corners)
    sigma = rng.uniform(0.0, 0.6) + rng.uniform(0.0, 0.035) * side
    out = corners + rng.normal(0.0, sigma, corners.shape)
    if rng.uniform() < 0.3:
        # one corner further off, as when its peak is weak or sits near the marker next door
        angle = rng.uniform(0, 2 * np.pi)
        out[rng.integers(4)] += rng.uniform(0.0, 0.1) * side * np.array([np.cos(angle), np.sin(angle)])
    return out


def near_miss(rng, corners):
    # quads the decoder can build that are not the outline: shifted, too big or small, a corner off, turned 45°
    side, centre = side_of(corners), corners.mean(axis=0)
    angle = rng.uniform(0, 2 * np.pi)
    direction = np.array([np.cos(angle), np.sin(angle)])
    kind = rng.integers(5)
    if kind == 0:
        return corners + rng.uniform(0.3, 0.9) * side * direction
    if kind == 1:
        scale = rng.uniform(0.5, 0.75) if rng.uniform() < 0.5 else rng.uniform(1.3, 1.8)
        return centre + (corners - centre) * scale
    if kind == 2:
        out = corners.copy()
        out[rng.integers(4)] += rng.uniform(0.3, 0.7) * side * direction
        return out
    if kind == 3:
        # corners near the side midpoints: the quad turned 45°
        mids = (corners + np.roll(corners, -1, axis=0)) / 2
        return centre + (mids - centre) * rng.uniform(1.0, 1.45)
    # one or two cells along a side, which shifts the whole grid
    k = rng.integers(4)
    along = (corners[(k + 1) % 4] - corners[k]) / side
    return corners + rng.uniform(0.17, 0.4) * side * along * rng.choice([-1, 1])


def random_quad(rng, h, w):
    side = float(np.exp(rng.uniform(np.log(7.0), np.log(160.0))))
    centre = rng.uniform([0, 0], [w, h])
    angle = rng.uniform(0, np.pi / 2)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    square = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]) * side
    return centre + square @ turn.T + rng.normal(0, 0.1 * side, (4, 2))


def away(quad, markers):
    # far enough from every marker that it shows none of it
    centre, side = quad.mean(axis=0), side_of(quad)
    return all(np.linalg.norm(centre - m.mean(axis=0)) > 0.75 * (side + side_of(m)) for m in markers)


def opencv_squares(dictionary, image):
    if "detector" not in _opencv:
        _opencv["detector"] = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    found, _, rejected = _opencv["detector"].detectMarkers(image)
    return [np.asarray(q, dtype=np.float64).reshape(4, 2) for q in list(found) + list(rejected)]


def scene_crops(rng, dictionary, image, labels, ignored, add):
    markers = [np.asarray(m["corners"], dtype=np.float64) for m in labels + ignored]
    h, w = image.shape

    def keep(quad, true, cells):
        # label by how far the quad really is from the outline, not by how it was made
        error = corner_error(quad, true)
        if error <= GOOD and cells is not None:
            add(crop(image, quad), cells, 1, POSITIVE, side_of(true), error)
        elif error >= BAD:
            add(crop(image, quad), None, 0, NEAR_MISS, side_of(true), error)

    for label in labels:
        true = np.asarray(label["corners"], dtype=np.float64)
        cells = marker_cells(dictionary, label["id"])
        for _ in range(2):
            quad = nudge(rng, true)
            # the detector polishes before it reads, and on a page the polish can slide onto the neighbour
            if rng.uniform() < 0.5:
                quad = POLISH["edges"](image, quad)
            keep(quad, true, cells)
        if rng.uniform() < 0.5:
            quad = near_miss(rng, true)
            keep(POLISH["edges"](image, quad) if rng.uniform() < 0.5 else quad, true, None)
    for _ in range(4):
        quad = random_quad(rng, h, w)
        if away(quad, markers):
            add(crop(image, quad), None, 0, BACKGROUND, side_of(quad), 1.0)
    squares = [q for q in opencv_squares(dictionary, image) if away(q, markers)]
    for k in rng.permutation(len(squares))[:6]:
        add(crop(image, squares[k]), None, 0, OPENCV, side_of(squares[k]), 1.0)


def make_shard(seed, shard, n_crops, size, dictionary):
    # every shard has its own seed, so shards can be built in any order and by any number of workers
    rng = np.random.default_rng([seed, shard])
    names = list(RECIPES)
    shares = np.array([RECIPES[n][0] for n in names])
    out = {"crops": [], "cells": [], "marker": [], "kind": [], "side": [], "error": [], "recipe": []}
    recipe = [0]

    def add(image_crop, cells, marker, kind, side, error):
        out["crops"].append(image_crop)
        out["cells"].append(np.zeros((CELLS, CELLS), np.uint8) if cells is None else cells)
        out["marker"].append(marker)
        out["kind"].append(kind)
        out["side"].append(side)
        out["error"].append(error)
        out["recipe"].append(recipe[0])

    while len(out["crops"]) < n_crops:
        recipe[0] = int(rng.choice(len(names), p=shares / shares.sum()))
        image, labels, ignored = make_scene(rng, dictionary, size, size, RECIPES[names[recipe[0]]][1])
        scene_crops(rng, dictionary, image, labels, ignored, add)
    arrays = {key: np.asarray(value[:n_crops]) for key, value in out.items()}
    assert arrays["crops"].shape[1:] == (CROP, CROP)
    return arrays
