import json
import sys
from pathlib import Path

import cv2
import numpy as np

# running from scripts/ hides the project root, so add it for "src" imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.synthetic import make_image

SEED = 0
N_IMAGES = 200
MARKERS_PER_IMAGE = 6
CANVAS_W, CANVAS_H = 1920, 1080  # phone video frame
OUT_DIR = Path("data/synthetic_v2")


def mean_side(corners):
    corners = np.asarray(corners)
    # distance from each corner to the next one, wrapping around
    edges = corners - np.roll(corners, -1, axis=0)
    return np.linalg.norm(edges, axis=1).mean()


def print_size_split(labels):
    sides = np.array([mean_side(m["corners"]) for markers in labels.values() for m in markers])
    shares = [(sides < 40).mean(), ((sides >= 40) & (sides < 80)).mean(), (sides >= 80).mean()]
    print(f"size split <40 / 40-80 / >80 px: {shares[0]:.0%} / {shares[1]:.0%} / {shares[2]:.0%}")
    return shares


def main():
    rng = np.random.default_rng(SEED)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    (OUT_DIR / "images").mkdir(parents=True, exist_ok=True)

    labels = {}
    for i in range(N_IMAGES):
        image, markers = make_image(rng, dictionary, MARKERS_PER_IMAGE, CANVAS_W, CANVAS_H)
        name = f"{i:05d}.png"
        # png is lossless, jpeg would smear the edges we measure
        cv2.imwrite(str(OUT_DIR / "images" / name), image)
        # json can't store numpy arrays
        labels[name] = [{"corners": m["corners"].tolist(), "id": m["id"]} for m in markers]

    split = print_size_split(labels)
    # measured split, not the nominal 30/30/40
    meta = {"seed": SEED, "n_images": N_IMAGES, "markers_per_image": MARKERS_PER_IMAGE,
            "canvas": [CANVAS_W, CANVAS_H], "size_split": [round(s, 3) for s in split]}
    with open(OUT_DIR / "labels.json", "w") as f:
        json.dump({"meta": meta, "images": labels}, f, indent=1)

    n_markers = sum(len(markers) for markers in labels.values())
    print(f"saved {N_IMAGES} images, {n_markers} markers to {OUT_DIR}")


if __name__ == "__main__":
    main()
