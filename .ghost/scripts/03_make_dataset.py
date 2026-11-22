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
OUT_DIR = Path("data/synthetic_v1")


def main():
    rng = np.random.default_rng(SEED)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    (OUT_DIR / "images").mkdir(parents=True, exist_ok=True)

    labels = {}
    for i in range(N_IMAGES):
        image, markers = make_image(rng, dictionary, MARKERS_PER_IMAGE)
        name = f"{i:05d}.png"
        # png is lossless, jpeg would smear the edges we measure
        cv2.imwrite(str(OUT_DIR / "images" / name), image)
        # json can't store numpy arrays
        labels[name] = [{"corners": m["corners"].tolist(), "id": m["id"]} for m in markers]

    meta = {"seed": SEED, "n_images": N_IMAGES, "markers_per_image": MARKERS_PER_IMAGE}
    with open(OUT_DIR / "labels.json", "w") as f:
        json.dump({"meta": meta, "images": labels}, f, indent=1)

    n_markers = sum(len(markers) for markers in labels.values())
    print(f"saved {N_IMAGES} images, {n_markers} markers to {OUT_DIR}")


if __name__ == "__main__":
    main()
