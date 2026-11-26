import json
import sys
from pathlib import Path

import cv2
import numpy as np

# running from scripts/ hides the project root, so add it for "src" imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.decoding.decoder import all_rotations, decode, dictionary_bits
from src.decoding.polish import polish_edges, polish_subpix
from src.evaluation.metrics import corner_error, side_length

DATA_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/synthetic_v2")
SIGMAS = [0, 0.5, 1, 2]  # px of noise on each corner's x and y, like 06_corner_noise.py
SIDE_BINS = [0, 40, 80, np.inf]
METHODS = {"none": lambda image, corners: corners, "subpix": polish_subpix, "edges": polish_edges}


if __name__ == "__main__":
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    reference = all_rotations(dictionary_bits(dictionary))
    with open(DATA_DIR / "labels.json") as f:
        images = json.load(f)["images"]

    rng = np.random.default_rng(0)
    # errors[sigma][bin][method] -> list of px, reads the same with True/False
    errors = [[{m: [] for m in METHODS} for _ in SIDE_BINS[1:]] for _ in SIGMAS]
    reads = [[{m: [] for m in METHODS} for _ in SIDE_BINS[1:]] for _ in SIGMAS]
    for name, labels in images.items():
        image = cv2.imread(str(DATA_DIR / "images" / name), cv2.IMREAD_GRAYSCALE)
        for label in labels:
            corners = np.array(label["corners"])
            size_bin = np.digitize(side_length(corners), SIDE_BINS) - 1
            for s, sigma in enumerate(SIGMAS):
                # the same bad start for all three methods, so they can be compared marker by marker
                noisy = corners + rng.normal(0, sigma, size=(4, 2))
                for method, polish in METHODS.items():
                    fixed = polish(image, noisy)
                    result = decode(image, fixed, reference)
                    errors[s][size_bin][method].append(corner_error(fixed, corners))
                    reads[s][size_bin][method].append(result is not None and result[0] == label["id"] and result[1] == 0)

    print(f"{DATA_DIR}: median corner error in px (share read correctly), start -> subpix -> edges")
    headers = [f"{lo:.0f}-{hi:.0f} px" for lo, hi in zip(SIDE_BINS[:-1], SIDE_BINS[1:])]
    print(f"{'sigma':>6} | " + " | ".join(f"{h:^44}" for h in headers))
    for s, sigma in enumerate(SIGMAS):
        cells = []
        for b in range(len(SIDE_BINS) - 1):
            parts = [f"{np.median(errors[s][b][m]):.2f} ({np.mean(reads[s][b][m]):.0%})" for m in METHODS]
            cells.append(" -> ".join(parts))
        print(f"{sigma:>6} | " + " | ".join(f"{c:^44}" for c in cells))
