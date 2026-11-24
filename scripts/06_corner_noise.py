import json
import sys
from pathlib import Path

import cv2
import numpy as np

# running from scripts/ hides the project root, so add it for "src" imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.decoding.decoder import all_rotations, decode, dictionary_bits
from src.evaluation.metrics import side_length

DATA_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/synthetic_v2")
SIGMAS = [0, 0.25, 0.5, 1, 1.5, 2, 3]  # px of noise on each corner's x and y
SIDE_BINS = [0, 40, 80, np.inf]  # same bins as the baseline
OUTCOMES = ["correct", "rejected", "wrong"]


def outcome(result, marker_id):
    if result is None:
        return 1
    # wrong id or wrong turn are both a confident wrong answer
    if result[0] != marker_id or result[1] != 0:
        return 2
    return 0


if __name__ == "__main__":
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    reference = all_rotations(dictionary_bits(dictionary))
    with open(DATA_DIR / "labels.json") as f:
        images = json.load(f)["images"]

    rng = np.random.default_rng(0)
    counts = np.zeros((len(SIGMAS), len(SIDE_BINS) - 1, len(OUTCOMES)), dtype=int)
    for name, labels in images.items():
        image = cv2.imread(str(DATA_DIR / "images" / name), cv2.IMREAD_GRAYSCALE)
        for label in labels:
            corners = np.array(label["corners"])  # (4, 2)
            size_bin = np.digitize(side_length(corners), SIDE_BINS) - 1
            for s, sigma in enumerate(SIGMAS):
                # like a network that's slightly off, a fresh random nudge per corner
                noisy = corners + rng.normal(0, sigma, size=(4, 2))
                counts[s, size_bin, outcome(decode(image, noisy, reference), label["id"])] += 1

    headers = [f"{lo:.0f}-{hi:.0f} px" for lo, hi in zip(SIDE_BINS[:-1], SIDE_BINS[1:])]
    print("correct % by marker side, (rejected, wrong) in brackets")
    print(f"{'sigma':>6} | " + " | ".join(f"{h:>19}" for h in headers))
    for s, sigma in enumerate(SIGMAS):
        row = []
        for correct, rejected, wrong in counts[s]:
            total = correct + rejected + wrong
            row.append(f"{100 * correct / total:5.1f}% ({rejected:3}, {wrong:3})")
        print(f"{sigma:>6} | " + " | ".join(f"{r:>19}" for r in row))