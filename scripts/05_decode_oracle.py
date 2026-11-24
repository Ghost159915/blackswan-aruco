import json
import sys
from collections import Counter
from pathlib import Path

import cv2

# running from scripts/ hides the project root, so add it for "src" imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.decoding.decoder import all_rotations, decode, dictionary_bits
from src.evaluation.metrics import side_length

DATA_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/synthetic_v2")


if __name__ == "__main__":
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    reference = all_rotations(dictionary_bits(dictionary))
    with open(DATA_DIR / "labels.json") as f:
        images = json.load(f)["images"]

    outcomes = Counter()
    wrong_bits = Counter()  # only for correct reads
    trouble = []  # (side, image name, outcome) for anything not a clean read
    for name, labels in images.items():
        image = cv2.imread(str(DATA_DIR / "images" / name), cv2.IMREAD_GRAYSCALE)
        for label in labels:
            result = decode(image, label["corners"], reference)
            if result is None:
                outcome = "rejected"
            elif result[0] != label["id"]:
                outcome = "wrong id"
            # label corners start at the marker's top-left, so anything but 0 is a bug
            elif result[1] != 0:
                outcome = "wrong turn"
            else:
                outcome = "correct"
                wrong_bits[result[2]] += 1
            outcomes[outcome] += 1
            if outcome != "correct" or result[2] > 0:
                trouble.append((side_length(label["corners"]), name, outcome))

    total = sum(outcomes.values())
    for outcome in ("correct", "wrong id", "wrong turn", "rejected"):
        print(f"{outcome:>10}: {outcomes[outcome]}/{total}")
    print("wrong bits among correct reads:", dict(sorted(wrong_bits.items())))
    print("smallest troublemakers:")
    for side, name, outcome in sorted(trouble)[:10]:
        print(f"  {name} side {side:.0f} px: {outcome}")