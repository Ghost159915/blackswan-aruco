import sys
from pathlib import Path

import cv2
import numpy as np

# running from scripts/ hides the project root, so add it for "src" imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.scene import CLEAN, TRAIN, make_scene
from src.data.targets import STRIDE, encode
from src.decoding.decoder import all_rotations, dictionary_bits
from src.detectors.cnn import decode_heads, read_marker
from src.evaluation.metrics import evaluate

N_SCENES = 300
SIZE = 512
OUT_PATH = Path("outputs/08_targets.png")


def oracle_round_trip(dictionary):
    # labels -> training targets -> decoder: a perfect network must give the labels back
    rng = np.random.default_rng(0)
    results = []
    for _ in range(N_SCENES):
        image, labels, ignored = make_scene(rng, dictionary, SIZE, SIZE, TRAIN)
        target = encode(labels, ignored, SIZE, SIZE)
        preds = decode_heads(target["centre"][0], target["corner"][0], target["quad"], target["sub"])
        results.append((preds, labels))
    summary = evaluate(results, level="candidate")
    print(f"round trip over {summary['tp'] + summary['fn']} markers: "
          f"recall {summary['recall']:.4f}, precision {summary['precision']:.4f}, "
          f"median error {summary['err_median_px']:.4f} px, p95 {summary['err_p95_px']:.4f} px")
    return summary


def reader_turns(dictionary):
    # hand the reader the corners starting from each of the 4 corners; it must always find the real top-left
    rng = np.random.default_rng(1)
    reference = all_rotations(dictionary_bits(dictionary))
    counts = {"right": 0, "wrong": 0, "rejected": 0}
    for _ in range(40):
        image, labels, _ = make_scene(rng, dictionary, SIZE, SIZE, CLEAN)
        for label in labels:
            for start in range(4):
                seen = np.roll(label["corners"], -start, axis=0)
                result = read_marker(image, seen, reference)
                if result is None:
                    counts["rejected"] += 1
                    continue
                fixed = np.roll(seen, result[1], axis=0)
                ok = result[0] == label["id"] and np.allclose(fixed, label["corners"])
                counts["right" if ok else "wrong"] += 1
    print("reader with a shifted starting corner:", counts)
    return counts


def draw_targets(dictionary):
    rng = np.random.default_rng(2)
    image, labels, ignored = make_scene(rng, dictionary, SIZE, SIZE, TRAIN)
    target = encode(labels, ignored, SIZE, SIZE)
    vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for name, colour in (("centre", (0, 255, 0)), ("corner", (0, 0, 255)), ("ignore", (255, 128, 0))):
        # nearest so each output cell shows as a 4x4 block
        big = cv2.resize(target[name][0], None, fx=STRIDE, fy=STRIDE, interpolation=cv2.INTER_NEAREST)
        vis = (vis * (1 - 0.6 * big[..., None]) + np.array(colour) * 0.6 * big[..., None]).astype(np.uint8)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT_PATH), np.hstack([cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), vis]))
    print(f"saved {OUT_PATH}")


if __name__ == "__main__":
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    oracle_round_trip(dictionary)
    reader_turns(dictionary)
    draw_targets(dictionary)
