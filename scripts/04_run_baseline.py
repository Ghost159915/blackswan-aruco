import json
import sys
from pathlib import Path

import cv2
import numpy as np

# running from scripts/ hides the project root, so add it for "src" imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detectors.opencv_aruco import OpenCVDetector
from src.evaluation.metrics import evaluate, match, side_length

# default stays v1 so the frozen baseline still reproduces
DATA_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/synthetic_v1")
MISS_DIR = Path("outputs/misses") / DATA_DIR.name
PAD = 0  # 0 = baseline, >0 = move every marker away from the frame
KEEP_REJECTED = False  # True = score the candidate stage, before decoding
LEVEL = "candidate" if KEEP_REJECTED else "final"


def load_dataset(data_dir):
    with open(data_dir / "labels.json") as f:
        dataset = json.load(f)
    return dataset["meta"], dataset["images"]


def detect_padded(detector, image, pad):
    # same grey as the canvas, so only the distance to the frame changes
    padded = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=128)
    markers = detector.detect(padded)
    for marker in markers:
        # back to unpadded coords so they line up with the labels
        marker["corners"] = marker["corners"] - pad
    return markers


def run_detector(detector, data_dir, labels_by_image, pad=0):
    results, shapes = [], []
    for name, labels in labels_by_image.items():
        image = cv2.imread(str(data_dir / "images" / name), cv2.IMREAD_GRAYSCALE)
        if image is None:
            # imread fails silently, so fail loudly here instead
            raise FileNotFoundError(data_dir / "images" / name)
        results.append((detect_padded(detector, image, pad), labels))
        shapes.append(image.shape)  # (h, w)
    return results, shapes


def edge_distance(corners, width, height):
    # same convention as opencv's minDistanceToBorder check
    corners = np.asarray(corners)
    x, y = corners[:, 0], corners[:, 1]
    return float(np.min([x, y, width - 1 - x, height - 1 - y]))


def label_records(results, shapes, check_id):
    records = []
    for (preds, labels), (height, width) in zip(results, shapes):
        _, _, missed = match(preds, labels, check_id=check_id)
        for i, label in enumerate(labels):
            side = side_length(label["corners"])
            edge = edge_distance(label["corners"], width, height)
            records.append({
                "side": side,
                "edge": edge,
                # quiet zone is side / 6, so below ~0.17 the frame cuts into it
                "edge_rel": edge / side,
                "found": i not in missed,
            })
    return records


def recall_by_bin(records, key, edges):
    print(f"\nrecall by {key}")
    for lo, hi in zip(edges[:-1], edges[1:]):
        found = [r["found"] for r in records if lo <= r[key] < hi]
        n = len(found)
        if n == 0:
            print(f"  {lo:>4}-{hi:<4} n=   0")
            continue
        recall = sum(found) / n
        se = np.sqrt(recall * (1 - recall) / n)
        print(f"  {lo:>4}-{hi:<4} n={n:4d}  recall={recall:.3f} +/- {se:.3f}  missed={n - sum(found)}")


def to_crop(points, origin, scale):
    # after a nearest upscale, pixel i spans [i * scale, (i + 1) * scale)
    return np.round((np.asarray(points) - origin + 0.5) * scale).astype(np.int32)


def draw_miss(image, label, preds):
    corners = np.asarray(label["corners"])
    side = side_length(corners)
    margin = int(side)
    scale = max(1, int(240 // side))
    # dark blue outside the image, so the frame shows up in the crop
    vis = cv2.copyMakeBorder(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR),
                             margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=(90, 0, 0))
    x0, y0 = np.floor(corners.min(axis=0)).astype(int)
    x1, y1 = np.ceil(corners.max(axis=0)).astype(int) + 2 * margin
    crop = cv2.resize(vis[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    origin = np.array([x0 - margin, y0 - margin])  # crop's top-left in image coords
    for pred in preds:
        colour = (0, 0, 255) if pred["id"] == -1 else (0, 255, 255)  # red rejected, yellow accepted
        cv2.polylines(crop, [to_crop(pred["corners"], origin, scale)], True, colour, 1)
    cv2.polylines(crop, [to_crop(corners, origin, scale)], True, (0, 255, 0), 1)
    return crop


def save_miss_crops(data_dir, labels_by_image, results, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, (preds, labels) in zip(labels_by_image, results):
        _, _, missed = match(preds, labels, check_id=True)
        if not missed:
            continue
        image = cv2.imread(str(data_dir / "images" / name), cv2.IMREAD_GRAYSCALE)
        height, width = image.shape
        for i in missed:
            corners = labels[i]["corners"]
            edge, side = edge_distance(corners, width, height), side_length(corners)
            out_name = f"{name[:-4]}_id{labels[i]['id']}_edge{edge:.0f}_side{side:.0f}.png"
            cv2.imwrite(str(out_dir / out_name), draw_miss(image, labels[i], preds))


def main():
    meta, labels_by_image = load_dataset(DATA_DIR)
    print(f"dataset: {meta}, pad: {PAD}, level: {LEVEL}")
    detector = OpenCVDetector(subpix=True, keep_rejected=KEEP_REJECTED)
    results, shapes = run_detector(detector, DATA_DIR, labels_by_image, PAD)
    summary = evaluate(results, level=LEVEL)
    for key, value in summary.items():
        print(f"{key:>22}: {value}")

    records = label_records(results, shapes, check_id=LEVEL == "final")
    n_found = sum(r["found"] for r in records)
    # must equal tp above, else the bins below would lie
    print(f"per-label check: {n_found} found of {len(records)}")

    # jitter lets the measured side drift past 20/200, so open-ended bins
    recall_by_bin(records, "side", [0, 40, 80, np.inf])
    recall_by_bin(records, "edge", [0, 5, 10, 20, np.inf])
    recall_by_bin(records, "edge_rel", [0, 0.17, 0.33, 0.5, np.inf])

    save_miss_crops(DATA_DIR, labels_by_image, results, MISS_DIR)
    print(f"\nmiss crops saved to {MISS_DIR}")


if __name__ == "__main__":
    main()