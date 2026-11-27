import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

# running from scripts/ hides the project root, so add it for "src" imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.targets import STRIDE
from src.detectors.cnn import CNNDetector
from src.evaluation.metrics import align_start_corner, corner_error, match, side_length
from src.settings import settings

# in the order a marker can fail: never seen, seen faintly, wrong shape, right shape but unread, read wrong
KINDS = ["read", "not spotted", "weak peak", "wrong shape", "not read", "wrong id"]
WRONG_SHAPE = 0.15  # corner error over this share of the side = not the marker's outline
WEAK_PEAK = 0.1  # a centre score between this and the threshold = spotted, but not confidently
BINS = {
    "side": [0, 40, 80, np.inf],
    "tilt": [0, 30, 50, np.inf],
    "occluded": [0, 0.01, 0.15, np.inf],
}
# pages and small markers need a closer look than the three size bins give
FINE_BINS = {"side": [0, 10, 13, 16, 24, 40], "gap": [0, 0.3, 0.5, 0.75, 1.5]}
COLOUR = {"not spotted": (0, 0, 230), "weak peak": (0, 140, 255), "wrong shape": (255, 0, 200),
          "not read": (0, 210, 255), "wrong id": (0, 0, 230)}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", nargs="+")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--score-thr", type=float, default=0.3)
    parser.add_argument("--detector", nargs="*", default=[],
                        help="decoding settings, e.g. both_quads=true snap_floor=2")
    parser.add_argument("--crops", type=int, default=40, help="pictures saved per kind of failure")
    parser.add_argument("--out", default=None, help="default: outputs/failures/<run folder name>")
    return parser.parse_args()


def peak_near(centre_map, corners):
    # strongest centre score in the 3x3 cells around the true centre
    h, w = centre_map.shape
    cx, cy = (np.asarray(corners).mean(axis=0) + 0.5) / STRIDE - 0.5
    x, y = int(round(cx)), int(round(cy))
    patch = centre_map[max(y - 1, 0):min(y + 2, h), max(x - 1, 0):min(x + 2, w)]
    return float(patch.max()) if patch.size else 0.0


def classify(image, labels, detector):
    centre_map = detector.heads(image)[0]
    preds = detector.detect(image)
    read = [p for p in preds if p["id"] >= 0]
    found = {l for _, l in match(read, labels, check_id=True)[0]}
    # loose match over every quad, read or not, to find the one sitting on each marker
    candidates = {l: preds[p] for p, l in match(preds, labels, check_id=False)[0]}
    kinds = []
    for i, label in enumerate(labels):
        corners = np.asarray(label["corners"])
        if i in found:
            kinds.append(("read", None))
        elif i in candidates:
            pred = candidates[i]
            error = corner_error(align_start_corner(pred["corners"], corners), corners) / side_length(corners)
            if error > WRONG_SHAPE:
                kinds.append(("wrong shape", pred))
            elif pred["id"] < 0:
                kinds.append(("not read", pred))
            else:
                kinds.append(("wrong id", pred))
        else:
            kind = "weak peak" if peak_near(centre_map, corners) >= WEAK_PEAK else "not spotted"
            kinds.append((kind, None))
    # read markers that match no real marker of that id: false alarms
    false_alarms = []
    for p in match(read, labels, check_id=True)[1]:
        on_marker = bool(match([read[p]], labels, check_id=False)[0])
        false_alarms.append("wrong id on a marker" if on_marker else "on background")
    return kinds, false_alarms


def crop(image, corners, pred, kind):
    corners = np.asarray(corners)
    side = side_length(corners)
    margin = int(0.6 * side) + 4
    vis = cv2.copyMakeBorder(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), margin, margin, margin, margin,
                             cv2.BORDER_CONSTANT, value=(90, 0, 0))
    x0, y0 = np.floor(corners.min(axis=0)).astype(int)
    x1, y1 = np.ceil(corners.max(axis=0)).astype(int) + 2 * margin
    scale = max(1, int(240 // (side + 2 * margin)))
    out = cv2.resize(vis[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    origin = np.array([x0 - margin, y0 - margin])

    def to_crop(points):
        # pixel i covers [i, i+1) after the nearest upscale, so shift by half a pixel
        return np.round((np.asarray(points) - origin + 0.5) * scale).astype(np.int32)

    cv2.polylines(out, [to_crop(corners)], True, (0, 220, 0), 1, cv2.LINE_AA)
    if pred is not None:
        cv2.polylines(out, [to_crop(pred["corners"])], True, COLOUR[kind], 2, cv2.LINE_AA)
    return out


def bin_table(rows, key, edges):
    print(f"\n  share of each kind, by {key}")
    print(f"  {'bin':>10s} {'n':>5s} " + " ".join(f"{k:>12s}" for k in KINDS))
    for lo, hi in zip(edges[:-1], edges[1:]):
        inside = [r["kind"] for r in rows if lo <= r[key] < hi]
        if inside:
            counts = Counter(inside)
            print(f"  {f'{lo:g}-{hi:g}':>10s} {len(inside):5d} " + " ".join(f"{counts[k] / len(inside):12.3f}" for k in KINDS))


def main():
    args = parse_args()
    run_name = Path(args.weights).parent.name
    out_dir = Path(args.out) if args.out else Path("outputs/failures") / run_name
    detector = CNNDetector(args.weights, score_thr=args.score_thr, **settings(args.detector))
    report = {}
    for data in args.data:
        data_dir = Path(data)
        with open(data_dir / "labels.json") as f:
            dataset = json.load(f)["images"]
        rows, alarms, saved = [], Counter(), Counter()
        for name, labels in dataset.items():
            image = cv2.imread(str(data_dir / "images" / name), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise FileNotFoundError(data_dir / "images" / name)
            kinds, false_alarms = classify(image, labels, detector)
            alarms.update(false_alarms)
            for label, (kind, pred) in zip(labels, kinds):
                rows.append({"kind": kind, "side": side_length(label["corners"]), "tilt": label.get("tilt", 0.0),
                             "occluded": label.get("occluded", 0.0), "shadow": label.get("shadow", "none"),
                             "gap": label.get("gap", 99.0)})
                if kind != "read" and saved[kind] < args.crops:
                    folder = out_dir / data_dir.name / kind.replace(" ", "_")
                    folder.mkdir(parents=True, exist_ok=True)
                    file_name = f"{name[:-4]}_id{label['id']}_side{rows[-1]['side']:.0f}.png"
                    cv2.imwrite(str(folder / file_name), crop(image, label["corners"], pred, kind))
                    saved[kind] += 1

        counts = Counter(r["kind"] for r in rows)
        n = len(rows)
        print(f"\n=== {data_dir.name}: {n} markers ===")
        for kind in KINDS:
            share = counts[kind] / n
            se = np.sqrt(share * (1 - share) / n)
            print(f"  {kind:12s} {counts[kind]:5d}  {share:.3f} +/- {se:.3f}")
        print(f"  false alarms: {dict(alarms) or 'none'}")
        for key, edges in BINS.items():
            bin_table(rows, key, edges)
        if any(r["side"] < 24 for r in rows):
            bin_table(rows, "side", FINE_BINS["side"])
        if any(r["gap"] < 99 for r in rows):
            # the gap to the nearest other marker on the same page, as a share of the side
            bin_table(rows, "gap", FINE_BINS["gap"])
        if any(r["shadow"] != "none" for r in rows):
            print("\n  share of each kind, by shadow")
            for shadow in sorted({r["shadow"] for r in rows}):
                inside = Counter(r["kind"] for r in rows if r["shadow"] == shadow)
                total = sum(inside.values())
                print(f"  {shadow:>10s} {total:5d} " + " ".join(f"{inside[k] / total:12.3f}" for k in KINDS))
        report[data_dir.name] = {"n": n, "kinds": {k: counts[k] for k in KINDS}, "false_alarms": dict(alarms)}

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "failures.json", "w") as f:
        json.dump(report, f, indent=1)
    print(f"\npictures of each kind in {out_dir}: green = true outline, coloured = the detector's quad")


if __name__ == "__main__":
    main()
