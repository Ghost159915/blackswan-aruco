import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

# running from scripts/ hides the project root, so add it for "src" imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.pose import MARKER_M, make_pose_scene, object_points
from src.data.scene import CLEAN
from src.decoding.polish import polish_edges
from src.detectors import opencv_variants
from src.detectors.opencv_aruco import OpenCVDetector
from src.evaluation.metrics import match, side_length

CANVAS_W, CANVAS_H = 1280, 720
SETS = {"dev_pose": 1105, "test_pose": 1005}  # same seed rules as the other sets
FLIP_DEG = 10.0  # rotation error above this = the solver picked the wrong one of the two look-alike poses
BINS = {"side": [0, 40, 80, np.inf], "tilt": [0, 15, 30, 50, np.inf]}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", nargs="*", default=["data/dev_pose"])
    parser.add_argument("--make", action="store_true", help="build dev_pose and test_pose first")
    parser.add_argument("--images", type=int, default=300)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--out", default="outputs/eval")
    return parser.parse_args()


def make_sets(n_images):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for name, seed in SETS.items():
        rng = np.random.default_rng(seed)
        out_dir = Path("data") / name
        (out_dir / "images").mkdir(parents=True, exist_ok=True)
        labels, K = {}, None
        for i in range(n_images):
            image, markers, K = make_pose_scene(rng, dictionary, CANVAS_H, CANVAS_W, CLEAN, n_markers=(2, 5))
            file_name = f"{i:05d}.png"
            cv2.imwrite(str(out_dir / "images" / file_name), image)
            labels[file_name] = [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in m.items()} for m in markers]
        # the camera is part of the label: no pose without it
        meta = {"seed": seed, "n_images": n_images, "canvas": [CANVAS_W, CANVAS_H], "camera_matrix": K.tolist(),
                "marker_m": MARKER_M, "opencv": cv2.__version__}
        with open(out_dir / "labels.json", "w") as f:
            json.dump({"meta": meta, "images": labels}, f, indent=1)
        print(f"{name}: {n_images} images, {sum(len(m) for m in labels.values())} markers -> {out_dir}")


def rotation_error(rvec_a, rvec_b):
    # angle of the rotation that takes one pose onto the other, in degrees
    a, b = cv2.Rodrigues(np.asarray(rvec_a, dtype=np.float64))[0], cv2.Rodrigues(np.asarray(rvec_b, dtype=np.float64))[0]
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1.0, 1.0))))


def solve(corners, K):
    # ippe gives both poses a flat square could have; the first one fits the corners best
    _, rvecs, tvecs, _ = cv2.solvePnPGeneric(object_points(), np.asarray(corners, dtype=np.float64), K, None,
                                             flags=cv2.SOLVEPNP_IPPE_SQUARE)
    return [(r.ravel(), t.ravel()) for r, t in zip(rvecs, tvecs)]


class Polished:
    def __init__(self, detector):
        self.detector = detector

    def detect(self, image):
        markers = self.detector.detect(image)
        for marker in markers:
            marker["corners"] = polish_edges(image, marker["corners"])
        return markers


def build_detectors(weights):
    detectors = {
        "opencv": OpenCVDetector(subpix=True),
        "opencv_border0": opencv_variants.make("opencv_border0"),
        "opencv_border0+edges": Polished(opencv_variants.make("opencv_border0")),
        "opencv_apriltag": opencv_variants.make("opencv_apriltag"),
    }
    if weights:
        from src.detectors.cnn import CNNDetector
        detectors["cnn"] = CNNDetector(weights)
        detectors["cnn_subpix"] = CNNDetector(weights, polish="subpix")
        detectors["cnn_raw"] = CNNDetector(weights, polish=None)
    return detectors


def measure(detector, scenes, K):
    # one row per true marker: found or not, and if found how far off its pose is
    rows = []
    for image, labels in scenes:
        preds = [p for p in detector.detect(image) if p["id"] >= 0]
        pairs = dict((l, p) for p, l in match(preds, labels, check_id=True)[0])
        for i, label in enumerate(labels):
            row = {"key": len(rows), "side": side_length(label["corners"]), "tilt": label["tilt"], "found": i in pairs}
            if row["found"]:
                solutions = solve(preds[pairs[i]]["corners"], K)
                errors = [rotation_error(r, label["rvec"]) for r, _ in solutions]
                t_true = np.asarray(label["tvec"])
                row["rot_deg"] = errors[0]
                row["pos_pct"] = float(np.linalg.norm(solutions[0][1] - t_true) / np.linalg.norm(t_true) * 100)
                # flipped: picked the wrong look-alike even though the right one was on offer
                row["flip"] = errors[0] > FLIP_DEG and min(errors) <= FLIP_DEG
            rows.append(row)
    return rows


def summary(rows):
    found = [r for r in rows if r["found"]]
    if not found:
        return {"found": 0.0, "n": 0}
    rot = np.array([r["rot_deg"] for r in found])
    pos = np.array([r["pos_pct"] for r in found])
    return {"found": len(found) / len(rows), "n": len(found), "rot_median": float(np.median(rot)),
            "rot_p95": float(np.percentile(rot, 95)), "pos_median": float(np.median(pos)),
            "pos_p95": float(np.percentile(pos, 95)), "flip": float(np.mean([r["flip"] for r in found])),
            "rot_ok_median": float(np.median(rot[rot <= FLIP_DEG])) if (rot <= FLIP_DEG).any() else float("nan")}


def print_table(title, results):
    print(f"\n{title}")
    print(f"{'detector':24s} {'found':>6s} {'n':>5s} {'rot med':>8s} {'rot p95':>8s} {'pos med':>8s} {'pos p95':>8s} "
          f"{'flipped':>8s} {'rot med, no flips':>18s}")
    for name, s in results.items():
        if not s["n"]:
            print(f"{name:24s} {s['found']:6.3f} {0:5d}")
            continue
        print(f"{name:24s} {s['found']:6.3f} {s['n']:5d} {s['rot_median']:7.2f}° {s['rot_p95']:7.2f}° {s['pos_median']:7.2f}% "
              f"{s['pos_p95']:7.2f}% {s['flip']:8.3f} {s['rot_ok_median']:17.2f}°")


def main():
    args = parse_args()
    if args.make:
        make_sets(args.images)
    detectors = build_detectors(args.weights)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for data in args.data:
        data_dir = Path(data)
        with open(data_dir / "labels.json") as f:
            dataset = json.load(f)
        K = np.array(dataset["meta"]["camera_matrix"])
        scenes = [(cv2.imread(str(data_dir / "images" / n), cv2.IMREAD_GRAYSCALE), labels)
                  for n, labels in dataset["images"].items()]
        all_rows = {name: measure(det, scenes, K) for name, det in detectors.items()}
        report = {"all": {name: summary(rows) for name, rows in all_rows.items()}}
        print_table(f"=== {data_dir.name}: each detector on the markers it found ===", report["all"])

        # the fair table: only markers every detector found, so nobody is judged on harder markers
        common = set.intersection(*({r["key"] for r in rows if r["found"]} for rows in all_rows.values()))
        report["common"] = {name: summary([r for r in rows if r["key"] in common]) for name, rows in all_rows.items()}
        print_table(f"=== {data_dir.name}: only the {len(common)} markers every detector found ===", report["common"])

        for key, edges in BINS.items():
            print(f"\nflip rate and median rotation error by {key}, common markers (n in brackets)")
            for name, rows in all_rows.items():
                cells = []
                for lo, hi in zip(edges[:-1], edges[1:]):
                    inside = [r for r in rows if r["key"] in common and lo <= r[key] < hi]
                    if inside:
                        s = summary(inside)
                        cells.append(f"{lo:g}-{hi:g}: {s['flip']:.3f} / {s['rot_ok_median']:.2f}° ({len(inside)})")
                print(f"  {name:22s} " + "   ".join(cells))
        with open(out_dir / f"{data_dir.name}.json", "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
