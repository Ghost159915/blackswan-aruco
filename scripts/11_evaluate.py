import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# running from scripts/ hides the project root, so add it for "src" imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.scene import CLEAN, make_scene
from src.decoding.polish import polish_edges
from src.detectors import opencv_variants
from src.detectors.opencv_aruco import OpenCVDetector
from src.evaluation.metrics import evaluate
from src.evaluation.report import label_table, paired, pr_curve, recall_by_bin, recall_with_se
from src.settings import settings

STRICT = 0.15  # candidate level: corner error must be under 15% of the side to count
BINS = {
    "side": [0, 40, 80, np.inf],
    "edge_rel": [0, 0.17, 0.33, 0.5, np.inf],
    "tilt": [0, 30, 50, np.inf],
    "occluded": [0, 0.01, 0.15, np.inf],
}
SWEEP_SEED = 3000  # test seeds live at 1000+, validation at 2001
# one thing made worse at a time, everything else clean
SWEEPS = {
    "blur sigma px": [(s, {"blur": (s, s), "blur_chance": 1.0}) for s in (0, 1, 2, 3, 4)],
    "motion blur px": [(n, {"motion": (n, n), "motion_chance": 1.0 if n else 0.0}) for n in (0, 5, 9, 15)],
    "noise sigma": [(s, {"noise": (s, s)}) for s in (0, 10, 20, 40)],
    "contrast (paper - ink)": [(c, {"black": (127 - c / 2,) * 2, "white": (127 + c / 2,) * 2}) for c in (255, 120, 60, 30)],
    "occluder size / side": [(s, {"occlusion": 1.0 if s else 0.0, "occlusion_size": (s, s)}) for s in (0, 0.1, 0.2, 0.3)],
    "tilt deg": [(f"{a}-{b}", {"min_tilt": a, "max_tilt": b}) for a, b in ((0, 10), (30, 40), (50, 60), (65, 75))],
    "shadow": [(s, {"shadow": float(s)}) for s in (0, 1)],
    "glare": [(s, {"glare": float(s)}) for s in (0, 1)],
    "side px": [(f"{a}-{b}", {"side": (a, b)}) for a, b in ((12, 16), (16, 24), (24, 40), (40, 80), (80, 160))],
    # new sweeps go at the end, the seed of each sweep comes from its position in this list
    "shadow edge strength": [(s, {"cast_shadow": 1.0 if s else 0.0, "cast_kinds": ("edge",), "cast_strength": (s, s),
                                  "cast_softness": (0.3, 1.0)}) for s in (0, 0.3, 0.5, 0.7, 0.85)],
    "shadow kind": [(k, {"cast_shadow": 1.0, "cast_kinds": (k,)}) for k in ("edge", "blinds", "dapple")],
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", nargs="*", default=["data/synthetic_v2"])
    parser.add_argument("--weights", default=None, help="checkpoint from 09_train.py; leave out for opencv only")
    parser.add_argument("--score-thr", type=float, default=0.3)
    parser.add_argument("--detector", nargs="*", default=[],
                        help="decoding settings for the cnn row, e.g. both_quads=true snap_floor=2")
    parser.add_argument("--ablate", action="store_true", help="also score the cnn with parts switched off")
    parser.add_argument("--cnn-only", action="store_true", help="skip the opencv rows, e.g. when screening many runs")
    parser.add_argument("--pr", action="store_true", help="save the cnn's precision-recall curve")
    parser.add_argument("--sweep", action="store_true", help="robustness curves instead of saved datasets")
    parser.add_argument("--sweep-scenes", type=int, default=60)
    parser.add_argument("--only-sweep", default=None, help="run only sweeps whose name contains this, e.g. shadow")
    parser.add_argument("--out", default="outputs/eval")
    return parser.parse_args()


class Polished:
    # any detector followed by our edge polish, so the polish can be credited on its own
    def __init__(self, detector):
        self.detector = detector

    def detect(self, image):
        markers = self.detector.detect(image)
        for marker in markers:
            marker["corners"] = polish_edges(image, marker["corners"])
        return markers


def build_detectors(args):
    # name -> (detector, levels it is scored at)
    detectors = {
        "opencv": (OpenCVDetector(subpix=True), ["final"]),  # the frozen baseline, untouched
        "opencv_border0": (opencv_variants.make("opencv_border0"), ["final"]),
        "opencv_border0+edges": (Polished(opencv_variants.make("opencv_border0")), ["final"]),
        "opencv_border0+rejected": (opencv_variants.make("opencv_border0", keep_rejected=True), ["candidate"]),
        "opencv_apriltag": (opencv_variants.make("opencv_apriltag"), ["final"]),
    }
    if args.cnn_only:
        detectors = {}
    if args.weights:
        # imported here so the opencv rows still run on a machine without pytorch
        from src.detectors.cnn import CNNDetector
        thr = args.score_thr
        detectors["cnn"] = (CNNDetector(args.weights, score_thr=thr, **settings(args.detector)),
                            ["candidate", "final"])
        if args.ablate:
            # one part switched off per row, to see what each part adds
            detectors["cnn_subpix"] = (CNNDetector(args.weights, score_thr=thr, polish="subpix"), ["final"])
            detectors["cnn_raw"] = (CNNDetector(args.weights, score_thr=thr, polish=None), ["candidate", "final"])
            detectors["cnn_raw_no_snap"] = (CNNDetector(args.weights, score_thr=thr, polish=None, use_snap=False,
                                                        use_regroup=False), ["candidate"])
            # the decoding before 26 nov, to credit the regrouping and the adaptive reader separately
            detectors["cnn_no_regroup"] = (CNNDetector(args.weights, score_thr=thr, use_regroup=False), ["candidate", "final"])
            detectors["cnn_global_reader"] = (CNNDetector(args.weights, score_thr=thr, reader="global"), ["final"])
            detectors["cnn_old_decoding"] = (CNNDetector(args.weights, score_thr=thr, use_regroup=False, reader="global"),
                                             ["candidate", "final"])
    return detectors


def load_dataset(data_dir):
    with open(data_dir / "labels.json") as f:
        labels = json.load(f)["images"]
    scenes = []
    for name, marks in labels.items():
        image = cv2.imread(str(data_dir / "images" / name), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(data_dir / "images" / name)
        scenes.append((image, marks))
    return scenes


def run(detector, scenes):
    results = []
    start = time.perf_counter()
    for image, labels in scenes:
        results.append((detector.detect(image), labels))
    ms = (time.perf_counter() - start) * 1000 / max(1, len(scenes))
    return results, ms


def score(results, level):
    # final level only counts markers that were read; candidate level counts every square
    if level == "final":
        results = [([p for p in preds if p["id"] >= 0], labels) for preds, labels in results]
    return results, evaluate(results, level=level)


def evaluate_dataset(name, scenes, detectors, out_dir, args):
    shapes = [image.shape for image, _ in scenes]
    report, tables = {}, {}
    print(f"\n=== {name}: {len(scenes)} images, {sum(len(l) for _, l in scenes)} markers ===")
    print(f"{'detector':26s} {'level':9s} {'precision':>9s} {'recall':>15s} {'strict':>7s} {'median':>7s} {'p95':>7s} {'ms/img':>7s}")
    for det_name, (detector, levels) in detectors.items():
        raw, ms = run(detector, scenes)
        for level in levels:
            results, summary = score(raw, level)
            recall, se = recall_with_se(summary)
            rows = label_table(results, shapes, level)
            strict = label_table(results, shapes, level, max_norm_error=STRICT)
            strict_recall = float(np.mean([r["found"] for r in strict])) if strict else float("nan")
            print(f"{det_name:26s} {level:9s} {summary['precision']:9.3f} {recall:8.3f} +/- {se:.3f} {strict_recall:7.3f} "
                  f"{summary['err_median_px']:7.2f} {summary['err_p95_px']:7.2f} {ms:7.1f}")
            tables[(det_name, level)] = rows
            report[f"{det_name}/{level}"] = {
                "precision": summary["precision"], "recall": recall, "recall_se": se, "strict_recall": strict_recall,
                "tp": summary["tp"], "fp": summary["fp"], "fn": summary["fn"],
                "err_median_px": summary["err_median_px"], "err_p95_px": summary["err_p95_px"],
                "perimeter_ratio": summary["mean_perimeter_ratio"], "ms_per_image": ms,
                "bins": {key: recall_by_bin(rows, key, edges) for key, edges in BINS.items()},
                # one flag per marker, in a fixed order, so two runs can be compared marker by marker later
                "found": [bool(r["found"]) for r in rows],
            }
        if det_name == "cnn" and args.pr:
            # the curve needs the weak detections too, so run once more with the bar on the floor
            from src.detectors.cnn import CNNDetector
            loose, _ = run(CNNDetector(args.weights, score_thr=0.05), scenes)
            for level in levels:
                curve = pr_curve(score(loose, level)[0], level, np.arange(0.05, 0.96, 0.05))
                with open(out_dir / f"{name}_cnn_pr_{level}.csv", "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(curve[0]))
                    writer.writeheader()
                    writer.writerows(curve)

    for key, edges in BINS.items():
        print(f"\nfinal-level recall by {key} (n in brackets)")
        for det_name, (_, levels) in detectors.items():
            if "final" not in levels:
                continue
            cells = [f"{b['bin']}: {b['recall']:.3f} ({b['n']})" for b in recall_by_bin(tables[(det_name, 'final')], key, edges) if b["n"]]
            print(f"  {det_name:18s} " + "   ".join(cells))

    if ("cnn", "final") in tables:
        for other in [o for o in ("opencv", "opencv_border0") if (o, "final") in tables]:
            p = paired(tables[("cnn", "final")], tables[(other, "final")])
            print(f"\ncnn vs {other}, same markers: both {p['both']}, only cnn {p['only_a']}, "
                  f"only {other} {p['only_b']}, neither {p['neither']}, sign test p = {p['p_value']:.4f}")
            report[f"paired/cnn_vs_{other}"] = p
    with open(out_dir / f"{name}.json", "w") as f:
        json.dump(report, f, indent=1)


def run_sweeps(detectors, out_dir, args):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    names = [n for n, (_, levels) in detectors.items() if "final" in levels]
    report = {}
    for s, (sweep, levels) in enumerate(SWEEPS.items()):
        if args.only_sweep and args.only_sweep not in sweep:
            continue
        print(f"\n{sweep}: final-level recall")
        print(f"{'level':>10s} {'n':>5s} " + " ".join(f"{n:>16s}" for n in names))
        for l, (level, change) in enumerate(levels):
            # same seed for every detector, a new one for every level
            rng = np.random.default_rng([SWEEP_SEED, s, l])
            # a sweep may set its own side range, so the change goes last
            cfg = {**CLEAN, "n_markers": (5, 5), "side": (30.0, 120.0), **change}
            scenes = [make_scene(rng, dictionary, 480, 640, cfg)[:2] for _ in range(args.sweep_scenes)]
            n = sum(len(labels) for _, labels in scenes)
            row = {}
            for name in names:
                _, summary = score(run(detectors[name][0], scenes)[0], "final")
                row[name] = {"recall": summary["recall"], "precision": summary["precision"]}
            print(f"{str(level):>10s} {n:5d} " + " ".join(f"{row[name]['recall']:16.3f}" for name in names))
            report[f"{sweep}/{level}"] = {"n": n, **row}
    # a partial run gets its own file so it can't overwrite the full one
    name = f"sweeps_{args.only_sweep.replace(' ', '_')}.json" if args.only_sweep else "sweeps.json"
    with open(out_dir / name, "w") as f:
        json.dump(report, f, indent=1)


def main():
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    detectors = build_detectors(args)
    if args.sweep:
        run_sweeps(detectors, out_dir, args)
        return
    for data in args.data:
        data_dir = Path(data)
        evaluate_dataset(data_dir.name, load_dataset(data_dir), detectors, out_dir, args)
    print(f"\nresults saved to {out_dir}")


if __name__ == "__main__":
    main()
