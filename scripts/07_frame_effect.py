import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

# running from scripts/ hides the project root, so add it for "src" imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detectors.opencv_variants import OpenCVVariant
from src.evaluation.metrics import evaluate, match, side_length

DATA_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/synthetic_v1")
WINDOWS = (3, 13, 23)  # opencv's default adaptive threshold windows
BORDER_RULE = 3  # opencv's default minDistanceToBorder, px
GROUP_RATE = 0.125  # opencv's default minMarkerDistanceRate


def load(data_dir):
    with open(data_dir / "labels.json") as f:
        labels = json.load(f)["images"]
    images = {name: cv2.imread(str(data_dir / "images" / name), cv2.IMREAD_GRAYSCALE) for name in labels}
    return labels, images


def run(detector, labels, images, pad=0):
    results, missed = [], set()
    for name, marks in labels.items():
        image = images[name]
        if pad:
            image = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        preds = detector.detect(image)
        for pred in preds:
            pred["corners"] = pred["corners"] - pad
        results.append((preds, marks))
        missed |= {(name, i) for i in match(preds, marks, check_id=True)[2]}
    return missed, evaluate(results), results


def find_squares(grey):
    # opencv's candidate stage, step for step: threshold, contours, 4-sided convex shapes
    squares = []
    longest = max(grey.shape)
    for window in WINDOWS:
        binary = cv2.adaptiveThreshold(grey, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, window, 7)
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            n = len(contour)
            if n < int(0.03 * longest) or n > int(4.0 * longest):
                continue
            approx = cv2.approxPolyDP(contour, n * 0.03, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            quad = approx.reshape(4, 2).astype(np.float64)
            edges = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
            if edges.min() < n * 0.05:
                continue
            # opencv lists every square clockwise before comparing them
            a, b = quad[1] - quad[0], quad[2] - quad[0]
            if a[0] * b[1] - a[1] * b[0] < 0:
                quad[[1, 3]] = quad[[3, 1]]
            squares.append({"quad": quad, "window": window, "perimeter": float(edges.sum())})
    return squares


def mean_gap(a, b):
    # opencv's getAverageDistance: best of the 4 corner pairings
    return min(np.sqrt(((np.roll(a, -r, axis=0) - b) ** 2).sum(axis=1).mean()) for r in range(4))


def group(squares):
    # opencv's filterTooCloseCandidates: squares lying on top of each other share a group
    squares = sorted(squares, key=lambda s: -s["perimeter"])
    group_of = [-1] * len(squares)
    groups = []
    for i in range(len(squares)):
        for j in range(i + 1, len(squares)):
            if mean_gap(squares[i]["quad"], squares[j]["quad"]) < squares[j]["perimeter"] * GROUP_RATE:
                if group_of[i] < 0 and group_of[j] < 0:
                    group_of[i] = group_of[j] = len(groups)
                    groups.append([i, j])
                elif group_of[i] >= 0 and group_of[j] < 0:
                    group_of[j] = group_of[i]
                    groups[group_of[i]].append(j)
                elif group_of[j] >= 0 and group_of[i] < 0:
                    group_of[i] = group_of[j]
                    groups[group_of[j]].append(i)
        if group_of[i] < 0:
            group_of[i] = len(groups)
            groups.append([i])
    return squares, [sorted(g) for g in groups]


def near_frame(quad, width, height, limit=BORDER_RULE):
    x, y = quad[:, 0], quad[:, 1]
    return bool((x < limit).any() or (y < limit).any() or (x > width - 1 - limit).any() or (y > height - 1 - limit).any())


def explain(labels, images, missed):
    # for every label: does "the biggest square of its group is within 3 px of the frame" predict the miss?
    table = Counter()
    leader_sizes = []
    for name, marks in labels.items():
        height, width = images[name].shape
        squares, groups = group(find_squares(images[name]))
        for i, mark in enumerate(marks):
            corners = np.array(mark["corners"])
            side = side_length(corners)
            own = [n for n, s in enumerate(squares) if mean_gap(s["quad"], corners) < max(2.0, 0.06 * side)]
            if not own:
                verdict = "its own square was never found"
            else:
                members = next(g for g in groups if own[0] in g)
                leader = squares[members[0]]  # biggest first
                if near_frame(leader["quad"], width, height):
                    verdict = "group dropped by the frame rule"
                    leader_sizes.append(leader["perimeter"] / (4 * side))
                else:
                    verdict = "group kept"
            table[(verdict, "missed" if (name, i) in missed else "found")] += 1
    return table, leader_sizes


def main():
    labels, images = load(DATA_DIR)
    print(f"opencv {cv2.__version__}, {DATA_DIR}")
    missed, summary, _ = run(OpenCVVariant(), labels, images)
    print(f"default: {len(missed)} missed, recall {summary['recall']:.4f}")

    print("\n1. the frame rule (minDistanceToBorder), nothing else changed")
    for limit in (0, 1, 3, 10):
        m, s, _ = run(OpenCVVariant(minDistanceToBorder=limit), labels, images)
        print(f"   {limit:2d} px: {len(m):3d} missed, {s['fp']} false positives, median error {s['err_median_px']:.3f} px")

    print("\n2. padding, opencv untouched (edge pixels repeated outwards)")
    for pad in (0, 2, 4, 8, 12, 20):
        m, _, _ = run(OpenCVVariant(), labels, images, pad)
        print(f"   pad {pad:2d} px: {len(m):3d} missed")

    print("\n3. does the rule explain every miss and every hit?")
    table, leader_sizes = explain(labels, images, missed)
    for (verdict, outcome), count in sorted(table.items()):
        print(f"   model: {verdict:32s} opencv: {outcome:6s} {count}")
    if leader_sizes:
        print(f"   the square that got each group dropped is {min(leader_sizes):.2f}x to {max(leader_sizes):.2f}x the marker")

    print("\n4. the 'candidates that failed decoding': what were they?")
    _, _, results = run(OpenCVVariant(keep_rejected=True), labels, images)
    sizes, errors = [], []
    for (name, marks), (preds, _) in zip(labels.items(), results):
        pairs, _, _ = match(preds, marks, check_id=False)
        for p, l in pairs:
            if (name, l) in missed:
                corners = np.array(marks[l]["corners"])
                sizes.append(side_length(preds[p]["corners"]) / side_length(corners))
                errors.append(mean_gap(preds[p]["corners"], corners) / side_length(corners))
    if sizes:
        print(f"   {len(sizes)} rejected squares matched a missed marker under the loose rule")
        print(f"   their size is {min(sizes):.2f}x to {max(sizes):.2f}x the marker, corner error {min(errors):.2f} to {max(errors):.2f} sides")
        print("   so they are white cells inside the pattern, not the marker's outline")
    else:
        print("   none")


if __name__ == "__main__":
    main()
