from math import comb

import numpy as np

from src.evaluation.metrics import align_start_corner, corner_error, evaluate, match, side_length


def edge_distance(corners, width, height):
    # same convention as opencv's minDistanceToBorder check
    corners = np.asarray(corners)
    x, y = corners[:, 0], corners[:, 1]
    return float(np.min([x, y, width - 1 - x, height - 1 - y]))


def label_table(results, shapes, level, max_norm_error=None):
    # one row per label: its properties and whether this detector found it
    check_id = level == "final"
    rows = []
    for (preds, labels), (height, width) in zip(results, shapes):
        pairs, _, _ = match(preds, labels, check_id=check_id)
        found = {}
        for p, l in pairs:
            pred, label = preds[p]["corners"], labels[l]["corners"]
            if not check_id:
                pred = align_start_corner(pred, label)
            found[l] = corner_error(pred, label) / side_length(label)
        for i, label in enumerate(labels):
            side = side_length(label["corners"])
            ok = i in found
            # strict: a quad that sits on the marker but is the wrong size or shape doesn't count
            if ok and max_norm_error is not None:
                ok = found[i] <= max_norm_error
            rows.append({"side": side, "edge_rel": edge_distance(label["corners"], width, height) / side,
                         "tilt": label.get("tilt", 0.0), "occluded": label.get("occluded", 0.0), "found": ok})
    return rows


def recall_by_bin(rows, key, edges):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        found = [r["found"] for r in rows if lo <= r[key] < hi]
        n = len(found)
        recall = sum(found) / n if n else float("nan")
        se = float(np.sqrt(recall * (1 - recall) / n)) if n else float("nan")
        out.append({"bin": f"{lo:g}-{hi:g}", "n": n, "recall": recall, "se": se})
    return out


def paired(rows_a, rows_b):
    # both detectors saw the same markers, so only the ones they disagree on carry information
    a = np.array([r["found"] for r in rows_a])
    b = np.array([r["found"] for r in rows_b])
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    # exact sign test: how often would a fair coin split n this unevenly?
    k = min(only_a, only_b)
    p_value = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {"both": int((a & b).sum()), "only_a": only_a, "only_b": only_b,
            "neither": int((~a & ~b).sum()), "p_value": p_value}


def pr_curve(results, level, thresholds):
    # rerun the scoring with the weak detections removed, one threshold at a time
    points = []
    for threshold in thresholds:
        kept = [([p for p in preds if p["score"] >= threshold], labels) for preds, labels in results]
        summary = evaluate(kept, level=level)
        points.append({"threshold": float(threshold), "precision": summary["precision"],
                       "recall": summary["recall"], "tp": summary["tp"], "fp": summary["fp"]})
    return points


def recall_with_se(summary):
    n = summary["tp"] + summary["fn"]
    recall = summary["recall"]
    return recall, float(np.sqrt(recall * (1 - recall) / n)) if n else float("nan")
