import numpy as np


def as_corners(points):
    corners = np.asarray(points, dtype=np.float64)
    if corners.shape != (4, 2):
        raise ValueError(f"expected corners of shape (4, 2), got {corners.shape}")
    return corners


def corner_error(pred, label):
    # mean distance over the 4 corners, in px
    pred, label = as_corners(pred), as_corners(label)
    return float(np.linalg.norm(pred - label, axis=1).mean())


def align_start_corner(pred, label):
    # candidate level: nothing decoded yet, so any corner could be the start
    pred = as_corners(pred)
    rotations = [np.roll(pred, r, axis=0) for r in range(4)]
    errors = [corner_error(rot, label) for rot in rotations]
    return rotations[int(np.argmin(errors))]


def signed_offset(pred, label):
    # mean (dx, dy) arrow from label to pred; catches shifts, blind to shrinks
    pred, label = as_corners(pred), as_corners(label)
    return (pred - label).mean(axis=0)


def perimeter(corners):
    corners = as_corners(corners)
    edges = np.roll(corners, -1, axis=0) - corners  # TL->TR, TR->BR, BR->BL, BL->TL
    return float(np.linalg.norm(edges, axis=1).sum())


def perimeter_ratio(pred, label):
    # < 1 means the prediction shrank, > 1 means it grew
    return perimeter(pred) / perimeter(label)


def centre(corners):
    return as_corners(corners).mean(axis=0)


def side_length(corners):
    return perimeter(corners) / 4.0


def nearest_free_label(pred, labels, free, check_id):
    pred_centre = centre(pred["corners"])
    best, best_dist = None, np.inf
    for i in sorted(free):
        label = labels[i]
        if check_id and pred["id"] != label["id"]:
            continue
        dist = float(np.linalg.norm(pred_centre - centre(label["corners"])))
        # loose gate: only asks "same marker?", accuracy is scored separately
        if dist < 0.5 * side_length(label["corners"]) and dist < best_dist:
            best, best_dist = i, dist
    return best


def match(preds, labels, check_id=False):
    # greedy: most confident first, each claims its nearest free label
    order = sorted(range(len(preds)), key=lambda i: preds[i]["score"], reverse=True)
    free = set(range(len(labels)))
    pairs = []
    for p in order:
        best = nearest_free_label(preds[p], labels, free, check_id)
        if best is not None:
            free.remove(best)
            pairs.append((p, best))
    matched = {p for p, _ in pairs}
    unmatched_preds = [p for p in range(len(preds)) if p not in matched]
    unmatched_labels = sorted(free)
    return pairs, unmatched_preds, unmatched_labels


def safe_ratio(top, bottom):
    return top / bottom if bottom > 0 else float("nan")


def percentile(values, q):
    return float(np.percentile(values, q)) if values else float("nan")


def evaluate(images, level="final"):
    # images: list of (preds, labels) per image; counts are pooled over all of them
    if level not in ("candidate", "final"):
        raise ValueError(f"level must be 'candidate' or 'final', got {level!r}")
    check_id = level == "final"
    tp = fp = fn = 0
    errors, norm_errors, offsets, ratios = [], [], [], []
    for preds, labels in images:
        pairs, extra_preds, missed_labels = match(preds, labels, check_id)
        tp += len(pairs)
        fp += len(extra_preds)
        fn += len(missed_labels)
        for p, l in pairs:
            pred, label = preds[p]["corners"], labels[l]["corners"]
            if not check_id:
                pred = align_start_corner(pred, label)
            err = corner_error(pred, label)
            errors.append(err)
            norm_errors.append(err / side_length(label))
            offsets.append(signed_offset(pred, label))
            ratios.append(perimeter_ratio(pred, label))
    return {
        "level": level,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": safe_ratio(tp, tp + fp),
        "recall": safe_ratio(tp, tp + fn),
        "err_median_px": percentile(errors, 50),
        "err_p95_px": percentile(errors, 95),
        "err_median_norm": percentile(norm_errors, 50),
        "mean_offset_px": np.mean(offsets, axis=0) if offsets else np.full(2, np.nan),
        "mean_perimeter_ratio": float(np.mean(ratios)) if ratios else float("nan"),
    }
