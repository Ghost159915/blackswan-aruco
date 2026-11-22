import sys
from pathlib import Path

import numpy as np

# running from scripts/ hides the project root, so add it for "src" imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.metrics import evaluate


def square(x, y, side):
    return np.array([[x, y], [x + side, y], [x + side, y + side], [x, y + side]], dtype=np.float64)


def marker(corners, marker_id, score=1.0):
    return {"corners": corners, "id": marker_id, "score": score}


def check(name, got, expected, tol=1e-3):
    ok = bool(np.allclose(got, expected, atol=tol, equal_nan=True))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: got {np.round(got, 4)}, expected {expected}")
    return ok


def counts(result):
    return [result["tp"], result["fp"], result["fn"]]


def test_45_of_50():
    labels = [marker(square((i % 10) * 50, (i // 10) * 50, 20), i) for i in range(50)]
    hits = [marker(labels[i]["corners"], i) for i in range(45)]
    ghosts = [marker(square(1000 + 50 * i, 1000, 20), 0) for i in range(5)]
    r = evaluate([(hits + ghosts, labels)])
    return [check("45 of 50 precision", r["precision"], 0.9),
            check("45 of 50 recall", r["recall"], 0.9)]


def test_wrong_start_corner():
    label = square(0, 0, 100)
    pred = np.roll(label, -1, axis=0)  # same square, listed from TR
    images = [([marker(pred, 3)], [marker(label, 3)])]
    return [check("TR start, candidate error", evaluate(images, "candidate")["err_median_px"], 0.0),
            check("TR start, final error", evaluate(images, "final")["err_median_px"], 100.0)]


def test_duplicate():
    preds = [marker(square(2, 0, 100), 3, 0.9), marker(square(1, 0, 100), 3, 0.8)]
    r = evaluate([(preds, [marker(square(0, 0, 100), 3)])])
    return [check("duplicate tp/fp/fn", counts(r), [1, 1, 0])]


def test_wrong_id():
    label = square(0, 0, 100)
    images = [([marker(label, 5)], [marker(label, 3)])]
    return [check("wrong id, candidate tp/fp/fn", counts(evaluate(images, "candidate")), [1, 0, 0]),
            check("wrong id, final tp/fp/fn", counts(evaluate(images, "final")), [0, 1, 1])]


def test_shift():
    label = square(0, 0, 100)
    r = evaluate([([marker(label + 0.5, 3)], [marker(label, 3)])])
    return [check("shift offset", r["mean_offset_px"], [0.5, 0.5]),
            check("shift perimeter ratio", r["mean_perimeter_ratio"], 1.0),
            check("shift error", r["err_median_px"], 0.7071)]


def test_shrink():
    label = square(0, 0, 100)
    r = evaluate([([marker(square(0.3, 0.3, 99.4), 3)], [marker(label, 3)])])
    return [check("shrink offset", r["mean_offset_px"], [0.0, 0.0]),
            check("shrink perimeter ratio", r["mean_perimeter_ratio"], 0.994)]


def test_no_predictions():
    r = evaluate([([], [marker(square(0, 0, 100), 3)])])
    return [check("empty precision", r["precision"], float("nan")),
            check("empty recall", r["recall"], 0.0)]


def main():
    results = (test_45_of_50() + test_wrong_start_corner() + test_duplicate()
               + test_wrong_id() + test_shift() + test_shrink() + test_no_predictions())
    print(f"\n{sum(results)}/{len(results)} checks passed")


if __name__ == "__main__":
    main()