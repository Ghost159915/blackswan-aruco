import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

# running from scripts/ hides the project root, so add it for "src" imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.decoding.decoder import all_rotations, dictionary_bits, match_bits, read_cells, unwarp
from src.decoding.polish import polish_edges
from src.decoding.reader import read_cells_adaptive
from src.decoding.soft import border_of, cell_whiteness, read_soft
from src.detectors.opencv_variants import make
from src.evaluation.metrics import side_length

NUDGES = [0.25, 0.5, 1.0]  # px of noise on each corner's x and y, like 06_corner_noise.py
MAX_BORDER_WRONG = 4  # same as read_marker in src/detectors/cnn.py
BASELINE = "adaptive"  # today's default reader, every other row is paired against it
# settings tried by --tune
COSTS = [1.5, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5]
MARGINS = [0.75, 1.0, 1.25, 1.5, 1.75]


def hard_reader(cells_from, max_wrong):
    # round every cell to black or white, check the border, allow max_wrong wrong bits
    def read(image, corners, reference):
        cells = cells_from(image, corners)
        if int(border_of(cells).sum()) > MAX_BORDER_WRONG:
            return None
        return match_bits(cells[1:-1, 1:-1], reference, max_wrong=max_wrong)
    return read


READERS = {
    "one cut-off": hard_reader(lambda image, corners: read_cells(unwarp(image, corners)), 1),
    "adaptive": hard_reader(read_cells_adaptive, 1),
    "adaptive, 0 wrong bits": hard_reader(read_cells_adaptive, 0),  # C14
    "adaptive, 2 wrong bits": hard_reader(read_cells_adaptive, 2),
    "soft": read_soft,
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", nargs="*", default=["data/dev_hard", "data/dev_shadow"])
    parser.add_argument("--weights", default=None, help="also read the corners this checkpoint finds")
    parser.add_argument("--background", type=int, default=12, help="random non-marker squares per image")
    parser.add_argument("--tune", action="store_true", help="choose the soft reader's settings instead")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="outputs/readers")
    return parser.parse_args()


def background_quads(rng, shape, labels, n):
    # random squares that touch no marker: whatever a reader accepts here is a false alarm
    h, w = shape
    centres = [np.mean(l["corners"], axis=0) for l in labels]
    sides = [side_length(l["corners"]) for l in labels]
    quads = []
    for _ in range(50 * n):
        if len(quads) == n:
            break
        side = float(np.exp(rng.uniform(np.log(20), np.log(min(200, min(h, w) / 4)))))
        centre = rng.uniform([side, side], [w - side, h - side])
        if any(np.linalg.norm(centre - c) < s + side for c, s in zip(centres, sides)):
            continue
        angle = rng.uniform(0, 2 * np.pi)
        turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        quads.append(np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * side / 2 @ turn.T + centre)
    return quads


def candidates(image, labels, rng, opencv, cnn, n_background, quick=False):
    # every source of corners for one image: {name: [corner sets to try in order, per candidate]}
    true = [np.array(l["corners"], dtype=np.float64) for l in labels]
    out = {"true corners": [[c] for c in true]}
    if not quick:
        for sigma in NUDGES:
            # the same nudge for every reader, so they can be compared marker by marker
            out[f"nudged {sigma} px"] = [[c + rng.normal(0, sigma, size=(4, 2))] for c in true]
        # accepted and rejected squares: how far would opencv get with our readers? (C23)
        out["opencv squares"] = [[m["corners"]] for m in opencv.detect(image)]
        if cnn is not None:
            raw = [m["corners"] for m in cnn.detect(image)]
            polished = [polish_edges(image, c) for c in raw]
            out["cnn, raw"] = [[c] for c in raw]
            out["cnn, polished"] = [[c] for c in polished]
            out["cnn, polished then raw"] = [[p, r] for p, r in zip(polished, raw)]  # C35
    out["background"] = [[q] for q in background_quads(rng, image.shape, labels, n_background)]
    return out


def tally(readers, image, labels, tries_list, reference):
    # every reader reads every candidate; a read counts when a marker with that id sits under it
    centres = np.array([np.mean(l["corners"], axis=0) for l in labels]).reshape(-1, 2)
    reach = np.array([0.5 * side_length(l["corners"]) for l in labels])
    ids = np.array([l["id"] for l in labels])
    out = {}
    for name, read in readers.items():
        found, false_alarms = np.zeros(len(labels), dtype=bool), 0
        for tries in tries_list:
            for corners in tries:
                result = read(image, corners, reference)
                if result is not None:
                    break
            if result is None:
                continue
            near = np.linalg.norm(centres - np.mean(corners, axis=0), axis=1) < reach
            on = np.nonzero(near & (ids == result[0]))[0]
            if len(on):
                found[on[0]] = True
            else:
                # a wrong id on a marker, or any id on the background
                false_alarms += 1
        out[name] = (found, false_alarms)
    return out


def run(data_dir, names, readers, reference, args, cnn=None, quick=False):
    rng = np.random.default_rng(args.seed)
    opencv = make("opencv_border0", keep_rejected=True)
    with open(data_dir / "labels.json") as f:
        dataset = json.load(f)["images"]
    rows = {}  # (source, reader) -> [found flag per marker, false alarms, candidates]
    for name in names or sorted(dataset):
        labels = dataset[name]
        image = cv2.imread(str(data_dir / "images" / name), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(data_dir / "images" / name)
        for source, tries_list in candidates(image, labels, rng, opencv, cnn, args.background, quick).items():
            for reader, (found, false_alarms) in tally(readers, image, labels, tries_list, reference).items():
                row = rows.setdefault((source, reader), [[], 0, 0])
                row[0].extend(found.tolist())
                row[1] += false_alarms
                row[2] += len(tries_list)
    return rows


def report(rows):
    print(f"{'corners':24s} {'reader':24s} {'read':>13s} {'vs ' + BASELINE:>12s} {'false alarms':>13s} {'candidates':>11s}")
    for (source, reader), (found, false_alarms, n) in rows.items():
        found, base = np.array(found), np.array(rows[(source, BASELINE)][0])
        # only the markers the two readers disagree on carry information
        paired = f"+{int((found & ~base).sum())}/-{int((~found & base).sum())}"
        read = f"{found.mean():.3f} ({int(found.sum())})"
        if source == "background":
            read = paired = ""  # nothing to find there
        elif reader == BASELINE:
            paired = ""
        print(f"{source:24s} {reader:24s} {read:>13s} {paired:>12s} {false_alarms:13d} {n:11d}")


def tune(args, reference):
    # choose on the first half of each set's images, check on the second half
    grid = {f"soft {c} {m}": (lambda image, corners, ref, c=c, m=m: read_soft(image, corners, ref, c, m))
            for c in COSTS for m in MARGINS}
    readers = {BASELINE: READERS[BASELINE], **grid}
    totals = [{name: np.zeros(3, dtype=int) for name in readers} for _ in range(2)]  # read, wrong ids, junk accepted
    sizes = [np.zeros(2, dtype=int), np.zeros(2, dtype=int)]  # markers, background squares
    for data in args.data:
        with open(Path(data) / "labels.json") as f:
            names = sorted(json.load(f)["images"])
        for half, part in enumerate((names[:len(names) // 2], names[len(names) // 2:])):
            rows = run(Path(data), part, readers, reference, args, quick=True)  # true corners and background only
            for name in readers:
                found, wrong, _ = rows[("true corners", name)]
                totals[half][name] += [sum(found), wrong, rows[("background", name)][1]]
            sizes[half] += [len(rows[("true corners", BASELINE)][0]), rows[("background", BASELINE)][2]]
    base = totals[0][BASELINE]
    # no more wrong ids than today's reader, and a tenth of its false alarms on background
    allowed = [name for name in grid if totals[0][name][1] <= base[1] and totals[0][name][2] <= max(2, base[2] // 10)]
    best = max(allowed, key=lambda name: totals[0][name][0])
    print(f"chosen on the first half: {best} (max cost, min margin)")
    for half, title in enumerate(("first half ", "second half")):
        n_markers, n_squares = sizes[half]
        for name in (BASELINE, best):
            read, wrong, junk = totals[half][name]
            print(f"  {title} {name:16s} read {read / n_markers:.3f} ({read} of {n_markers})  wrong ids {wrong}  "
                  f"background accepted {junk} of {n_squares}")


def check_rounding(data_dir, n_images=20):
    # the soft reader's cells, rounded, must be the adaptive reader's cells: one way of looking, two ways of deciding
    with open(data_dir / "labels.json") as f:
        dataset = json.load(f)["images"]
    same = total = 0
    for name in sorted(dataset)[:n_images]:
        image = cv2.imread(str(data_dir / "images" / name), cv2.IMREAD_GRAYSCALE)
        for label in dataset[name]:
            same += np.array_equal(cell_whiteness(image, label["corners"]) > 0.5, read_cells_adaptive(image, label["corners"]))
            total += 1
    print(f"soft cells rounded = adaptive cells on {same} of {total} markers")


def main():
    args = parse_args()
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    reference = all_rotations(dictionary_bits(dictionary))
    check_rounding(Path(args.data[0]))
    if args.tune:
        return tune(args, reference)
    cnn = None
    if args.weights:
        # needs torch; everything else in this script runs without it
        from src.detectors.cnn import CNNDetector
        cnn = CNNDetector(args.weights, polish=None, read_ids=False)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for data in args.data:
        data_dir = Path(data)
        rows = run(data_dir, None, READERS, reference, args, cnn)
        n = len(rows[("true corners", BASELINE)][0])
        print(f"\n=== {data_dir.name}: {n} markers ===")
        report(rows)
        saved = {}
        for (source, reader), (found, false_alarms, n_candidates) in rows.items():
            saved.setdefault(source, {})[reader] = {"found": found, "false_alarms": false_alarms,
                                                    "candidates": n_candidates}
        with open(out_dir / f"{data_dir.name}.json", "w") as f:
            json.dump(saved, f)
    print(f"\nper-marker results saved to {out_dir}")


if __name__ == "__main__":
    sys.exit(main())
