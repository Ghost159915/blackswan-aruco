import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# running from scripts/ hides the project root, so add it for "src" imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.decoding.decoder import all_rotations, dictionary_bits
from src.decoding.polish import polish_edges, side_of
from src.decoding.soft import read_soft
from src.detectors.cnn import CNNDetector, read_marker
from src.detectors.opencv_variants import VARIANTS, make

ORANGE, GREEN, GREY, RED, WHITE = (0, 140, 255), (0, 200, 0), (150, 150, 150), (0, 0, 255), (255, 255, 255)  # bgr
# reader -> (function, also try the rough corners when the polished ones can't be read)
READERS = {"soft": (read_soft, True), "adaptive": (read_marker, False)}
# key -> something that makes the picture worse, to see which detector copes
EFFECTS = {"b": "blur", "n": "noise", "d": "dark half", "k": "blinds"}
# the network only finds markers up to about 240 px wide (it trained on 14 to 220 px), so the "big markers" key
# also shows it the picture at half and quarter size
SCALES = [1.0, 0.5, 0.25]
WINDOW = "aruco live: opencv (left), cnn (right)"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="runs/v0/best.pt")
    parser.add_argument("--camera", type=int, default=0, help="camera number; try 1 if 0 opens the wrong one")
    parser.add_argument("--res", type=int, nargs=2, default=[1280, 720], metavar=("W", "H"), help="size asked of the camera")
    parser.add_argument("--image", nargs="+", default=None, help="run on saved pictures instead of the camera")
    parser.add_argument("--reader", default="soft", choices=list(READERS))
    parser.add_argument("--big", action="store_true", help="start with the big-marker passes on (key p)")
    parser.add_argument("--opencv", default="opencv_border0", choices=list(VARIANTS))
    parser.add_argument("--device", default=None, help="cpu, mps or cuda; left out, the best one there is")
    parser.add_argument("--record", default=None, help="save what the window shows, e.g. outputs/live/demo.mp4")
    parser.add_argument("--show-width", type=int, default=1440, help="width of the window in px")
    parser.add_argument("--out", default="outputs/live")
    return parser.parse_args()


def degrade(grey, effects, rng):
    if not effects:
        return grey
    out = grey.astype(np.float32)
    h, w = out.shape
    if "dark half" in effects:
        # a hard shadow edge down the middle of the picture
        out[:, :w // 2] *= 0.35
    if "blinds" in effects:
        # slanted stripes with slightly soft edges, like light through blind slats
        ys, xs = np.ogrid[0:h, 0:w]
        stripes = (((xs + ys) // 24) % 2 == 0).astype(np.float32)
        out *= 1.0 - 0.55 * cv2.GaussianBlur(stripes, (0, 0), 1.0)
    if "blur" in effects:
        out = cv2.GaussianBlur(out, (0, 0), 2.5)
    if "noise" in effects:
        out += rng.normal(0, 15, size=out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def find(detector, grey, big):
    # the detector was built with polish and reading off, so these are the network's rough corners
    markers = []
    for scale in (SCALES if big else SCALES[:1]):
        small = grey if scale == 1.0 else cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        for marker in detector.detect(small):
            # back to full-size px; pixel centres sit at whole numbers, hence the half-pixel shift
            marker["corners"] = (marker["corners"] + 0.5) / scale - 0.5
            markers.append(marker)
    return markers


def read_cnn(detector, grey, reader, reference, big=False):
    read, try_raw = READERS[reader]
    markers = find(detector, grey, big)
    for marker in markers:
        raw = marker["corners"]
        polished = polish_edges(grey, raw)
        marker["corners"] = polished
        for corners in ((polished, raw) if try_raw else (polished,)):
            result = read(grey, corners, reference)
            if result is not None:
                # the reader says how many quarter turns off we are, so put the real top-left first
                marker["id"], marker["corners"] = result[0], np.roll(corners, result[1], axis=0)
                break
    # the same marker can turn up at two sizes of the picture: keep one, a read one before an unread one
    kept = []
    for marker in sorted(markers, key=lambda m: (m["id"] >= 0, m["score"]), reverse=True):
        centre, side = marker["corners"].mean(axis=0), side_of(marker["corners"])
        if all(np.linalg.norm(centre - k["corners"].mean(axis=0)) > 0.5 * min(side, side_of(k["corners"])) for k in kept):
            kept.append(marker)
    return kept


def put(view, words, origin, colour, scale=0.7):
    # a dark outline first, so the words show on any background
    cv2.putText(view, words, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(view, words, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 2, cv2.LINE_AA)


def draw(grey, markers, colour, title):
    view = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
    for marker in markers:
        quad = np.round(marker["corners"]).astype(np.int32)
        if marker["id"] < 0:
            # found but not read
            cv2.polylines(view, [quad], True, GREY, 1, cv2.LINE_AA)
            continue
        cv2.polylines(view, [quad], True, colour, 2, cv2.LINE_AA)
        # a dot on the marker's own top-left corner shows which way up it was read
        cv2.circle(view, (int(quad[0][0]), int(quad[0][1])), 5, RED, -1, cv2.LINE_AA)
        # the id goes above the marker, or below it when there's no room, so the pattern stays visible
        x, top, bottom = int(quad[:, 0].min()), int(quad[:, 1].min()), int(quad[:, 1].max())
        put(view, str(marker["id"]), (x, top - 8 if top > 60 else bottom + 24), colour)
    put(view, title, (12, 30), colour)
    return view


def ids_of(markers):
    return sorted(m["id"] for m in markers if m["id"] >= 0)


def process(frame, detector, opencv, reference, reader, effects, rng, big=False):
    grey = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    grey = degrade(grey, effects, rng)
    start = time.perf_counter()
    by_opencv = opencv.detect(grey)
    middle = time.perf_counter()
    by_cnn = read_cnn(detector, grey, reader, reference, big)
    end = time.perf_counter()
    ms = [(middle - start) * 1000, (end - middle) * 1000]
    unread = sum(m["id"] < 0 for m in by_cnn)
    left = draw(grey, by_opencv, ORANGE, f"opencv: {len(ids_of(by_opencv))} read, {ms[0]:.0f} ms")
    right = draw(grey, by_cnn, GREEN, f"cnn + {reader} reader: {len(ids_of(by_cnn))} read, {unread} found only, {ms[1]:.0f} ms")
    return np.hstack([left, right]), ids_of(by_opencv), ids_of(by_cnn), ms


def with_bar(view, reader, effects, big, show_width):
    # shrink to fit the screen, then a strip underneath with the keys
    scale = show_width / view.shape[1]
    view = cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    bar = np.zeros((36, view.shape[1], 3), dtype=np.uint8)
    on = ", ".join(sorted(effects)) or "none"
    keys = "  ".join(f"{key} {name}" for key, name in EFFECTS.items())
    put(bar, f"r reader ({reader})   p big markers ({'on' if big else 'off'})   {keys}   c clear   s save   q quit   |   on: {on}",
        (10, 24), WHITE, 0.5)
    return np.vstack([view, bar])


def run_images(args, detector, opencv, reference, rng, out):
    for i, path in enumerate(args.image):
        frame = cv2.imread(path)
        if frame is None:
            raise FileNotFoundError(path)
        view, ids_opencv, ids_cnn, ms = process(frame, detector, opencv, reference, args.reader, set(), rng, args.big)
        # numbered, so two pictures with the same name don't overwrite each other
        target = out / f"{i:02d}_{Path(path).stem}_view.png"
        cv2.imwrite(str(target), view)
        print(f"{path}: opencv read {ids_opencv} in {ms[0]:.0f} ms, cnn read {ids_cnn} in {ms[1]:.0f} ms -> {target}")


def run_camera(args, detector, opencv, reference, rng, out):
    camera = cv2.VideoCapture(args.camera)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.res[0])
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.res[1])
    if not camera.isOpened():
        raise SystemExit(f"camera {args.camera} didn't open. on a mac: allow the terminal under "
                         "system settings > privacy & security > camera, then start the terminal again")
    reader, effects, big = args.reader, set(), args.big
    frames, missed, saved, writer = 0, 0, 0, None
    totals = np.zeros(4)  # markers read by opencv, by the cnn, ms opencv, ms cnn
    print("keys (click the window first): " + ", ".join(f"{k} = {v}" for k, v in EFFECTS.items())
          + ", r = switch reader, p = big markers, c = clear, s = save this frame, q = quit")
    print("without p, a marker wider than about 240 px in the picture is not found: hold it further away or press p")
    while True:
        ok, frame = camera.read()
        if not ok:
            # the first frames can be empty while the camera wakes up
            missed += 1
            if missed > 100:
                raise SystemExit("the camera opened but gave no pictures. check the camera permission, or try --camera 1")
            time.sleep(0.05)
            continue
        missed = 0
        view, ids_opencv, ids_cnn, ms = process(frame, detector, opencv, reference, reader, effects, rng, big)
        shown = with_bar(view, reader, effects, big, args.show_width)
        frames += 1
        totals += [len(ids_opencv), len(ids_cnn), ms[0], ms[1]]
        if frames == 1:
            print(f"camera gives {frame.shape[1]}x{frame.shape[0]} px")
        if args.record:
            if writer is None:
                Path(args.record).parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), 20, (shown.shape[1], shown.shape[0]))
            writer.write(shown)
        cv2.imshow(WINDOW, shown)
        key = chr(cv2.waitKey(1) & 0xFF)
        if key in ("q", "\x1b"):
            break
        if key == "r":
            reader = [name for name in READERS if name != reader][0]
        elif key == "p":
            big = not big
        elif key == "c":
            effects.clear()
        elif key in EFFECTS:
            # press again to switch it off
            effects ^= {EFFECTS[key]}
        elif key == "s":
            stamp = f"{time.strftime('%Y%m%d-%H%M%S')}_{saved:03d}"
            # the frame as the camera gave it, for labelling later, and what the window showed
            cv2.imwrite(str(out / f"{stamp}_frame.png"), frame)
            cv2.imwrite(str(out / f"{stamp}_view.png"), shown)
            saved += 1
            print(f"saved {stamp}: opencv read {ids_opencv}, cnn ({reader}{', big on' if big else ''}) read {ids_cnn}, "
                  f"effects {sorted(effects) or 'none'}")
    camera.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    if frames:
        mean = totals / frames
        print(f"{frames} frames, {saved} saved to {out}")
        print(f"markers read per frame: opencv {mean[0]:.2f}, cnn {mean[1]:.2f}")
        print(f"time per frame: opencv {mean[2]:.0f} ms, cnn {mean[3]:.0f} ms (this machine only, says nothing about a jetson)")


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # polish and reading happen here, so the reader can be switched while it runs
    detector = CNNDetector(args.weights, device=args.device, polish=None, read_ids=False)
    print(f"weights {args.weights} on {detector.device}")
    opencv = make(args.opencv)
    reference = all_rotations(dictionary_bits(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)))
    rng = np.random.default_rng(0)
    if args.image:
        run_images(args, detector, opencv, reference, rng, out)
    else:
        run_camera(args, detector, opencv, reference, rng, out)


if __name__ == "__main__":
    main()
