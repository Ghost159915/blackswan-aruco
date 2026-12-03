import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

# running from scripts/ hides the project root, so add it for "src" imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.scene import CLEAN, TRAIN, load_backgrounds, make_scene

CANVAS_W, CANVAS_H = 1280, 720
# every marker fully in view, so a miss is the detector's fault and not the label's
FAIR = {"cut": 0.0, "n_markers": (6, 6), "side": (20.0, 200.0)}

# what the first live test showed the other sets lack (27 nov). both get the blur measured on a real camera,
# and every marker in view is labelled: a marker left unlabelled would count as a false alarm when read
REAL_LENS = {"lens_blur": (0.7, 1.1), "min_edge": 4.0, "max_tilt": 50.0, "cut": 0.0}
# a white page of markers set close together, the smallest from 8 px: a printed sheet, a phone screen
PAGES = dict(REAL_LENS, page=1.0, page_side=(8.0, 48.0))
# markers on their own, below the 20 px where the other sets start
SMALL = dict(REAL_LENS, n_markers=(6, 6), side=(8.0, 20.0))

# name -> (seed, settings); seeds 1000+ are reserved for test data
SETS = {
    # sharp, evenly lit markers on busy backgrounds: is anything broken?
    "test_clean": (1001, dict(CLEAN, **FAIR)),
    # everything the training generator can throw at it, all at once
    "test_hard": (1002, dict(TRAIN, **FAIR)),
    # sharp markers pushed right up to the frame, about 300 per edge_rel bin
    "test_edge": (1003, dict(CLEAN, **FAIR, near_frame=1.0)),
    # sharp markers, each with a shadow thrown across it; blinds and dapple are never seen in training
    "test_shadow": (1004, dict(CLEAN, **FAIR, cast_shadow=1.0)),
    # 1005 and 1105 belong to the pose sets (16_pose.py)
    "test_page": (1006, dict(CLEAN, **PAGES)),
    "test_small": (1007, dict(CLEAN, **SMALL)),
    # dev_clean's recipe on real photos only, never used in training: junk quads from real backgrounds
    "test_photo": (1008, dict(CLEAN, **FAIR, photo_share=1.0)),
    # development sets: same recipes, new seeds. every decision is made on these, the test sets only report
    "dev_clean": (1101, dict(CLEAN, **FAIR)),
    "dev_hard": (1102, dict(TRAIN, **FAIR)),
    "dev_edge": (1103, dict(CLEAN, **FAIR, near_frame=1.0)),
    "dev_shadow": (1104, dict(CLEAN, **FAIR, cast_shadow=1.0)),
    "dev_page": (1106, dict(CLEAN, **PAGES)),
    "dev_small": (1107, dict(CLEAN, **SMALL)),
    "dev_photo": (1108, dict(CLEAN, **FAIR, photo_share=1.0)),
}
# only these sets use --backgrounds, each its own half of the held-out photos
PHOTOS = {"test_photo": "test", "dev_photo": "dev"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=int, default=300)
    parser.add_argument("--backgrounds", default=None, help="held-out photos with dev/ and test/ inside, for the photo sets only")
    parser.add_argument("--only", nargs="+", default=None, choices=list(SETS))
    return parser.parse_args()


def plain(value):
    # json can't store numpy arrays or numpy numbers
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def main():
    args = parse_args()
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for name, (seed, cfg) in SETS.items():
        if args.only and name not in args.only:
            continue
        photo_dir, backgrounds = None, None
        if name in PHOTOS:
            if not args.backgrounds:
                print(f"{name}: skipped, it needs --backgrounds")
                continue
            photo_dir = Path(args.backgrounds) / PHOTOS[name]
            backgrounds = load_backgrounds(photo_dir)
            if not backgrounds:
                raise SystemExit(f"no photos in {photo_dir}")
        rng = np.random.default_rng(seed)
        out_dir = Path("data") / name
        (out_dir / "images").mkdir(parents=True, exist_ok=True)
        labels, unlabelled = {}, 0
        for i in range(args.images):
            image, markers, ignored = make_scene(rng, dictionary, CANVAS_H, CANVAS_W, cfg, backgrounds)
            unlabelled += len(ignored)
            file_name = f"{i:05d}.png"
            # png is lossless, jpeg would smear the edges we measure
            cv2.imwrite(str(out_dir / "images" / file_name), image)
            labels[file_name] = [{key: plain(value) for key, value in m.items()} for m in markers]
        n_markers = sum(len(m) for m in labels.values())
        # the seed alone doesn't define the data, so the settings are saved next to it
        meta = {"seed": seed, "n_images": args.images, "n_markers": n_markers, "canvas": [CANVAS_W, CANVAS_H],
                "backgrounds": str(photo_dir) if photo_dir else "procedural", "opencv": cv2.__version__,
                "settings": {key: plain(value) for key, value in cfg.items()}}
        with open(out_dir / "labels.json", "w") as f:
            json.dump({"meta": meta, "images": labels}, f, indent=1)
        print(f"{name}: {args.images} images, {n_markers} markers -> {out_dir}")
        if unlabelled and cfg["cut"] == 0:
            # in view but not in the labels: reading one would be scored as a false alarm
            print(f"  warning: {unlabelled} markers are in the pictures without a label")


if __name__ == "__main__":
    main()
