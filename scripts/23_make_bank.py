import argparse
import json
import multiprocessing
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# running from scripts/ hides the project root, so add it for "src" imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.bank import KINDS, NEEDS_PHOTOS, SEED, draw, draw_chunk, open_kind, pack, read_scene
from src.data.scene import load_backgrounds
from src.settings import settings

CHUNK = 250  # scenes a worker draws before it reports back


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kinds", nargs="+", default=["base=40000", "page=12000", "small=12000"],
                        help=f"kind=number of scenes; kinds: {', '.join(KINDS)}")
    parser.add_argument("--size", type=int, default=512, help="must match --size in 09_train.py")
    parser.add_argument("--out", default="data/bank")
    parser.add_argument("--workers", type=int, default=6, help="0 draws in this process, for testing")
    parser.add_argument("--backgrounds", default=None, help="folder of photos, e.g. coco val2017, for the photo kind")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--force", action="store_true", help="draw again even if the kind is already there")
    parser.add_argument("--check", type=int, default=20, help="scenes per kind drawn again and compared with the bank")
    return parser.parse_args()


def plain(value):
    # json can't store tuples as tuples or numpy numbers
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return "unknown"


def build(kind, count, args):
    folder = Path(args.out) / kind
    folder.mkdir(parents=True, exist_ok=True)
    recipe = {"kind": kind, "scenes": count, "size": args.size, "seed": args.seed,
              "backgrounds": args.backgrounds if kind in NEEDS_PHOTOS else None,
              "settings": {key: plain(value) for key, value in KINDS[kind][1].items()}}
    meta_path = folder / "meta.json"
    if meta_path.exists() and not args.force:
        with open(meta_path) as f:
            old = json.load(f)
        if all(old.get(key) == value for key, value in recipe.items()):
            print(f"{kind}: already there, {count} scenes")
            return
    # the meta file is written last, so a build that was cut short is never taken for a finished one
    meta_path.unlink(missing_ok=True)
    path = folder / "images.npy"
    print(f"{kind}: {count} scenes of {args.size} px, {count * args.size ** 2 / 1e9:.1f} GB -> {folder}", flush=True)
    np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(count, args.size, args.size)).flush()
    photos = args.backgrounds if kind in NEEDS_PHOTOS else None
    jobs = [(kind, start, min(start + CHUNK, count), args.size, args.seed, str(path), photos)
            for start in range(0, count, CHUNK)]
    drawn, start_time = {}, time.time()
    if args.workers > 0:
        # spawn, not fork: the same on windows, mac and linux
        with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
            for n, (start, scenes) in enumerate(pool.imap_unordered(draw_chunk, jobs), 1):
                drawn[start] = scenes
                if n % 20 == 0 or n == len(jobs):
                    rate = min(n * CHUNK, count) / (time.time() - start_time)
                    print(f"  {min(n * CHUNK, count):6d} of {count}, {rate:.0f} scenes a second", flush=True)
    else:
        for job in jobs:
            start, scenes = draw_chunk(job)
            drawn[start] = scenes
    scenes = [scene for start in sorted(drawn) for scene in drawn[start]]
    marks = pack(scenes)
    np.savez(folder / "labels.npz", **marks)
    meta = dict(recipe, markers=int(marks["kept"].sum()), ignored=int((~marks["kept"]).sum()), commit=git_commit(),
                opencv=cv2.__version__, numpy=np.__version__, minutes=round((time.time() - start_time) / 60, 1))
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1)
    print(f"{kind}: done in {meta['minutes']} min, {meta['markers']} markers, {meta['ignored']} ignored")


def check(kind, args):
    # a few scenes drawn again must match the bank exactly, picture and labels
    bank = open_kind(Path(args.out) / kind)
    meta = bank["meta"]
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    photos = load_backgrounds(meta["backgrounds"]) if meta["backgrounds"] else None
    rng = np.random.default_rng(0)
    for index in rng.choice(meta["scenes"], size=min(args.check, meta["scenes"]), replace=False):
        image, labels, ignored = draw(kind, int(index), meta["size"], meta["seed"], dictionary, photos)
        stored, stored_labels, stored_ignored = read_scene(bank, int(index))
        same = np.array_equal(image, stored)
        same = same and len(labels) == len(stored_labels) and len(ignored) == len(stored_ignored)
        same = same and all(np.array_equal(a["corners"], b["corners"]) and a["id"] == b["id"]
                            for a, b in zip(labels + ignored, stored_labels + stored_ignored))
        if not same:
            raise RuntimeError(f"{kind}: scene {index} in the bank is not what the generator draws now")
    print(f"{kind}: {min(args.check, meta['scenes'])} scenes drawn again match the bank")


def main():
    args = parse_args()
    kinds = settings(args.kinds)
    unknown = set(kinds) - set(KINDS)
    if unknown:
        raise ValueError(f"no bank kind called {sorted(unknown)}; there are: {', '.join(KINDS)}")
    for kind, count in kinds.items():
        if kind in NEEDS_PHOTOS and not args.backgrounds:
            print(f"{kind}: skipped, it needs --backgrounds with a folder of photos")
            continue
        build(kind, int(count), args)
        if args.check:
            check(kind, args)


if __name__ == "__main__":
    main()
