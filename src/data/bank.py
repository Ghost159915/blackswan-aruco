import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from src.data.scene import TRAIN, load_backgrounds, make_scene
from src.data.targets import encode, to_input

# what v1 trains on: v0's scenes plus thrown shadows. every kind below is this with one thing changed
BASE = dict(TRAIN, cast_shadow=0.3)
# name -> (its own number in the seed, settings): one kind for each gap the live test found in the training scenes
KINDS = {
    "base": (0, BASE),
    # markers set close together on a white page: a printed sheet, a board, a phone screen
    "page": (1, dict(BASE, page=1.0)),
    # small markers on their own; training used to start at 14 px. under 10 px the reader starts getting ids wrong
    "small": (2, dict(BASE, side=(10.0, 28.0))),
    # the base recipe on photos, against the junk quads real backgrounds give; needs a folder of photos
    "photo": (3, BASE),
    # larger than training has seen: the network finds nothing from about 270 px
    "large": (4, dict(BASE, side=(180.0, 420.0), n_markers=(1, 2))),
    # every picture a little soft, as a real lens leaves it: 0.9 px on the macbook camera
    "soft": (5, dict(BASE, lens_blur=(0.5, 1.3))),
}
NEEDS_PHOTOS = ("photo",)
SEED = 4001  # training uses 1, 2, 3; test sets 1000+; validation 2001; sweeps 3000
_photos = {}  # folder -> list of files, so a worker lists the folder once


def draw(kind, index, size, seed, dictionary, backgrounds=None):
    number, cfg = KINDS[kind]
    # every scene has its own seed, so a bank comes out the same in any order and with any number of workers
    rng = np.random.default_rng([seed, number, index])
    return make_scene(rng, dictionary, size, size, cfg, backgrounds)


def draw_chunk(job):
    # one worker's share: its scenes go straight into the shared file, the labels come back
    kind, start, stop, size, seed, path, background_dir = job
    cv2.setNumThreads(0)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    if background_dir and background_dir not in _photos:
        _photos[background_dir] = load_backgrounds(background_dir)
    images = np.load(path, mmap_mode="r+")
    scenes = []
    for index in range(start, stop):
        image, labels, ignored = draw(kind, index, size, seed, dictionary, _photos.get(background_dir))
        images[index] = image
        scenes.append((labels, ignored))
    images.flush()
    return start, scenes


def pack(scenes):
    # [(labels, ignored)] in scene order -> flat arrays with one row per marker, in the order they were drawn
    rows = [(i, record, kept) for i, (labels, ignored) in enumerate(scenes)
            for kept, group in ((True, labels), (False, ignored)) for record in group]
    return {
        "scene": np.array([i for i, _, _ in rows], dtype=np.int32),
        "corners": np.array([record["corners"] for _, record, _ in rows], dtype=np.float64).reshape(-1, 4, 2),
        "id": np.array([record["id"] for _, record, _ in rows], dtype=np.int16),
        "kept": np.array([kept for _, _, kept in rows], dtype=bool),  # false = cut off or squashed, ignored in training
        "tilt": np.array([record["tilt"] for _, record, _ in rows], dtype=np.float32),
        "occluded": np.array([record["occluded"] for _, record, _ in rows], dtype=np.float32),
    }


def read_meta(folder):
    path = Path(folder) / "meta.json"
    if not path.exists():
        raise FileNotFoundError(f"no finished bank in {folder}: build it with scripts/23_make_bank.py")
    with open(path) as f:
        return json.load(f)


def open_kind(folder):
    folder = Path(folder)
    meta = read_meta(folder)
    marks = np.load(folder / "labels.npz")
    # rows are in scene order, so each scene's markers are one slice
    starts = np.searchsorted(marks["scene"], np.arange(meta["scenes"] + 1))
    return {"meta": meta, "images": np.load(folder / "images.npy", mmap_mode="r"), "starts": starts,
            "corners": marks["corners"], "id": marks["id"], "kept": marks["kept"]}


def read_scene(bank, index):
    labels, ignored = [], []
    for row in range(bank["starts"][index], bank["starts"][index + 1]):
        record = {"corners": bank["corners"][row], "id": int(bank["id"][row])}
        (labels if bank["kept"][row] else ignored).append(record)
    # a copy, so nothing can write back into the file
    return np.array(bank["images"][index]), labels, ignored


def turned(image, labels, ignored, quarter_turns):
    # the whole scene turned on its side: still a scene the generator could have drawn, so one drawing does for four
    if quarter_turns == 0:
        return image, labels, ignored
    last = image.shape[0] - 1

    def turn(corners):
        for _ in range(quarter_turns):
            # np.rot90 turns anticlockwise: the pixel at column x, row y lands at column y, row last - x
            corners = np.stack([corners[:, 1], last - corners[:, 0]], axis=1)
        return corners

    image = np.ascontiguousarray(np.rot90(image, quarter_turns))
    return (image, [dict(record, corners=turn(record["corners"])) for record in labels],
            [dict(record, corners=turn(record["corners"])) for record in ignored])


class BankStream(IterableDataset):
    # training scenes read from disk instead of drawn; the processor drawing scenes was the limit, not the gpu
    def __init__(self, root, size, seed, mix=None, turns=True):
        self.root, self.size, self.seed, self.turns = Path(root), size, seed, turns
        self.mix = {kind: float(share) for kind, share in (mix or {"base": 1.0}).items()}
        self.meta = {kind: read_meta(self.root / kind) for kind in self.mix}
        for kind, meta in self.meta.items():
            if meta["size"] != size:
                raise ValueError(f"bank kind {kind!r} holds {meta['size']} px scenes, training asked for {size} px")

    def describe(self):
        total = sum(self.mix.values())
        scenes = {kind: self.meta[kind]["scenes"] for kind in self.mix}
        return ", ".join(f"{kind} {share / total:.0%} of {scenes[kind]} scenes" for kind, share in self.mix.items())

    def __iter__(self):
        info = get_worker_info()
        worker, n_workers = (info.id, info.num_workers) if info else (0, 1)
        # every worker gets its own stream of random numbers
        rng = np.random.default_rng([self.seed, worker])
        cv2.setNumThreads(0)
        kinds = list(self.mix)
        share = np.array([self.mix[kind] for kind in kinds])
        share = share / share.sum()
        banks = [open_kind(self.root / kind) for kind in kinds]
        # each worker walks its own part of every kind, in a new order on every pass
        mine = [np.arange(worker, len(bank["images"]), n_workers) for bank in banks]
        mine = [part if len(part) else np.arange(len(bank["images"])) for part, bank in zip(mine, banks)]
        order, at = [rng.permutation(part) for part in mine], [0] * len(kinds)
        while True:
            k = int(rng.choice(len(kinds), p=share))
            if at[k] == len(order[k]):
                order[k], at[k] = rng.permutation(mine[k]), 0
            image, labels, ignored = read_scene(banks[k], int(order[k][at[k]]))
            at[k] += 1
            if self.turns:
                image, labels, ignored = turned(image, labels, ignored, int(rng.integers(4)))
            target = encode(labels, ignored, self.size, self.size)
            yield torch.from_numpy(to_input(image))[None], {k: torch.from_numpy(v) for k, v in target.items()}
