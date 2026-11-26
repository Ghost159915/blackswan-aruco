import cv2
import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from src.data.scene import TRAIN, load_backgrounds, make_scene
from src.data.targets import encode, to_input


class SceneStream(IterableDataset):
    # an endless supply of fresh training scenes, so the network never sees the same image twice
    def __init__(self, size, seed, cfg=TRAIN, background_dir=None):
        self.size, self.seed, self.cfg, self.background_dir = size, seed, cfg, background_dir

    def __iter__(self):
        info = get_worker_info()
        worker = info.id if info else 0
        # every worker gets its own stream of random numbers
        rng = np.random.default_rng([self.seed, worker])
        # the loader already runs one process per core
        cv2.setNumThreads(0)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        backgrounds = load_backgrounds(self.background_dir) if self.background_dir else None
        while True:
            image, labels, ignored = make_scene(rng, dictionary, self.size, self.size, self.cfg, backgrounds)
            target = encode(labels, ignored, self.size, self.size)
            yield torch.from_numpy(to_input(image))[None], {k: torch.from_numpy(v) for k, v in target.items()}
