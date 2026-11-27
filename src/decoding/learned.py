import numpy as np
import torch
from torch import nn

from src.decoding.decoder import CELLS
from src.decoding.reader import unwarp_with_margin
from src.decoding.soft import MAX_BORDER, MAX_COST, MIN_MARGIN

CROP_CELL = 4  # px per cell in the crop; a 10 px marker has 1.7 px a cell, so 4 loses nothing
CROP_MARGIN = 1  # cells of quiet zone kept round the marker
GRID = CELLS + 2 * CROP_MARGIN  # 8 cells across the crop
CROP = GRID * CROP_CELL  # 32 px
FLOOR = 8.0  # grey levels: a flat patch is not stretched into a pattern
# starting values; the training script picks its own on held-out crops and stores them with the weights
SETTINGS = {"min_score": 0.5, "max_cost": MAX_COST, "min_margin": MIN_MARGIN, "max_border": MAX_BORDER}


def crop(image, corners):
    return unwarp_with_margin(image, corners, CROP_CELL, CROP_MARGIN)  # (32, 32) uint8


def normalise(crops):
    # (n, 32, 32) uint8 tensor -> float, each crop centred on its median and scaled by its spread
    x = crops.float().flatten(1)
    mid = x.median(dim=1, keepdim=True).values
    spread = x.std(dim=1, keepdim=True).clamp(min=FLOOR)
    return ((x - mid) / spread).view(-1, 1, CROP, CROP)


def block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class ReaderNet(nn.Module):
    # 32x32 crop -> how white each of its 8x8 cells is, and how sure it is that the crop is a marker at all
    def __init__(self, width=16):
        super().__init__()
        w = width
        # each output cell sees about 31 px, the whole crop, so it can make up for corners a little off
        self.body = nn.Sequential(block(1, w), block(w, w), block(w, 2 * w, 2), block(2 * w, 2 * w),
                                  block(2 * w, 4 * w, 2), block(4 * w, 4 * w), block(4 * w, 4 * w))
        self.cells = nn.Conv2d(4 * w, 1, 1)
        self.score = nn.Linear(4 * w, 1)

    def forward(self, x):
        f = self.body(x)
        return self.cells(f)[:, 0], self.score(f.mean(dim=(2, 3)))[:, 0]  # (n, 8, 8) and (n,) logits


def border_sums(cells):
    # cells: (n, 6, 6) whiteness; the 20 outer cells are black on a real marker
    return cells.sum(axis=(1, 2)) - cells[:, 1:-1, 1:-1].sum(axis=(1, 2))


def decode(whiteness, scores, reference, settings=SETTINGS):
    # whiteness: (n, 8, 8) in 0..1, scores: (n,) in 0..1; returns ids (-1 = not read), turns, costs
    cells = whiteness[:, CROP_MARGIN:CROP_MARGIN + CELLS, CROP_MARGIN:CROP_MARGIN + CELLS]
    inner = cells[:, 1:-1, 1:-1]
    # the same soft match as soft.match_soft, for many crops at once
    cost = np.abs(reference.astype(np.float32)[None] - inner[:, None, None]).sum(axis=(3, 4))  # (n, ids, 4)
    flat = cost.reshape(len(cost), -1)
    order = np.argsort(flat, axis=1)
    best = np.take_along_axis(flat, order[:, :1], axis=1)[:, 0]
    runner_up = np.take_along_axis(flat, order[:, 1:2], axis=1)[:, 0]
    ok = (best <= settings["max_cost"]) & (runner_up - best >= settings["min_margin"])
    ok &= (border_sums(cells) <= settings["max_border"]) & (scores >= settings["min_score"])
    ids, turns = np.divmod(order[:, 0], reference.shape[1])
    return np.where(ok, ids, -1), turns, best


class LearnedReader:
    def __init__(self, weights, reference, device="cpu", **changes):
        checkpoint = torch.load(weights, map_location="cpu")
        self.net = ReaderNet(**checkpoint.get("net_args", {}))
        self.net.load_state_dict(checkpoint["model"])
        self.device = torch.device(device)
        self.net.to(self.device).eval()
        self.reference = reference
        self.settings = dict(SETTINGS, **checkpoint.get("read_settings", {}), **changes)

    @torch.no_grad()
    def whiteness(self, crops):
        # crops: (n, 32, 32) uint8 -> (n, 8, 8) whiteness and (n,) marker scores, both 0..1
        x = normalise(torch.from_numpy(np.ascontiguousarray(crops))).to(self.device)
        cells, score = self.net(x)
        return torch.sigmoid(cells).cpu().numpy(), torch.sigmoid(score).cpu().numpy()

    def read_many(self, image, quads):
        if not len(quads):
            return []
        whiteness, scores = self.whiteness(np.stack([crop(image, q) for q in quads]))
        ids, turns, costs = decode(whiteness, scores, self.reference, self.settings)
        return [None if i < 0 else (int(i), int(t), float(c)) for i, t, c in zip(ids, turns, costs)]

    def read(self, image, corners):
        return self.read_many(image, [corners])[0]  # (id, turns, cost) or None, like read_soft
