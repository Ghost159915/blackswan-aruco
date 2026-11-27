import argparse
import json
import math
import multiprocessing
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

# running from scripts/ hides the project root, so add it for "src" imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.reader_crops import BACKGROUND, NEAR_MISS, OPENCV, POSITIVE, RECIPES, make_shard
from src.decoding.decoder import CELLS, all_rotations, dictionary_bits
from src.decoding.learned import CROP_MARGIN, SETTINGS, ReaderNet, decode, normalise

SEED = 5001  # bank 4001, test sets 1000+, validation 2001, sweeps 3000; held-out crops use SEED + 1000
KIND_NAMES = {POSITIVE: "marker", NEAR_MISS: "near miss", BACKGROUND: "background", OPENCV: "opencv square"}
SIDE_BINS = [0, 8, 10, 13, 16, 24, 1e9]
WRONG_COST = 100  # a wrong id or a read on junk counts as much as 100 markers missed
SLACK = 0.005  # share of markers given up for stricter settings: real junk is harder than the held-out crops


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--crops", default="data/reader_crops")
    parser.add_argument("--shards", type=int, default=40, help="training shards to build and use")
    parser.add_argument("--val-shards", type=int, default=2)
    parser.add_argument("--per-shard", type=int, default=5000)
    parser.add_argument("--size", type=int, default=512, help="size of the scenes the crops are cut from")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--out", default="runs/reader")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-minutes", type=float, default=0, help="save and stop after this long; 0 = no limit")
    parser.add_argument("--device", default=None)
    parser.add_argument("--repick", action="store_true", help="only choose new reading settings for --out's weights")
    return parser.parse_args()


def shard_path(folder, split, index):
    return Path(folder) / f"{split}_{index:03d}.npz"


def build_one(job):
    path, seed, index, n_crops, size = job
    cv2.setNumThreads(1)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    arrays = make_shard(seed, index, n_crops, size, dictionary)
    # written under another name first, so a stopped build never leaves half a shard
    part = path.with_suffix(".part.npz")
    np.savez(part, **arrays)
    part.replace(path)
    return path.name


def build(args):
    Path(args.crops).mkdir(parents=True, exist_ok=True)
    jobs = [(shard_path(args.crops, "train", i), args.seed, i, args.per_shard, args.size) for i in range(args.shards)]
    jobs += [(shard_path(args.crops, "val", i), args.seed + 1000, i, args.per_shard, args.size)
             for i in range(args.val_shards)]
    todo = [job for job in jobs if not job[0].exists()]
    if not todo:
        return
    print(f"building {len(todo)} shards of {args.per_shard} crops in {args.crops}")
    start = time.time()
    if args.workers > 0:
        with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
            for n, name in enumerate(pool.imap_unordered(build_one, todo), 1):
                print(f"    {name} ({n} of {len(todo)}, {(time.time() - start) / 60:.1f} min)", flush=True)
    else:
        for n, job in enumerate(todo, 1):
            print(f"    {build_one(job)} ({n} of {len(todo)}, {(time.time() - start) / 60:.1f} min)", flush=True)


def load(folder, split, count):
    parts = [np.load(shard_path(folder, split, i)) for i in range(count)]
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0].files}


def turn(crops, cells, k, flip):
    # the 8 ways to turn and mirror a square; the crop and its cells move together
    if flip:
        crops, cells = crops.flip(-1), cells.flip(-1)
    return torch.rot90(crops, k, (-2, -1)), torch.rot90(cells, k, (-2, -1))


def batch_of(data, index, rng, device):
    crops = torch.from_numpy(data["crops"][index])
    cells = torch.from_numpy(data["cells"][index]).float()
    pick = torch.from_numpy(rng.integers(0, 8, len(index)))
    for t in range(8):
        sel = pick == t
        if sel.any():
            crops[sel], cells[sel] = turn(crops[sel], cells[sel], t % 4, t >= 4)
    marker = torch.from_numpy(data["marker"][index]).float()
    return normalise(crops).to(device), cells.to(device), marker.to(device)


def loss_of(net, x, cells, marker):
    logits, score = net(x)
    inner = logits[:, CROP_MARGIN:CROP_MARGIN + CELLS, CROP_MARGIN:CROP_MARGIN + CELLS]
    # cells only count on real markers; on junk there is nothing to read
    cell_loss = F.binary_cross_entropy_with_logits(inner, cells, reduction="none").mean(dim=(1, 2))
    cell_loss = (cell_loss * marker).sum() / marker.sum().clamp(min=1)
    return cell_loss + F.binary_cross_entropy_with_logits(score, marker), cell_loss


@torch.no_grad()
def predict(net, crops, device, batch=2048):
    whiteness, scores = [], []
    for start in range(0, len(crops), batch):
        x = normalise(torch.from_numpy(crops[start:start + batch])).to(device)
        logits, score = net(x)
        whiteness.append(torch.sigmoid(logits).cpu().numpy())
        scores.append(torch.sigmoid(score).cpu().numpy())
    return np.concatenate(whiteness), np.concatenate(scores)


def true_ids(cells, reference):
    # which id each positive crop holds, from its 6x6 cells
    inner = cells[:, 1:-1, 1:-1].astype(bool)
    match = (reference[None, :, 0] == inner[:, None]).all(axis=(2, 3))  # (n, ids), first turn only
    return np.where(match.any(axis=1), match.argmax(axis=1), -1)


def tally(ids, data, truth):
    positive = data["marker"] == 1
    right = positive & (ids == truth) & (ids >= 0)
    wrong = positive & (ids != truth) & (ids >= 0)
    junk_read = ~positive & (ids >= 0)
    return right, wrong, junk_read


def pick_settings(whiteness, scores, data, reference, truth):
    rows = []
    for min_score in (0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95):
        for max_cost in (1.5, 2.0, 2.5, 3.0, 3.5):
            for min_margin in (1.0, 1.5, 2.0, 2.5, 3.0):
                settings = dict(SETTINGS, min_score=min_score, max_cost=max_cost, min_margin=min_margin)
                ids, _, _ = decode(whiteness, scores, reference, settings)
                right, wrong, junk_read = tally(ids, data, truth)
                rows.append((settings, int(right.sum()), int(wrong.sum() + junk_read.sum())))
    clean = [row for row in rows if row[2] == 0]
    if not clean:
        return max(rows, key=lambda row: row[1] - WRONG_COST * row[2])[0]
    # no mistakes on the held-out crops, then the strictest settings that read nearly as many markers
    # (a looser marker score let a real junk quad through on the live frames)
    most = max(row[1] for row in clean)
    near = [row for row in clean if row[1] >= most - SLACK * int((data["marker"] == 1).sum())]
    return max(near, key=lambda row: (row[0]["min_score"], -row[0]["max_cost"], row[0]["min_margin"]))[0]


def choose(net, val, device):
    reference = all_rotations(dictionary_bits(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)))
    whiteness, scores = predict(net, val["crops"], device)
    truth = true_ids(val["cells"], reference)
    settings = pick_settings(whiteness, scores, val, reference, truth)
    return settings, report(whiteness, scores, val, reference, truth, settings)


def repick(args, out, device):
    # new reading settings for weights already trained; the network itself is left as it is
    checkpoint = torch.load(out / "best.pt", map_location="cpu")
    net = ReaderNet(**checkpoint.get("net_args", {})).to(device)
    net.load_state_dict(checkpoint["model"])
    net.eval()
    settings, text = choose(net, load(args.crops, "val", args.val_shards), device)
    print(text)
    checkpoint["read_settings"] = settings
    torch.save(checkpoint, out / "best.pt")
    (out / "report.txt").write_text(text + "\n")
    if (out / "config.json").exists():
        with open(out / "config.json") as f:
            config = json.load(f)
        with open(out / "config.json", "w") as f:
            json.dump(dict(config, read_settings=settings), f, indent=2)


def report(whiteness, scores, data, reference, truth, settings):
    ids, _, _ = decode(whiteness, scores, reference, settings)
    right, wrong, junk_read = tally(ids, data, truth)
    positive = data["marker"] == 1
    inner = whiteness[:, CROP_MARGIN:CROP_MARGIN + CELLS, CROP_MARGIN:CROP_MARGIN + CELLS]
    cells_right = ((inner > 0.5) == data["cells"].astype(bool)).mean(axis=(1, 2))
    lines = [f"settings: {settings}",
             f"markers {int(positive.sum())}: read {right.sum() / positive.sum():.4f}, wrong ids {int(wrong.sum())}, "
             f"cells right {cells_right[positive].mean():.4f}"]
    for kind, name in KIND_NAMES.items():
        sel = data["kind"] == kind
        if kind != POSITIVE and sel.any():
            lines.append(f"{name} {int(sel.sum())}: read as a marker {int(junk_read[sel].sum())}, "
                         f"score over {settings['min_score']} {(scores[sel] >= settings['min_score']).mean():.4f}")
    lines.append("markers by side: side px, n, read, wrong ids")
    for lo, hi in zip(SIDE_BINS[:-1], SIDE_BINS[1:]):
        sel = positive & (data["side"] >= lo) & (data["side"] < hi)
        if sel.any():
            row = f"{lo:3.0f}-{min(hi, 999):<4.0f} {int(sel.sum()):6d}  {right[sel].mean():.4f}  {int(wrong[sel].sum())}"
            lines.append("    " + row)
    names = list(RECIPES)
    lines.append("markers by recipe: " + ", ".join(
        f"{names[r]} {right[positive & (data['recipe'] == r)].mean():.4f}" for r in range(len(names))
        if (positive & (data["recipe"] == r)).any()))
    return "\n".join(lines)


def save(path, net, optimiser, step, args, settings=None):
    torch.save({"model": net.state_dict(), "optimiser": optimiser.state_dict(), "step": step,
                "net_args": {"width": args.width}, "read_settings": settings or {}, "args": vars(args)}, path)


def main():
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = Path(args.out)
    if args.repick:
        repick(args, out, device)
        return
    build(args)
    if args.build_only:
        return
    torch.manual_seed(args.seed)
    out.mkdir(parents=True, exist_ok=True)
    train, val = load(args.crops, "train", args.shards), load(args.crops, "val", args.val_shards)
    print(f"{len(train['crops'])} training crops ({int(train['marker'].sum())} markers), {len(val['crops'])} held out")
    net = ReaderNet(width=args.width).to(device)
    optimiser = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    step = 0
    if args.resume and (out / "last.pt").exists():
        checkpoint = torch.load(out / "last.pt", map_location="cpu")
        net.load_state_dict(checkpoint["model"])
        optimiser.load_state_dict(checkpoint["optimiser"])
        step = checkpoint["step"]
        print(f"resumed at step {step}")
    print(f"{sum(p.numel() for p in net.parameters())} parameters, on {device}")
    rng = np.random.default_rng([args.seed, step])
    start, losses = time.time(), []
    net.train()
    while step < args.steps:
        # cosine down to zero over the whole run, so stopping and resuming changes nothing
        for group in optimiser.param_groups:
            group["lr"] = args.lr * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        index = rng.integers(0, len(train["crops"]), args.batch)
        loss, cell_loss = loss_of(net, *batch_of(train, index, rng, device))
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        step += 1
        losses.append((loss.item(), cell_loss.item()))
        if step % 200 == 0:
            mean = np.mean(losses, axis=0)
            print(f"step {step}: loss {mean[0]:.4f} (cells {mean[1]:.4f}), {(time.time() - start) / 60:.1f} min",
                  flush=True)
            losses = []
        if step % 1000 == 0 or step == args.steps:
            save(out / "last.pt", net, optimiser, step, args)
        if args.max_minutes and time.time() - start > 60 * args.max_minutes and step < args.steps:
            save(out / "last.pt", net, optimiser, step, args)
            print(f"stopped at step {step} of {args.steps}; run again with --resume")
            return
    net.eval()
    settings, text = choose(net, val, device)
    print(text)
    (out / "report.txt").write_text(text + "\n")
    save(out / "best.pt", net, optimiser, step, args, settings)
    with open(out / "config.json", "w") as f:
        json.dump({"args": vars(args), "read_settings": settings, "torch": torch.__version__,
                   "opencv": cv2.__version__}, f, indent=2)


if __name__ == "__main__":
    main()
