import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

# running from scripts/ hides the project root, so add it for "src" imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.bank import BankStream
from src.data.scene import CLEAN, TRAIN, make_scene
from src.data.stream import SceneStream
from src.detectors.cnn import CNNDetector, half_precision, pick_device
from src.evaluation.metrics import evaluate
from src.evaluation.visualise import preview
from src.models.losses import total_loss
from src.models.markernet import MarkerNet
from src.settings import settings

VAL_SEED = 2001  # never used for training or for the test sets
N_PREVIEW = 4  # validation scenes drawn for tensorboard, 2 clean and 2 hard


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="runs/v0")
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--backgrounds", default=None, help="folder of photos, e.g. coco val2017")
    parser.add_argument("--val-every", type=int, default=1000)
    parser.add_argument("--val-scenes", type=int, default=80)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", action="store_true")
    # key=value pairs, e.g. --model se=true widths=16,32,64,128 (plain pairs survive powershell, json doesn't)
    parser.add_argument("--model", nargs="*", default=[], help="network settings, e.g. se=true fpn=false")
    parser.add_argument("--data", nargs="*", default=[], help="training-scene changes, e.g. cast_shadow=0.3")
    parser.add_argument("--bank", default=None, help="folder from 23_make_bank.py: scenes are read from it, not drawn")
    parser.add_argument("--mix", nargs="*", default=[], help="share of each bank kind, e.g. base=0.75 page=0.25")
    parser.add_argument("--quad-gain", type=float, default=5.0)
    parser.add_argument("--ema", type=float, default=0.0, help="keep a smoothed copy of the weights, e.g. 0.999; 0 = off")
    return parser.parse_args()


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return "unknown"


def lr_at(step, total, base, warmup=300):
    if step < warmup:
        return base * (step + 1) / warmup
    # cosine: big steps early, small careful steps at the end
    progress = (step - warmup) / max(1, total - warmup)
    return base * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress)))


def make_val_set(n_scenes, size):
    # fixed scenes, half hard and half clean, so every validation is comparable
    rng = np.random.default_rng(VAL_SEED)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    scenes = []
    for i in range(n_scenes):
        cfg = dict(TRAIN if i % 2 else CLEAN, cut=0.0, n_markers=(1, 5), side=(16.0, 0.4 * size))
        image, labels, _ = make_scene(rng, dictionary, size, size, cfg)
        scenes.append((image, labels))
    return scenes


def validate(model, device, scenes):
    # no polish here, so the corner error shown is the network's own
    detector = CNNDetector(model=model, device=device, polish=None, read_ids=True)
    results = [(detector.detect(image), labels) for image, labels in scenes]
    found = evaluate(results, level="candidate")
    read = evaluate(results, level="final")
    model.train()
    return {"recall": found["recall"], "precision": found["precision"], "err_px": found["err_median_px"],
            "err_p95_px": found["err_p95_px"], "read_recall": read["recall"]}


def draw_preview(model, device, scenes, writer, step, out):
    picture = preview(CNNDetector(model=model, device=device, polish=None), scenes)
    cv2.imwrite(str(out / "preview.png"), picture)
    # tensorboard wants rgb, opencv draws bgr
    writer.add_image("val/preview", cv2.cvtColor(picture, cv2.COLOR_BGR2RGB), step, dataformats="HWC")
    model.train()


def f1(metrics):
    p, r = metrics["precision"], metrics["recall"]
    if not (p > 0 and r > 0):
        return 0.0
    return 2 * p * r / (p + r)


def save(path, model, ema, optimizer, step, best):
    # "model" is what gets evaluated: the smoothed copy when ema is on
    checkpoint = {"model": (ema.module if ema else model).state_dict(), "model_args": model.args,
                  "optimizer": optimizer.state_dict(), "step": step, "best": best}
    if ema:
        checkpoint["train_model"] = model.state_dict()  # the raw weights, to carry on training from
        checkpoint["ema"] = ema.state_dict()
    torch.save(checkpoint, path)


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device) if args.device else pick_device()
    print(f"device: {device}")

    model_args = settings(args.model)
    data_changes = settings(args.data)
    unknown = set(data_changes) - set(TRAIN)
    if unknown:
        # a typo would otherwise train on the default scenes without a word
        raise ValueError(f"no scene setting called {sorted(unknown)}")
    for key, value in data_changes.items():
        # cast_kinds=edge has no comma but must still be a list
        if isinstance(TRAIN[key], (tuple, list)) and not isinstance(value, list):
            data_changes[key] = [value]
    if args.bank and data_changes:
        # the change would otherwise be ignored without a word
        raise ValueError("--data changes how scenes are drawn, and a bank is already drawn: use --mix instead")
    checkpoint = None
    if args.resume and (out / "last.pt").exists():
        checkpoint = torch.load(out / "last.pt", map_location="cpu")
        # the network must be rebuilt exactly as it was saved
        model_args = checkpoint.get("model_args", {})
    model = MarkerNet(**model_args).to(device)
    print(f"network: {model.args}, {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters")
    if data_changes:
        print(f"training scenes changed: {data_changes}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    # a running average of recent weights: often a little better than the last step's weights
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema), use_buffers=True) if args.ema else None
    start, best = 0, 0.0
    if checkpoint is not None:
        model.load_state_dict(checkpoint.get("train_model", checkpoint["model"]))
        if ema and "ema" in checkpoint:
            ema.load_state_dict(checkpoint["ema"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start, best = checkpoint["step"], checkpoint["best"]
        print(f"resumed from step {start}, best f1 {best:.3f}")

    # a new seed after a resume, otherwise the same scenes would come round again
    if args.bank:
        stream = BankStream(args.bank, args.size, seed=args.seed + start, mix=settings(args.mix))
        print(f"scenes read from {args.bank}: {stream.describe()}")
    else:
        stream = SceneStream(args.size, seed=args.seed + start, cfg=dict(TRAIN, **data_changes),
                             background_dir=args.backgrounds)
    # everything needed to repeat this run, next to its weights
    config = {"command": " ".join(sys.argv), "commit": git_commit(), "args": vars(args), "network": model.args,
              "scene_changes": data_changes, "torch": torch.__version__, "opencv": cv2.__version__,
              "bank": stream.meta if args.bank else None}
    with open(out / ("config_resumed.json" if start else "config.json"), "w") as f:
        json.dump(config, f, indent=1)
    loader = DataLoader(stream, batch_size=args.batch, num_workers=args.workers,
                        persistent_workers=args.workers > 0, pin_memory=device.type == "cuda")
    val_scenes = make_val_set(args.val_scenes, args.size)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    log_path = out / "log.csv"
    new_log = not log_path.exists()
    log_file = open(log_path, "a", newline="")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(["step", "lr", "loss", "centre", "corner", "quad", "sub",
                      "recall", "precision", "err_px", "err_p95_px", "read_recall"])
    # purge_step: after a resume, drop anything logged past the checkpoint so the curves don't double back
    writer = SummaryWriter(str(out), purge_step=start if start else None)
    print(f"live view: tensorboard --logdir {out.parent}  then open http://localhost:6006")

    model.train()
    running, t0 = {}, time.time()
    for step, (images, target) in enumerate(loader, start=start):
        if step >= args.steps:
            break
        lr = lr_at(step, args.steps, args.lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        images = images.to(device, non_blocking=True)
        target = {k: v.to(device, non_blocking=True) for k, v in target.items()}
        with half_precision(device, use_amp):
            output = model(images)
        # the loss runs in full precision: half floats are too coarse for log()
        loss, parts = total_loss({k: v.float() for k, v in output.items()}, target, args.quad_gain)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        scaler.step(optimizer)
        scaler.update()
        if ema:
            ema.update_parameters(model)

        # smoothed so the printed numbers don't jump with every batch
        for name, value in {"loss": loss, **parts}.items():
            running[name] = 0.98 * running.get(name, value.item()) + 0.02 * value.item()
        done = step + 1
        if done % 50 == 0:
            rate = 50 / (time.time() - t0)
            t0 = time.time()
            print(f"step {done:6d}  lr {lr:.5f}  loss {running['loss']:.3f}  centre {running['centre']:.3f}  "
                  f"corner {running['corner']:.3f}  quad {running['quad']:.3f}  sub {running['sub']:.3f}  {rate:.1f} it/s",
                  flush=True)
            for name, value in running.items():
                writer.add_scalar(f"loss/{name}", value, done)
            writer.add_scalar("train/lr", lr, done)
            writer.add_scalar("train/steps_per_s", rate, done)
        if done % args.val_every == 0 or done == args.steps:
            judged = ema.module if ema else model
            metrics = validate(judged, device, val_scenes)
            print(f"  val: recall {metrics['recall']:.3f}  precision {metrics['precision']:.3f}  "
                  f"corner err {metrics['err_px']:.2f} px (p95 {metrics['err_p95_px']:.2f})  "
                  f"read {metrics['read_recall']:.3f}", flush=True)
            log.writerow([done, lr] + [running[k] for k in ("loss", "centre", "corner", "quad", "sub")]
                         + [metrics[k] for k in ("recall", "precision", "err_px", "err_p95_px", "read_recall")])
            log_file.flush()
            for name, value in metrics.items():
                writer.add_scalar(f"val/{name}", value, done)
            draw_preview(judged, device, val_scenes[:N_PREVIEW], writer, done, out)
            writer.flush()
            save(out / "last.pt", model, ema, optimizer, done, max(best, f1(metrics)))
            if f1(metrics) >= best:
                best = f1(metrics)
                save(out / "best.pt", model, ema, optimizer, done, best)
            t0 = time.time()
    log_file.close()
    writer.close()
    print(f"done, best val f1 {best:.3f}, weights in {out}")


if __name__ == "__main__":
    main()
