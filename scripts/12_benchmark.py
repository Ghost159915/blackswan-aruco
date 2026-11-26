import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

# running from scripts/ hides the project root, so add it for "src" imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detectors.cnn import half_precision, pick_device
from src.models.markernet import MarkerNet
from src.settings import settings

SIZES = [(480, 640), (720, 1280), (1088, 1920)]  # 1080 rounded up to a multiple of 32
YOLOV8N_GFLOPS = 8.7  # at 640x640, the usual yardstick for edge boards


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--onnx", default=None, help="write an onnx file for tensorrt, e.g. outputs/markernet.onnx")
    parser.add_argument("--model", nargs="*", default=[], help="time an untrained variant, e.g. block=repvgg act=silu")
    return parser.parse_args()


def sync(device):
    # gpu calls return before the work is done, so wait or the clock lies
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def latency(model, x, device, runs, half):
    with half_precision(device, half):
        for _ in range(3):
            model(x)  # warm up
        sync(device)
        start = time.perf_counter()
        for _ in range(runs):
            model(x)
        sync(device)
    return (time.perf_counter() - start) * 1000 / runs


def main():
    args = parse_args()
    device = torch.device(args.device) if args.device else pick_device()
    if args.weights:
        checkpoint = torch.load(args.weights, map_location="cpu")
        # rebuild the network the weights were trained with
        model = MarkerNet(**checkpoint.get("model_args", {}))
        model.load_state_dict(checkpoint["model"])
    else:
        # speed doesn't depend on the weights, so any variant can be timed before training it
        model = MarkerNet(**settings(args.model))
    print(f"network: {model.args}")
    # time what would be deployed: repvgg merged into plain convs
    model.eval().deploy()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params / 1e6:.2f} M ({n_params * 4 / 1e6:.1f} MB as float32)")

    print(f"\n{'input':>11s} {'GFLOPs':>8s} {'x yolov8n':>10s}")
    for h, w in SIZES:
        with FlopCounterMode(display=False) as counter:
            model(torch.zeros(1, 1, h, w))
        gflops = counter.get_total_flops() / 1e9
        print(f"{w:5d}x{h:<5d} {gflops:8.1f} {gflops / YOLOV8N_GFLOPS:10.1f}")

    model.to(device)
    print(f"\nnetwork only, on {device} (no image loading, no corner clean-up)")
    print(f"{'input':>11s} {'float32 ms':>11s} {'fps':>6s}" + (f" {'float16 ms':>11s} {'fps':>6s}" if device.type == "cuda" else ""))
    for h, w in SIZES:
        x = torch.zeros(1, 1, h, w, device=device)
        ms = latency(model, x, device, args.runs, half=False)
        line = f"{w:5d}x{h:<5d} {ms:11.1f} {1000 / ms:6.1f}"
        if device.type == "cuda":
            ms16 = latency(model, x, device, args.runs, half=True)
            line += f" {ms16:11.1f} {1000 / ms16:6.1f}"
        print(line)

    if args.onnx:
        # needs: pip install onnx onnxscript
        Path(args.onnx).parent.mkdir(parents=True, exist_ok=True)
        model.cpu()
        torch.onnx.export(model, (torch.zeros(1, 1, 720, 1280),), args.onnx, input_names=["image"],
                          output_names=["centre", "corner", "quad", "sub"],
                          dynamic_axes={"image": {2: "height", 3: "width"}})
        print(f"\nsaved {args.onnx}")


if __name__ == "__main__":
    main()
