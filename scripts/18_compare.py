import argparse
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

DATASETS = ["dev_clean", "dev_hard", "dev_shadow"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="run names with results in outputs/eval/<run>/")
    parser.add_argument("--baseline", required=True, help="the run every other run is compared with")
    parser.add_argument("--noise", default=None, help="a repeat of the baseline with another seed, to show the noise")
    parser.add_argument("--eval-dir", default="outputs/eval")
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--out", default=None, help="also write the table to this markdown file")
    return parser.parse_args()


def load(eval_dir, run, dataset):
    path = Path(eval_dir) / run / f"{dataset}.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f).get("cnn/final")


def sign_test(only_a, only_b):
    # how often would a fair coin split the disagreements this unevenly?
    n = only_a + only_b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n)


def compare(run, base):
    # same markers in the same order, so only the ones the two runs disagree on carry information
    a, b = np.array(run["found"]), np.array(base["found"])
    only_run, only_base = int((a & ~b).sum()), int((~a & b).sum())
    return only_run, only_base, sign_test(only_run, only_base)


def main():
    args = parse_args()
    lines = [f"Final-level recall on the dev sets, compared with `{args.baseline}` on the same markers.",
             "`+a/-b`: markers only this run found / only the baseline found. p: sign test on those.", ""]
    header = "| run | " + " | ".join(f"{d} | vs base" for d in args.datasets) + " | strict, median err (dev_hard) |"
    lines += [header, "|" + "---|" * (2 * len(args.datasets) + 2)]
    for run in args.runs:
        cells = []
        for dataset in args.datasets:
            result, base = load(args.eval_dir, run, dataset), load(args.eval_dir, args.baseline, dataset)
            if result is None:
                cells += ["missing", ""]
                continue
            cells.append(f"{result['recall']:.3f} ± {result['recall_se']:.3f}")
            if run == args.baseline or base is None:
                cells.append("")
            else:
                only_run, only_base, p = compare(result, base)
                delta = result["recall"] - base["recall"]
                cells.append(f"{delta:+.3f} (+{only_run}/-{only_base}, p={p:.3f})")
        hard = load(args.eval_dir, run, "dev_hard")
        extra = f"{hard['strict_recall']:.3f}, {hard['err_median_px']:.2f} px" if hard else ""
        name = f"**{run}**" if run == args.baseline else run
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {extra} |")
    if args.noise:
        lines += ["", f"`{args.noise}` is the baseline again with another seed: any difference smaller than its own "
                      "is likely noise."]
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
