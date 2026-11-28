import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.lines import Line2D

# running from scripts/ hides the project root, so add it for "src" imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detectors import opencv_variants
from src.evaluation.metrics import match

OUT = Path("docs/figures")
# the same colours and look as 14_make_figures.py
ORANGE, AQUA = "#f47230", "#00b894"
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
OPENCV, CNN = "OpenCV, frame rule off", "CNN"

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "axes.edgecolor": GRID,
    "xtick.color": SOFT, "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6, "savefig.dpi": 160,
    "figure.facecolor": "white", "savefig.bbox": "tight",
})

# the detector's history, one change per step: (row in dev_results.json, label under the axis)
STEPS = [("v0", "v0"), ("v1", "v1\n+ shadows\nin training"), ("v2_adaptive", "v2\n+ pages and\nsmall markers"),
         ("v2_learned_r2", "v2 read by\nthe learned\nreader")]
# dev set -> (crop in px, title, what is in it). the frame set is shown whole, its point is where the markers sit
EXAMPLES = {
    "dev_clean": ((640, 360), "clean", "sharp markers on busy backgrounds"),
    "dev_edge": ((1280, 720), "near the frame", "markers pushed up against the frame (whole picture)"),
    "dev_hard": ((640, 360), "hard", "blur, noise, cover and poor light at once"),
    "dev_shadow": ((640, 360), "shadow", "a shadow thrown across every marker"),
    "dev_page": ((640, 360), "pages", "markers set close together on a white page"),
    "dev_small": ((640, 360), "small", "markers of 8 to 20 px"),
}
PAD = 3.0  # px between a marker and its outline


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="docs/figures/data/dev_results.json")
    parser.add_argument("--data", default="data", help="folder with the dev sets from 10_make_testsets.py")
    return parser.parse_args()


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("saved", OUT / name)


def cap(ax, x, y, text):
    # the value, written just above the bar
    ax.annotate(text, (x, y), ha="center", va="bottom", xytext=(0, 3), textcoords="offset points",
                color=INK, fontsize=8.5)


def fig_dev_recall(dev):
    x = np.arange(len(dev["sets"]))
    fig, ax = plt.subplots(figsize=(8.4, 3.7))
    for offset, row, colour, label in ((-0.19, "opencv_border0", ORANGE, OPENCV),
                                       (0.19, "v2_learned_r2", AQUA, "CNN (v2, learned reader)")):
        values = dev["recall"][row]
        ax.bar(x + offset, values, width=0.34, color=colour, label=label)
        for xi, value in zip(x + offset, values):
            cap(ax, xi, value, f"{value:.3f}")
    ax.set_xticks(x, [f"{name}\n{n:,} markers" for name, n in zip(dev["name"], dev["markers"])])
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("found and read with the right id")
    ax.set_title("Markers found and read on the six development sets")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    save(fig, "fig_dev_recall.png")


def fig_dev_steps(dev):
    names = ["dev_hard", "dev_shadow", "dev_page", "dev_small"]
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.6), sharey=True, gridspec_kw={"wspace": 0.07, "hspace": 0.6})
    for ax, name in zip(axes.flat, names):
        i = dev["sets"].index(name)
        opencv = dev["recall"]["opencv_border0"][i]
        ax.axhline(opencv, color=ORANGE, linewidth=1.6)
        ax.annotate(f"OpenCV {opencv:.3f}", (-0.42, opencv), xytext=(0, 3), textcoords="offset points",
                    fontsize=8.5, color=INK)
        values = [dev["recall"][row][i] for row, _ in STEPS]
        points = [(k, value) for k, value in enumerate(values) if value is not None]
        ax.plot(*zip(*points), color=AQUA, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5)
        for (k, value), after in zip(points, points[1:] + [None]):
            # straight above, a label would sit on a rising line, so there it goes up and to the left
            rising = after is not None and after[1] - value > 0.02
            ax.annotate(f"{value:.3f}", (k, value), ha="right" if rising else "center", va="bottom",
                        xytext=(-2 if rising else 0, 6), textcoords="offset points", color=INK, fontsize=8.5)
        if values[0] is None:
            # v0 was never scored on the two newer sets
            ax.text(0, 0.5, "not\nscored", ha="center", va="center", fontsize=8.5, color=SOFT)
        ax.set_xticks(range(len(STEPS)), [label for _, label in STEPS], fontsize=8.5)
        ax.set_xlim(-0.5, len(STEPS) - 0.5)
        ax.set_ylim(0.25, 1.08)
        ax.set_yticks(np.arange(0.4, 1.01, 0.2))
        ax.set_title(dev["name"][i])
        ax.grid(axis="x", visible=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("found and read with the right id")
    handles = [Line2D([], [], color=AQUA, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5,
                      label=CNN),
               Line2D([], [], color=ORANGE, linewidth=1.6, label=OPENCV)]
    fig.legend(handles=handles, fontsize=8.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.01))
    save(fig, "fig_dev_steps.png")


def fig_v0_sweeps(sweeps):
    rows = sweeps["rows"]
    # top to bottom in the file's order, with a gap and a heading between groups
    y, headings, level = [], [], 0.0
    for k, row in enumerate(rows):
        if k == 0 or row["group"] != rows[k - 1]["group"]:
            level -= 0.9 if k else 0.0
            headings.append((level + 0.75, row["group"]))
        y.append(level)
        level -= 1.0
    y = np.array(y)
    opencv = np.array([row["opencv_border0"] for row in rows])
    cnn = np.array([row["cnn"] for row in rows])
    # where the two nearly tie one dot would hide the other, so they are moved apart up and down
    nudge = np.where(np.abs(opencv - cnn) < 0.035, 0.17, 0.0)
    fig, ax = plt.subplots(figsize=(8.8, 7.0))
    ax.hlines(y, opencv, cnn, color="#c9ced4", linewidth=2, zorder=1)
    ax.scatter(opencv, y + nudge, s=70, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=3, label=OPENCV)
    ax.scatter(cnn, y - nudge, s=70, color=AQUA, edgecolor="white", linewidth=1.5, zorder=3, label="CNN (v0)")
    for a, ya, b, yb in zip(opencv, y + nudge, cnn, y - nudge):
        # the lower value is written on the left of its dot, the higher on the right
        (low, y_low), (high, y_high) = sorted([(b, yb), (a, ya)])
        ax.annotate(f"{low:.3f}", (low, y_low), ha="right", va="center", xytext=(-8, 0),
                    textcoords="offset points", color=INK, fontsize=8.5)
        ax.annotate(f"{high:.3f}", (high, y_high), ha="left", va="center", xytext=(8, 0),
                    textcoords="offset points", color=INK, fontsize=8.5)
    # headings and title share a left edge, just outside the longest row label
    left = ax.get_yaxis_transform()
    for yi, text in headings:
        ax.text(-0.34, yi, text, transform=left, fontsize=9, fontweight="bold", color=INK, va="center", ha="left")
    ax.text(-0.34, 1.02, "One condition made worse at a time, everything else clean", transform=ax.transAxes,
            fontsize=10.5, fontweight="bold", color=INK, va="bottom", ha="left")
    ax.set_yticks(y, [row["label"] for row in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.12, 1.12)
    ax.set_ylim(y.min() - 0.7, y.max() + 1.3)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel("found and read with the right id")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.legend(fontsize=8.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.09))
    save(fig, "fig_v0_sweeps.png")


def fig_live_frames(live):
    n = live["markers"]
    x = np.arange(len(n))
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.6), gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.5})
    ax = axes[0]
    for offset, row, colour, label in ((-0.19, "opencv_border0", ORANGE, OPENCV), (0.19, "v0", AQUA, "CNN (v0)")):
        read = live["read"][row]
        ax.bar(x + offset, [r / count for r, count in zip(read, n)], width=0.34, color=colour, label=label)
        for xi, r, count in zip(x + offset, read, n):
            cap(ax, xi, r / count, str(r))
    ax.set_xticks(x, [f"{side}\nn={count}" for side, count in zip(live["side_px"], n)], fontsize=8.5)
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel("marker side, px")
    ax.set_ylabel("share read (number read on the bar)")
    ax.set_title("First live test, by marker side")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.32))

    ax = axes[1]
    total = live["total"]
    rows = [("OpenCV,\nframe rule off", total["opencv_border0"], ORANGE), ("CNN (v0)", total["v0"], AQUA),
            ("CNN trained on pages\nand small markers,\nlearned reader", total["b_page_small_learned"], AQUA)]
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [value for _, value, _ in rows], height=0.3, color=[colour for _, _, colour in rows])
    for yi, (_, value, _) in zip(y, rows):
        ax.annotate(f"{value} of {total['markers']}", (value, yi), ha="left", va="center", xytext=(5, 0),
                    textcoords="offset points", color=INK, fontsize=8.5)
    ax.set_yticks(y, [label for label, _, _ in rows], fontsize=8.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, total["markers"] * 1.24)
    ax.set_xticks([0, 40, 80, 120, total["markers"]])
    ax.set_xlabel("markers read with the right id")
    ax.set_title("The same 37 frames, all sizes")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_live_frames.png")


def typical_picture(folder, detector):
    with open(folder / "labels.json") as f:
        labels = {name: marks for name, marks in json.load(f)["images"].items() if marks}
    read = {}
    for name, marks in labels.items():
        image = cv2.imread(str(folder / "images" / name), cv2.IMREAD_GRAYSCALE)
        found = [marker for marker in detector.detect(image) if marker["id"] >= 0]
        pairs, _, _ = match(found, marks, check_id=True)
        read[name] = {label for _, label in pairs}
    share = sum(len(r) for r in read.values()) / sum(len(marks) for marks in labels.values())
    # the picture whose own share is nearest the whole set's; on a tie the one with most markers, then the first
    name = min(labels, key=lambda k: (round(abs(len(read[k]) / len(labels[k]) - share), 6), -len(labels[k])))
    return name, labels[name], read[name]


def best_window(marks, read, size, shape):
    # the crop that shows a read and a missed marker together if it can, then as many markers as it can
    w, h = size
    centres = [np.mean(m["corners"], axis=0) for m in marks]
    best, best_score = (0, 0), (-1, -1)
    for cx, cy in centres + [np.mean(centres, axis=0)]:
        x0 = int(np.clip(cx - w / 2, 0, shape[1] - w))
        y0 = int(np.clip(cy - h / 2, 0, shape[0] - h))
        inside = [i for i, m in enumerate(marks)
                  if all(x0 <= px < x0 + w and y0 <= py < y0 + h for px, py in m["corners"])]
        score = (len({i in read for i in inside}), len(inside))
        if score > best_score:
            best, best_score = (x0, y0), score
    return best


def ring(ax, corners, colour, style):
    quad = np.asarray(corners, dtype=float)
    centre = quad.mean(axis=0)
    side = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1).mean()
    # drawn a little outside the border, or a 10 px marker would vanish under its own outline
    quad = centre + (quad - centre) * (1 + 2 * PAD / side)
    closed = np.vstack([quad, quad[:1]])
    ax.plot(closed[:, 0], closed[:, 1], style, color=colour, linewidth=1.7,
            path_effects=[patheffects.withStroke(linewidth=3.4, foreground="white")])


def fig_dev_sets(data):
    missing = [name for name in EXAMPLES if not (data / name / "labels.json").exists()]
    if missing:
        print(f"skipped fig_dev_sets.png: {', '.join(missing)} missing, run scripts/10_make_testsets.py first")
        return
    detector = opencv_variants.make("opencv_border0")
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 5.2), gridspec_kw={"wspace": 0.04, "hspace": 0.32})
    for ax, (name, (size, title, content)) in zip(axes.flat, EXAMPLES.items()):
        picture, marks, read = typical_picture(data / name, detector)
        image = cv2.imread(str(data / name / "images" / picture), cv2.IMREAD_GRAYSCALE)
        x0, y0 = best_window(marks, read, size, image.shape)
        ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        for i, m in enumerate(marks):
            if i in read:
                ring(ax, m["corners"], ORANGE, "-")
            else:
                ring(ax, m["corners"], INK, "--")
        ax.set_xlim(x0 - 0.5, x0 + size[0] - 0.5)
        ax.set_ylim(y0 + size[1] - 0.5, y0 - 0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(title)
        ax.set_xlabel(content, color=SOFT, fontsize=8.5)
        print(f"  {name}: {picture}, {size[0]}x{size[1]} px from ({x0}, {y0}), opencv reads {len(read)} of {len(marks)}")
    halo = [patheffects.withStroke(linewidth=3.4, foreground=GRID)]
    handles = [Line2D([], [], color=ORANGE, linewidth=1.7, path_effects=halo, label="OpenCV reads it (frame rule off)"),
               Line2D([], [], color=INK, linewidth=1.7, linestyle="--", path_effects=halo, label="OpenCV misses it")]
    fig.legend(handles=handles, fontsize=8.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.07))
    save(fig, "fig_dev_sets.png")


def main():
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(args.results) as f:
        results = json.load(f)
    fig_dev_recall(results["dev_sets"])
    fig_dev_steps(results["dev_sets"])
    fig_v0_sweeps(results["sweeps"])
    fig_live_frames(results["live"])
    fig_dev_sets(Path(args.data))


if __name__ == "__main__":
    main()
