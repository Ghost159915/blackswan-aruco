import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# running from scripts/ hides the project root, so add it for "src" imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.scene import CLEAN, TRAIN, make_scene, marker_patch, pose_corners
from src.data.synthetic import border_corners, paste_warped, random_corners, render_marker
from src.data.targets import STRIDE, encode
from src.decoding.polish import polish_edges

OUT = Path("docs/figures")
# one colour per thing, the same in every figure
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
COLOUR = {"opencv": BLUE, "opencv_border0": ORANGE, "cnn": AQUA}
NAME = {"opencv": "OpenCV default", "opencv_border0": "OpenCV, frame rule off", "cnn": "CNN"}

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "axes.edgecolor": GRID,
    "xtick.color": SOFT, "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6, "savefig.dpi": 160,
    "figure.facecolor": "white", "savefig.bbox": "tight",
})


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", default="docs/figures/data/cpu_smoke", help="folder written by 11_evaluate.py")
    parser.add_argument("--log", default="docs/figures/data/cpu_smoke/log.csv", help="log.csv from 09_train.py")
    parser.add_argument("--weights", default=None, help="draws example detections when given")
    return parser.parse_args()


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("saved", OUT / name)


def bars(ax, labels, values, colour, width=0.5, fmt="{:g}"):
    # thin bars with the value on the cap
    x = np.arange(len(labels))
    ax.bar(x, values, width=width, color=colour)
    ax.set_xticks(x, labels)
    ax.grid(axis="x", visible=False)
    for xi, value in zip(x, values):
        ax.annotate(fmt.format(value), (xi, value), ha="center", va="bottom", xytext=(0, 2),
                    textcoords="offset points", color=INK, fontsize=9)


def grey(ax, image, title=None):
    ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title)


def outline(ax, quad, colour, label=None, width=2.0, style="-"):
    closed = np.vstack([quad, quad[:1]])
    ax.plot(closed[:, 0], closed[:, 1], style, color=colour, linewidth=width, label=label)


# ---------- concept figures ----------

def fig_pipeline():
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 35)
    ax.axis("off")

    def box(x, y, w, h, text, fill="#f4f6f8"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    linewidth=1, edgecolor="#c9ced4", facecolor=fill))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9, color=INK)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11,
                                     linewidth=1.2, color=SOFT))

    box(1, 12, 10, 10, "grey image\nH x W")
    box(15, 12, 11, 10, "network\none pass", fill="#e3f6f1")
    arrow(11.6, 17, 14.6, 17)
    for i, (name, note) in enumerate([("centre  1 map", "a spot per marker"), ("quad  8 maps", "rough steps to 4 corners"),
                                      ("corner  1 map", "a spot per corner"), ("sub  2 maps", "fraction of a cell")]):
        y = 24.4 - i * 7.3
        box(31, y, 23, 5.6, f"{name}\n{note}", fill="#e3f6f1")
        arrow(26.6, 17, 30.6, y + 2.8)
        arrow(54.6, y + 2.8, 58.4, 17)
    box(59, 9, 16, 16, "plain code\n\n1 peaks\n2 add steps\n3 snap to corners\n4 drop doubles")
    box(79, 20, 20, 9, "polish\nfit a line to each side")
    box(79, 5, 20, 9, "reader\nborder check, bits, id")
    arrow(75.6, 19, 78.6, 24)
    arrow(89, 19.6, 89, 14.6)
    ax.text(89, 2.2, "corners, id, score", ha="center", fontsize=9, color=SOFT)
    ax.text(1, 32.6, "The detector: one network pass, then plain code", fontsize=10.5, fontweight="bold")
    save(fig, "fig_pipeline.png")


def fig_corner_order():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8))
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
    for ax, title in zip(axes, ("Asked for the marker's own first corner", "Any starting corner allowed")):
        ax.set_aspect("equal")
        ax.set_xlim(-1.7, 1.7)
        ax.set_ylim(1.7, -1.7)
        ax.axis("off")
        ax.set_title(title)
        outline(ax, square, "#c9ced4", width=1.5)
    ax = axes[0]
    for k, corner in enumerate(square):
        ax.plot(*corner, "o", color=SOFT, markersize=8)
        ax.annotate(f"could be first\n(turn {k})", corner, xytext=corner * 1.28, ha="center", va="center", fontsize=8, color=SOFT)
        ax.add_patch(FancyArrowPatch(corner * 0.9, (0, 0), arrowstyle="-|>", mutation_scale=9, linewidth=1, color=GRID))
    ax.plot(0, 0, "o", color=ORANGE, markersize=10)
    ax.annotate("lowest average error:\nthe middle", (0, 0), xytext=(0, 0.5), ha="center", fontsize=8.5, color=INK)
    ax = axes[1]
    for k, corner in enumerate(square):
        ax.plot(*corner, "o", color=AQUA, markersize=10)
        ax.annotate(f"output {k}", corner, xytext=corner * 1.25, ha="center", va="center", fontsize=8.5, color=INK)
    ax.annotate("loss = best of the 4 turns\nso the corners stay put", (0, 0), ha="center", va="center", fontsize=8.5, color=INK)
    save(fig, "fig_corner_order.png")


def fig_scenes(dictionary):
    rng = np.random.default_rng(7)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    for ax in axes:
        image, labels, ignored = make_scene(rng, dictionary, 360, 480, dict(TRAIN, n_markers=(3, 5)))
        grey(ax, image)
        for record in labels:
            outline(ax, record["corners"], AQUA, width=1.6)
        for record in ignored:
            outline(ax, record["corners"], YELLOW, width=1.6, style="--")
    axes[0].set_title("Training scenes: labelled markers (solid) and ignored ones (dashed)")
    save(fig, "fig_scenes.png")


def fig_targets(dictionary):
    rng = np.random.default_rng(2)
    image, labels, ignored = make_scene(rng, dictionary, 384, 384, dict(CLEAN, n_markers=(3, 3), side=(40.0, 110.0)))
    target = encode(labels, ignored, 384, 384)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7))
    grey(axes[0], image, "Input image")
    for ax, key, title in ((axes[1], "centre", "Target: marker centres"), (axes[2], "corner", "Target: marker corners")):
        big = cv2.resize(target[key][0], None, fx=STRIDE, fy=STRIDE, interpolation=cv2.INTER_NEAREST)
        grey(ax, image, title)
        ax.imshow(np.ma.masked_less(big, 0.05), cmap="autumn_r", vmin=0, vmax=1, alpha=0.9, interpolation="nearest")
    for record in labels:
        centre = record["corners"].mean(axis=0)
        for corner in record["corners"]:
            axes[1].plot([centre[0], corner[0]], [centre[1], corner[1]], color=AQUA, linewidth=1.2)
    axes[1].set_xlabel("lines: the 4 corner steps (quad)", color=SOFT)
    save(fig, "fig_targets.png")


def fig_poses():
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.9))
    ratios = []
    for ax, title, maker in ((axes[0], "Corner jitter of 15% (v1, v2)", lambda: random_corners(rng, 1.0, 100, 100)),
                             (axes[1], "Real 3D pose, tilt up to 65 degrees", lambda: pose_corners(rng, 1.0, 65.0)[0])):
        shortest = []
        for _ in range(60):
            quad = maker()
            quad = quad - quad.mean(axis=0)
            # undo the spin so only the shape is left to compare
            angle = -np.arctan2(*(quad[1] - quad[0])[::-1])
            c, s = np.cos(angle), np.sin(angle)
            quad = quad @ np.array([[c, -s], [s, c]]).T
            ax.plot(*np.vstack([quad, quad[:1]]).T, color=BLUE, linewidth=0.8, alpha=0.45)
            edges = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
            shortest.append(edges.min() / edges.max())
        ratios.append(shortest)
        ax.set_aspect("equal")
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(1.1, -1.1)
        ax.axis("off")
        ax.set_title(title)
        ax.text(0, 1.05, f"shortest / longest side: median {np.median(shortest):.2f}, lowest {min(shortest):.2f}",
                ha="center", fontsize=8.5, color=SOFT)
    save(fig, "fig_poses.png")


def fig_alpha_rim(dictionary):
    corners = np.array([[30.3, 22.2], [92.1, 30.7], [84.4, 93.9], [22.8, 84.5]])
    canvas = np.full((116, 116), 255, dtype=np.uint8)
    patch = render_marker(dictionary, 7, 60, 10)
    H = cv2.getPerspectiveTransform(border_corners(60, 10), corners.astype(np.float32))
    old = paste_warped(canvas, patch, H)
    from src.data.scene import paste
    new = canvas.astype(np.float32)
    patch_f, source = marker_patch(dictionary, 7, 10, 1.0, 0.0, 255.0)
    paste(new, patch_f, source, corners)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.8))
    grey(axes[0], old, "paste_warped: a dark rim that is not in the scene")
    grey(axes[1], new, "paste: white stays white")
    for ax in axes:
        ax.set_xlim(8, 70)
        ax.set_ylim(70, 8)
    axes[0].set_xlabel("white marker margin on a white background, zoomed", color=SOFT)
    save(fig, "fig_alpha_rim.png")


def fig_polish_concept(dictionary):
    rng = np.random.default_rng(5)
    image, labels, _ = make_scene(rng, dictionary, 120, 160, dict(CLEAN, n_markers=(1, 1), side=(60.0, 60.0), max_tilt=25.0))
    truth = labels[0]["corners"]
    start = truth + rng.normal(0, 2.0, size=(4, 2))
    fixed = polish_edges(image, start)
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.4), gridspec_kw={"width_ratios": [1.25, 1, 1.25], "wspace": 0.32})
    grey(axes[0], image, "1. Probes across each side of the guess")
    outline(axes[0], start, ORANGE, "rough corners (2 px off)", width=1.4)
    p0, p1 = start[0], start[1]
    along = p1 - p0
    outward = np.array([along[1], -along[0]]) / np.linalg.norm(along)
    for t in np.linspace(0.12, 0.88, 12):
        base = p0 + t * along
        axes[0].plot(*np.stack([base - 3.5 * outward, base + 3.5 * outward]).T, color=YELLOW, linewidth=1)
    axes[0].legend(loc="lower center", fontsize=8, bbox_to_anchor=(0.5, -0.2))

    steps = np.arange(-6, 6.25, 0.5)
    base = p0 + 0.5 * along
    points = (base + steps[:, None] * outward).astype(np.float32)
    probe = cv2.remap(image, points[None, :, 0], points[None, :, 1], cv2.INTER_LINEAR)[0].astype(float)
    rise = np.clip(probe[2:] - probe[:-2], 0, None) ** 2
    edge = (rise * steps[1:-1]).sum() / rise.sum()
    ax = axes[1]
    ax.plot(steps, probe, color=BLUE, marker="o", markersize=4)
    ax.axvline(edge, color=AQUA, linewidth=2)
    ax.annotate(f"edge at {edge:+.2f} px", (edge, 128), xytext=(6, 0), textcoords="offset points", fontsize=9, color=INK)
    ax.set_title("2. Brightness along one probe")
    ax.set_xlabel("px from the guessed edge, outward")
    ax.set_ylabel("brightness")

    grey(axes[2], image, "3. A line per side, crossed")
    outline(axes[2], start, ORANGE, "before", width=1.2, style="--")
    outline(axes[2], fixed, AQUA, "after", width=1.8)
    err0 = np.linalg.norm(start - truth, axis=1).mean()
    err1 = np.linalg.norm(fixed - truth, axis=1).mean()
    axes[2].set_xlabel(f"corner error {err0:.2f} px -> {err1:.2f} px", color=SOFT)
    axes[2].legend(loc="lower center", fontsize=8, ncol=2, bbox_to_anchor=(0.5, -0.28))
    save(fig, "fig_polish_concept.png")


def fig_frame_rule(dictionary):
    # one of the 44 markers opencv misses, with every square its candidate stage finds around it
    data = Path("data/synthetic_v1")
    if not (data / "labels.json").exists():
        print("skipped fig_frame_rule.png: data/synthetic_v1 is missing")
        return
    with open(data / "labels.json") as f:
        labels = json.load(f)["images"]
    name, index = "00154.png", 3
    image = cv2.imread(str(data / "images" / name), cv2.IMREAD_GRAYSCALE)
    truth = np.array(labels[name][index]["corners"])
    h, w = image.shape
    squares = []
    for window in (3, 13, 23):
        binary = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, window, 7)
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            approx = cv2.approxPolyDP(contour, len(contour) * 0.03, True)
            if len(contour) < 19 or len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            quad = approx.reshape(4, 2).astype(float)
            if np.linalg.norm(quad.mean(axis=0) - truth.mean(axis=0)) < 4:
                squares.append(quad)
    perimeter = lambda q: np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1).sum()
    squares.sort(key=perimeter)
    binary = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 23, 7)
    x0, x1 = int(truth[:, 0].min()) - 26, int(truth[:, 0].max()) + 26
    y0 = int(truth[:, 1].min()) - 26
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3))
    for ax, picture, title in ((axes[0], image, "What OpenCV's candidate stage finds"),
                               (axes[1], 255 - binary, "After thresholding (window 23)")):
        grey(ax, picture, title)
        ax.axhspan(h - 0.5, h + 8, color="#0e3d7e")
        ax.axhspan(h - 3.5, h - 0.5, color=ORANGE, alpha=0.35)
        ax.set_xlim(x0, x1)
        ax.set_ylim(h + 6, y0)
    outline(axes[0], squares[0], AQUA, "the marker's own square", width=2)
    outline(axes[0], squares[-1], BLUE, "largest square of the group", width=2)
    axes[0].text(x0 + 2, h - 5.5, "3 px frame rule", fontsize=8, color=INK)
    axes[0].text(x0 + 2, h + 4.6, "outside the image", fontsize=8, color="white")
    axes[0].legend(loc="upper left", fontsize=8, facecolor="white", framealpha=0.9, frameon=True, edgecolor=GRID)
    axes[1].set_xlabel("black = dark after thresholding", color=SOFT)
    save(fig, "fig_frame_rule.png")


# ---------- evidence figures ----------

def fig_frame_evidence(m):
    rule, versions = m["frame_rule"], m["opencv_versions"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    bars(axes[0], [str(v) for v in rule["min_distance_to_border_px"]], rule["missed"], BLUE)
    axes[0].set_title("Misses follow the frame rule")
    axes[0].set_xlabel("minDistanceToBorder, px (default 3)")
    axes[0].set_ylabel("missed of 1200")
    bars(axes[1], [str(v) for v in rule["pad_px"]], rule["missed_padded"], BLUE)
    axes[1].set_title("Padding the image removes them")
    axes[1].set_xlabel("padding, px")
    bars(axes[2], versions["version"], versions["missed_v1"], BLUE)
    axes[2].set_title("The behaviour arrived in 4.12")
    axes[2].set_xlabel("OpenCV version, default settings")
    save(fig, "fig_frame_evidence.png")


def fig_bias(m):
    bias = m["inward_bias"]
    x = np.arange(len(bias["side_px"]))
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3), sharey=True)
    for ax, key, title in ((axes[0], "subpix", "With sub-pixel refinement"), (axes[1], "none", "Without refinement")):
        ax.bar(x - 0.18, bias[f"{key}_bilinear"], width=0.32, color=BLUE, label="bilinear warp (ours)")
        ax.bar(x + 0.18, bias[f"{key}_area_exact"], width=0.32, color=ORANGE, label="area-exact render")
        ax.set_xticks(x, [str(s) for s in bias["side_px"]])
        ax.set_xlabel("marker side, px")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("OpenCV corners inside the label, px per edge")
    axes[1].legend(fontsize=8.5, loc="lower right")
    save(fig, "fig_bias.png")


def fig_polish_results(m):
    polish = m["corner_polish"]
    sigma = polish["sigma_px"]
    names = {"none": ("no polish", BLUE), "subpix": ("cornerSubPix", ORANGE), "edges": ("edge fit", AQUA)}
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.5))
    for ax, key, title in ((axes[0], "clean", "Clean images: corner error"), (axes[1], "hard", "Hard images: corner error")):
        for method, (label, colour) in names.items():
            ax.plot(sigma, polish[key]["error"][method], marker="o", color=colour, label=label,
                    markeredgecolor="white", markeredgewidth=1.5)
            ax.annotate(f"{polish[key]['error'][method][-1]:.2f}", (sigma[-1], polish[key]["error"][method][-1]),
                        xytext=(6, -3), textcoords="offset points", fontsize=8.5, color=INK)
        ax.set_title(title)
        ax.set_xlabel("starting error (sigma), px")
        ax.set_xticks(sigma)
        ax.set_xlim(-0.1, 2.35)
    axes[0].set_ylabel("median corner error after polish, px")
    axes[0].legend(fontsize=8.5, loc="upper left")
    ax = axes[2]
    for method, (label, colour) in names.items():
        ax.plot(sigma, polish["clean"]["read"][method], marker="o", color=colour, label=label,
                markeredgecolor="white", markeredgewidth=1.5)
    ax.set_title("Clean images: markers read")
    ax.set_xlabel("starting error (sigma), px")
    ax.set_ylabel("read correctly, %")
    ax.set_xticks(sigma)
    ax.set_ylim(50, 103)
    fig.suptitle("Markers under 40 px", x=0.01, ha="left", fontsize=9, color=SOFT, y=1.02)
    save(fig, "fig_polish_results.png")


def fig_size_split(m):
    split = m["size_split"]
    x = np.arange(len(split["seed"]))
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.bar(x - 0.18, split["drawn"], width=0.32, color=BLUE, label="drawn")
    ax.bar(x + 0.18, split["measured"], width=0.32, color=ORANGE, label="measured from corners")
    ax.axhline(split["expected"], color=SOFT, linewidth=1)
    ax.annotate("theory 30.1%", (len(x) - 0.55, split["expected"]), xytext=(0, 3), textcoords="offset points",
                fontsize=8.5, color=SOFT, ha="right")
    ax.set_xticks(x, [f"seed {s}" for s in split["seed"]])
    ax.set_ylabel("markers under 40 px, %")
    ax.set_ylim(20, 36)
    ax.grid(axis="x", visible=False)
    ax.set_title("Seed 0 just drew few small markers")
    ax.legend(fontsize=8.5, ncol=2, loc="upper left")
    save(fig, "fig_size_split.png")


def fig_cost(m):
    cost = m["cost"]
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    bars(ax, cost["input"], cost["gflops"], AQUA, fmt="{:.1f}")
    ax.axhline(cost["yolov8n_640_gflops"], color=SOFT, linewidth=1)
    ax.annotate("YOLOv8n at 640x640: 8.7", (-0.4, cost["yolov8n_640_gflops"]), xytext=(0, 3),
                textcoords="offset points", fontsize=8.5, color=SOFT)
    ax.set_ylabel("operations per image, GFLOPs")
    ax.set_xlabel("input size")
    ax.set_title("Compute grows with the number of pixels")
    save(fig, "fig_cost.png")


def fig_training(log_path):
    if not Path(log_path).exists():
        print(f"skipped fig_training.png: {log_path} is missing")
        return
    with open(log_path) as f:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    step = [r["step"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.3), gridspec_kw={"wspace": 0.3})
    for key, colour in (("centre", BLUE), ("corner", ORANGE), ("quad", AQUA), ("sub", YELLOW)):
        axes[0].plot(step, [r[key] for r in rows], color=colour, label=key)
    axes[0].set_title("Loss, by part")
    axes[0].legend(fontsize=8.5, ncol=2)
    axes[1].plot(step, [r["recall"] for r in rows], color=BLUE, marker="o", label="found (recall)", markeredgecolor="white")
    axes[1].plot(step, [r["precision"] for r in rows], color=ORANGE, marker="o", label="precision", markeredgecolor="white")
    axes[1].plot(step, [r["read_recall"] for r in rows], color=AQUA, marker="o", label="found and read", markeredgecolor="white")
    axes[1].set_ylim(0, 1.03)
    axes[1].set_title("Validation")
    axes[1].legend(fontsize=8.5, loc="lower right")
    axes[2].plot(step, [r["err_px"] for r in rows], color=BLUE, marker="o", markeredgecolor="white")
    axes[2].set_yscale("log")
    # plain numbers on the log axis
    axes[2].set_yticks([0.5, 1, 2, 5], labels=["0.5", "1", "2", "5"])
    axes[2].minorticks_off()
    axes[2].set_title("Validation: median corner error, no polish")
    axes[2].set_ylabel("px (log scale)")
    axes[2].annotate(f"{rows[-1]['err_px']:.2f} px", (step[-1], rows[-1]["err_px"]), xytext=(-4, 8),
                     textcoords="offset points", ha="right", fontsize=9, color=INK)
    for ax in axes:
        ax.set_xlabel("training step")
    save(fig, "fig_training.png")


def load_eval(folder, name):
    path = Path(folder) / f"{name}.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def grouped(ax, report, key, rows, title, xlabel, names=None):
    # recall per bin for a few detectors, with error bars
    present = [r for r in rows if f"{r}/final" in report]
    bins = [b for b in report[f"{present[0]}/final"]["bins"][key] if b["n"]]
    x = np.arange(len(bins))
    width = 0.8 / len(present)
    for i, row in enumerate(present):
        values = [b for b in report[f"{row}/final"]["bins"][key] if b["n"]]
        offset = (i - (len(present) - 1) / 2) * width
        ax.bar(x + offset, [b["recall"] for b in values], width=width * 0.86, color=COLOUR[row], label=NAME[row],
               yerr=[b["se"] for b in values], error_kw={"ecolor": SOFT, "elinewidth": 1})
    labels = names or [b["bin"].replace("-inf", "+") for b in bins]
    ax.set_xticks(x, [f"{label}\nn={b['n']}" for label, b in zip(labels, bins)])
    ax.set_ylim(0, 1.08)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", visible=False)


def fig_edge_recall(folder):
    report = load_eval(folder, "test_edge")
    if report is None:
        print("skipped fig_edge_recall.png: no test_edge.json")
        return
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    grouped(ax, report, "edge_rel", ["opencv", "opencv_border0", "cnn"],
            "Markers against the frame: found and read", "gap to the frame / marker side")
    ax.set_ylabel("recall")
    ax.legend(fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    save(fig, "fig_edge_recall.png")


def fig_conditions(folder):
    report = load_eval(folder, "test_hard")
    if report is None or "cnn/final" not in report:
        print("skipped fig_conditions.png: no cnn rows in test_hard.json")
        return
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.6), sharey=True)
    rows = ["opencv_border0", "cnn"]
    grouped(axes[0], report, "occluded", rows, "By cover", "size of the thing lying on the marker", ["none", "small", "large"])
    grouped(axes[1], report, "tilt", rows, "By tilt", "degrees away from facing the camera")
    grouped(axes[2], report, "side", rows, "By size", "marker side, px")
    axes[0].set_ylabel("recall on the hard test set")
    axes[1].legend(fontsize=8.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    save(fig, "fig_conditions.png")


def fig_ablation(folder):
    report = load_eval(folder, "test_clean")
    wanted = [("cnn_raw_no_snap/candidate", "network\nsteps only"), ("cnn_raw/candidate", "+ snap to\ncorner peaks"),
              ("cnn/candidate", "+ edge\npolish")]
    if report is None or any(key not in report for key, _ in wanted):
        print("skipped fig_ablation.png: run 11_evaluate.py with --ablate first")
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    labels = [label for _, label in wanted]
    bars(axes[0], labels, [report[key]["err_median_px"] for key, _ in wanted], AQUA, fmt="{:.2f}")
    axes[0].set_yscale("log")
    axes[0].set_yticks([0.1, 1, 10], labels=["0.1", "1", "10"])
    axes[0].minorticks_off()
    axes[0].set_ylabel("median corner error, px (log scale)")
    axes[0].set_title("Each step sharpens the corners")
    bars(axes[1], labels, [report[key]["strict_recall"] for key, _ in wanted], AQUA, fmt="{:.3f}")
    axes[1].set_ylim(0, 1.1)
    axes[1].set_ylabel("strict recall (right shape too)")
    axes[1].set_title("Snapping fixes most wrong shapes")
    save(fig, "fig_ablation.png")


def fig_sweeps(folder):
    path = Path(folder) / "sweeps.json"
    if not path.exists():
        print("skipped fig_sweeps.png: run 11_evaluate.py --sweep first")
        return
    with open(path) as f:
        report = json.load(f)
    sweeps = {}
    for key, row in report.items():
        sweep, level = key.rsplit("/", 1)
        sweeps.setdefault(sweep, []).append((level, row))
    rows = -(-len(sweeps) // 3)  # round up
    fig, axes = plt.subplots(rows, 3, figsize=(11.6, 2.9 * rows), sharey=True, squeeze=False)
    for ax in axes.flat[len(sweeps):]:
        ax.set_visible(False)
    for ax, (sweep, levels) in zip(axes.flat, sweeps.items()):
        x = np.arange(len(levels))
        for row in ("opencv_border0", "cnn"):
            if row in levels[0][1]:
                ax.plot(x, [values[row]["recall"] for _, values in levels], marker="o", color=COLOUR[row],
                        label=NAME[row], markeredgecolor="white", markeredgewidth=1.5)
        ax.set_xticks(x, [level for level, _ in levels])
        ax.set_title(sweep)
        ax.set_ylim(0, 1.05)
    for ax in axes[:, 0]:
        ax.set_ylabel("found and read")
    axes[0, 0].legend(fontsize=8.5, loc="lower left")
    fig.tight_layout()
    save(fig, "fig_sweeps.png")


def fig_detections(weights, dictionary):
    from src.detectors import opencv_variants
    from src.detectors.cnn import CNNDetector
    rng = np.random.default_rng(11)
    cfg = dict(TRAIN, n_markers=(5, 5), side=(40.0, 110.0), cut=0.0, occlusion=1.0, occlusion_size=(0.15, 0.2), blur=(1.5, 1.5), blur_chance=1.0)
    image, labels, _ = make_scene(rng, dictionary, 480, 640, cfg)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, detector, colour, title in ((axes[0], opencv_variants.make("opencv_border0"), ORANGE, "OpenCV, frame rule off"),
                                        (axes[1], CNNDetector(weights), AQUA, "CNN")):
        found = [m for m in detector.detect(image) if m["id"] >= 0]
        grey(ax, image, f"{title}: read {len(found)} of {len(labels)}")
        for marker in found:
            outline(ax, marker["corners"], colour, width=2)
            ax.annotate(str(marker["id"]), marker["corners"].mean(axis=0), color="white", fontsize=9, ha="center", va="center",
                        bbox={"boxstyle": "round,pad=0.2", "facecolor": INK, "edgecolor": "none"})
    axes[0].set_xlabel("blurred markers with something lying across each one", color=SOFT)
    save(fig, "fig_detections.png")


def main():
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    with open(OUT / "data" / "measurements.json") as f:
        measured = json.load(f)
    fig_pipeline()
    fig_corner_order()
    fig_scenes(dictionary)
    fig_targets(dictionary)
    fig_poses()
    fig_alpha_rim(dictionary)
    fig_polish_concept(dictionary)
    fig_frame_rule(dictionary)
    fig_frame_evidence(measured)
    fig_bias(measured)
    fig_polish_results(measured)
    fig_size_split(measured)
    fig_cost(measured)
    fig_training(args.log)
    fig_edge_recall(args.eval)
    fig_conditions(args.eval)
    fig_ablation(args.eval)
    fig_sweeps(args.eval)
    if args.weights:
        fig_detections(args.weights, dictionary)


if __name__ == "__main__":
    main()
