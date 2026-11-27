import cv2
import numpy as np

from src.decoding.decoder import CELL_PX, CELLS
from src.decoding.reader import MARGIN_CELLS, WINDOW_CELLS, unwarp_with_margin

# picked by scripts/20_readers.py --tune on the first half of dev_hard and dev_shadow, checked on the second half
MAX_COST = 2.25  # most disagreement allowed with the best pattern, in bits
MIN_MARGIN = 1.25  # the runner-up must be at least this much worse
MAX_BORDER = 4.0  # whiteness summed over the 20 border cells; read_marker allows 4 white cells


def cell_whiteness(image, corners, cell_px=CELL_PX, margin=MARGIN_CELLS):
    # same steps as reader.read_cells_adaptive, but keeps how white each cell is instead of rounding it
    flat = unwarp_with_margin(image, corners, cell_px, margin)
    window = (WINDOW_CELLS * cell_px) | 1  # must be odd
    white = cv2.adaptiveThreshold(flat, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, window, 0)
    n = CELLS + 2 * margin
    tiles = white.reshape(n, cell_px, n, cell_px).astype(np.float32)
    inner = cell_px // 4
    share = tiles[:, inner:cell_px - inner, :, inner:cell_px - inner].mean(axis=(1, 3))
    return share[margin:margin + CELLS, margin:margin + CELLS]  # (6, 6), 0 = black, 1 = white


def border_of(cells):
    # the 20 outer cells, which are black on a real marker
    return np.concatenate([cells[0], cells[-1], cells[1:-1, 0], cells[1:-1, -1]])


def match_soft(whiteness, reference, max_cost=MAX_COST, min_margin=MIN_MARGIN):
    # whiteness: (4, 4) in 0..1; reference: (n_ids, 4, 4, 4) bool
    # a cell at 0.31 costs 0.69 against a pattern that says white and 0.31 against one that says black
    cost = np.abs(reference.astype(np.float32) - whiteness).sum(axis=(2, 3))  # (n_ids, 4)
    order = np.argsort(cost, axis=None)
    best, runner_up = float(cost.flat[order[0]]), float(cost.flat[order[1]])
    # a clear winner or nothing: an unsure cell costs every pattern about the same, so it doesn't vote
    if best > max_cost or runner_up - best < min_margin:
        return None
    marker_id, turns = np.unravel_index(order[0], cost.shape)
    return int(marker_id), int(turns), best


def read_soft(image, corners, reference, max_cost=MAX_COST, min_margin=MIN_MARGIN, max_border=MAX_BORDER):
    cells = cell_whiteness(image, corners)
    if float(border_of(cells).sum()) > max_border:
        return None
    return match_soft(cells[1:-1, 1:-1], reference, max_cost, min_margin)  # (id, turns, cost) or None
