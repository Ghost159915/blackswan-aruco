import cv2
import numpy as np

from src.decoding.decoder import CELL_PX, CELLS

WINDOW_CELLS = 3  # neighbourhood each pixel is judged against, picked on dev_hard and dev_shadow
MARGIN_CELLS = 1  # white quiet zone kept around the 6x6 grid, so border pixels have something bright nearby


def unwarp_with_margin(image, corners, cell_px=CELL_PX, margin=MARGIN_CELLS):
    # like decoder.unwarp, plus a ring of the quiet zone around the marker
    n = CELLS + 2 * margin
    lo, hi = margin * cell_px - 0.5, (margin + CELLS) * cell_px - 0.5
    flat = np.array([[lo, lo], [hi, lo], [hi, hi], [lo, hi]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(np.asarray(corners, dtype=np.float32), flat)
    # replicate: a marker at the frame has no margin there, so reuse its edge pixels
    return cv2.warpPerspective(image, H, (n * cell_px, n * cell_px), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def read_cells_adaptive(image, corners, cell_px=CELL_PX, margin=MARGIN_CELLS):
    # judge every pixel against its own neighbourhood, so a shadow across the marker doesn't move the cut-off
    flat = unwarp_with_margin(image, corners, cell_px, margin)
    window = (WINDOW_CELLS * cell_px) | 1  # must be odd
    white = cv2.adaptiveThreshold(flat, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, window, 0)
    n = CELLS + 2 * margin
    tiles = white.reshape(n, cell_px, n, cell_px).astype(np.float32)
    inner = cell_px // 4  # skip the blurry cell edges, as in decoder.read_cells
    share = tiles[:, inner:cell_px - inner, :, inner:cell_px - inner].mean(axis=(1, 3))
    # a cell is white when most of its middle is
    return share[margin:margin + CELLS, margin:margin + CELLS] > 0.5  # (6, 6)
