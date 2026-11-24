import json

import cv2
import numpy as np

CELLS = 6  # 4x4 bits plus a 1-cell black border
CELL_PX = 8  # pixels per cell in the flat square


def dictionary_bits(dictionary, n_ids=50):
    bits = []
    for marker_id in range(n_ids):
        # 6 px wide = 1 px per cell, so the pixels are the bits
        image = cv2.aruco.generateImageMarker(dictionary, marker_id, CELLS)
        bits.append(image[1:-1, 1:-1] > 127)  # drop the border, white = 1
    return np.array(bits)  # (n_ids, 4, 4)


def all_rotations(bits):
    # k quarter turns, so a marker seen at any angle still matches
    return np.stack([np.rot90(bits, k, axes=(1, 2)) for k in range(4)], axis=1)  # (n_ids, 4, 4, 4)


def closest_distances(reference):
    n_ids = reference.shape[0]
    rows = reference.reshape(n_ids * 4, 16)  # one row per id per turn
    # wrong bits between every pair of rows: (200, 200)
    dist = (rows[:, None, :] != rows[None, :, :]).sum(axis=2)
    ids = np.repeat(np.arange(n_ids), 4)
    same_id = ids[:, None] == ids[None, :]
    other_ids = dist[~same_id].min()
    # same marker, different turn: if this is 0 we can't tell which way up it is
    own_turns = dist[same_id & ~np.eye(len(ids), dtype=bool)].min()
    return int(other_ids), int(own_turns)


def unwarp(image, corners, cell_px=CELL_PX):
    size = CELLS * cell_px
    # same half-pixel rule as border_corners: the outer edge sits half a pixel out
    lo, hi = -0.5, size - 0.5
    flat = np.array([[lo, lo], [hi, lo], [hi, hi], [lo, hi]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(np.asarray(corners, dtype=np.float32), flat)
    return cv2.warpPerspective(image, H, (size, size), flags=cv2.INTER_LINEAR)  # (size, size)


def read_cells(flat, cell_px=CELL_PX):
    # (48, 48) -> (6 rows, 8 px, 6 cols, 8 px)
    tiles = flat.reshape(CELLS, cell_px, CELLS, cell_px).astype(np.float32)
    margin = cell_px // 4  # skip the blurry cell edges
    middles = tiles[:, margin:cell_px - margin, :, margin:cell_px - margin]
    cell_means = middles.mean(axis=(1, 3))  # (6, 6)
    # cut-off halfway between this marker's darkest and brightest cell
    threshold = (cell_means.min() + cell_means.max()) / 2
    return cell_means > threshold  # (6, 6), white = True


def match_bits(bits, reference, max_wrong=1):
    # wrong bits against every id in every turn: (4, 4) vs (n_ids, 4, 4, 4)
    wrong = (reference != bits).sum(axis=(2, 3))  # (n_ids, 4)
    marker_id, turns = np.unravel_index(np.argmin(wrong), wrong.shape)
    n_wrong = int(wrong[marker_id, turns])
    # d = 4, so past 1 wrong bit the nearest id might not be the real one
    if n_wrong > max_wrong:
        return None
    return int(marker_id), int(turns), n_wrong


def decode(image, corners, reference):
    cells = read_cells(unwarp(image, corners))
    return match_bits(cells[1:-1, 1:-1], reference)  # (id, turns, wrong bits) or None


if __name__ == "__main__":
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    reference = all_rotations(dictionary_bits(dictionary))
    print("reference shape:", reference.shape)
    print("id 0, no rotation:")
    print(reference[0, 0].astype(int))

    other_ids, own_turns = closest_distances(reference)
    print(f"closest two different markers: {other_ids} bits apart")
    print(f"closest a marker gets to itself turned: {own_turns} bits apart")
    print(f"safe to fix up to {(other_ids - 1) // 2} wrong bits")

    with open("data/synthetic_v2/labels.json") as f:
        images = json.load(f)["images"]
    name, labels = next(iter(images.items()))
    image = cv2.imread(f"data/synthetic_v2/images/{name}", cv2.IMREAD_GRAYSCALE)
    flat = unwarp(image, labels[0]["corners"])
    # nearest so each pixel stays a crisp block when enlarged
    big = cv2.resize(flat, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite("outputs/unwarped.png", big)
    print(f"{name}: marker id {labels[0]['id']} saved flat to outputs/unwarped.png")

    cells = read_cells(flat)
    print("read from the image (6x6, border included):")
    print(cells.astype(int))
    print("answer key for this id:")
    print(reference[labels[0]["id"], 0].astype(int))

    bits = cells[1:-1, 1:-1]
    print("best match (id, quarter turns, wrong bits):", match_bits(bits, reference))

    # break bits on purpose: 1 should still decode, 2 should be rejected
    noisy = bits.copy()
    noisy[0, 0] = ~noisy[0, 0]
    print("1 bit flipped:", match_bits(noisy, reference))
    noisy[2, 1] = ~noisy[2, 1]
    print("2 bits flipped:", match_bits(noisy, reference))