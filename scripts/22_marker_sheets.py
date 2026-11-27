import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# running from scripts/ hides the project root, so add it for "src" imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.decoding.decoder import CELLS, dictionary_bits

PAGE_W, PAGE_H = 210.0, 297.0  # A4 in mm
MM = 72 / 25.4  # pdf points per mm
BIG, MEDIUM, SMALL = 80.0, 40.0, 20.0  # marker side in mm, black edge to black edge
PHONE_W, PHONE_H = 1170, 2532  # px, a tall phone screen; the photos app fits it to any phone


def marker_cells(bits):
    # the 4x4 bits with the black border round them: (6, 6), white = True
    cells = np.zeros((CELLS, CELLS), dtype=bool)
    cells[1:-1, 1:-1] = bits
    return cells


def page_layout(ids):
    # 2 big, 4 medium and up to 14 small markers: [(id, x, y, side)], mm from the top-left of the page
    spots = [(15.0 + 100 * i, 15.0, BIG) for i in range(2)]
    spots += [(10.0 + 50 * i, 114.0, MEDIUM) for i in range(4)]
    spots += [(11.0 + 28 * i, 170.0 + 32 * row, SMALL) for row in range(2) for i in range(7)]
    return [(marker_id, *spot) for marker_id, spot in zip(ids, spots)]


def rect(x, y, w, h):
    # pdf measures from the bottom-left in points, we lay out from the top-left in mm
    return f"{x * MM:.3f} {(PAGE_H - y - h) * MM:.3f} {w * MM:.3f} {h * MM:.3f} re"


def text(x, y, size, words):
    words = words.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return f"BT /F1 {size} Tf {x * MM:.3f} {(PAGE_H - y) * MM:.3f} Td ({words}) Tj ET"


def marker_ops(cells, x, y, side, overlap=0.01):
    # one rectangle per run of black cells; a hair of overlap so no white seam shows between them
    cell = side / CELLS
    ops = []
    for row in range(CELLS):
        col = 0
        while col < CELLS:
            if cells[row, col]:
                col += 1
                continue
            start = col
            while col < CELLS and not cells[row, col]:
                col += 1
            ops.append(rect(x + start * cell - overlap, y + row * cell - overlap,
                            (col - start) * cell + 2 * overlap, cell + 2 * overlap))
    return ops


def page_content(bits, ids):
    black, grey = [], []
    for marker_id, x, y, side in page_layout(ids):
        black += marker_ops(marker_cells(bits[marker_id]), x, y, side)
        # the label sits more than one cell below the marker, so the white margin stays clean
        size = 8 if side > SMALL else 6
        grey.append(text(x, y + side + side / CELLS + 0.36 * size, size, f"id {marker_id}  {side:.0f} mm"))
    # two lines of known length: if they measure right, the markers are the right size too
    black += [rect(15, 262, 100, 0.3), rect(15, 260, 0.3, 4.3), rect(114.7, 260, 0.3, 4.3)]
    black += [rect(195, 237, 0.3, 50), rect(193, 237, 4.3, 0.3), rect(193, 286.7, 4.3, 0.3)]
    grey += [
        text(15, 242, 9, f"ArUco DICT_4X4_50, ids {ids[0]} to {ids[-1]}. The size is the side of the black square."),
        text(15, 248, 9, "Print at 100% (actual size), not 'fit to page'."),
        text(15, 254, 9, "Then measure the two lines: 100 mm across and 50 mm down."),
        text(15, 269, 8, "100 mm"),
        text(181, 263, 8, "50 mm"),
    ]
    return "\n".join(["0 g", *black, "f", "0.45 g", *grey])


def write_pdf(path, pages):
    # a pdf is numbered objects plus a table of where each one starts; written by hand so no extra package is needed
    font = 3 + 2 * len(pages)
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(len(pages)))
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>"]
    for i, content in enumerate(pages):
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_W * MM:.3f} {PAGE_H * MM:.3f}] "
                       f"/Contents {4 + 2 * i} 0 R /Resources << /Font << /F1 {font} 0 R >> >> >>")
        objects.append(f"<< /Length {len(content)} >>\nstream\n{content}\nendstream")
    objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode("ascii")
    table = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode("ascii")
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{table}\n%%EOF\n".encode("ascii")
    Path(path).write_bytes(bytes(out))


def phone_image(bits, spots):
    # spots: [(id, x, y, cell_px)]; white everywhere else, so every marker has its quiet zone
    image = np.full((PHONE_H, PHONE_W), 255, dtype=np.uint8)
    for marker_id, x, y, cell_px in spots:
        cells = marker_cells(bits[marker_id]).astype(np.uint8) * 255
        side = CELLS * cell_px
        # every cell is a whole number of pixels, so nothing is smeared
        image[y:y + side, x:x + side] = np.kron(cells, np.ones((cell_px, cell_px), dtype=np.uint8))
        cv2.putText(image, f"id {marker_id}", (x, y + side + cell_px + 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 120, 2,
                    cv2.LINE_AA)
    return image


def check(image, expected, dictionary):
    # the sheet must at least be readable by opencv on a perfect copy of itself
    _, ids, _ = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters()).detectMarkers(image)
    found = sorted(ids.flatten().tolist()) if ids is not None else []
    if found != sorted(expected):
        raise RuntimeError(f"expected ids {sorted(expected)}, opencv read {found}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs/markers")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    bits = dictionary_bits(dictionary)

    groups = [list(range(0, 20)), list(range(20, 40)), list(range(40, 50))]
    write_pdf(out / "aruco_4x4_50_a4.pdf", [page_content(bits, ids) for ids in groups])
    print(f"{out / 'aruco_4x4_50_a4.pdf'}: {len(groups)} pages, ids 0 to 49 at {BIG:.0f}, {MEDIUM:.0f} and {SMALL:.0f} mm")
    print("  print at 100% (actual size), then measure the 100 mm line")

    phone = {
        # one marker, as big as fits with a wide white margin
        "phone_single.png": [(7, 195, 876, 130)],
        # three sizes at once: about 33, 17 and 8 mm on a phone screen
        "phone_multi.png": [(0, 285, 250, 100), (1, 190, 1050, 50), (2, 680, 1050, 50),
                            (3, 120, 1550, 25), (4, 380, 1550, 25), (5, 640, 1550, 25), (6, 900, 1550, 25)],
    }
    for name, spots in phone.items():
        image = phone_image(bits, spots)
        check(image, [spot[0] for spot in spots], dictionary)
        cv2.imwrite(str(out / name), image)
        print(f"{out / name}: ids {[spot[0] for spot in spots]}, checked with opencv")


if __name__ == "__main__":
    main()
