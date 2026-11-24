# Code review: scripts/05_decode_oracle.py

_Kept by Ghost. Each time you finish typing changes to this file, a new entry is added at the bottom._

## 2026-11-24 15:11 · Oracle test: decode every v2 marker with perfect corners

_First review · explained by Claude Opus 5.5_

### What this code does
This script runs the whole reader from `decoder.py` on every marker in a dataset, using the exact corners from `labels.json`. It's called an **oracle test** because the corners come from an "oracle" that knows the right answer. For each marker it records one of four outcomes: correct, wrong id, wrong turn, or rejected. It also counts how many bits had to be fixed on the correct reads, and lists the smallest markers that weren't perfect. On v2 (and v1) it gave 1200/1200 correct with 0 wrong bits, which shows the reader itself isn't the weak spot.

### How it fits together
`src/decoding/decoder.py` holds the parts of job 3, reading the id: the answer key, `unwarp`, `read_cells` and `match_bits` with its reject cut-off. Its `__main__` block only tried them on one marker. This script is the first to use them as a library, across all 1200 markers. It follows the same pattern as `04_run_baseline.py`: the same `sys.path` trick, the same optional dataset argument, and it reuses `side_length` from `metrics.py`.

Because the corners are perfect, any failure here would have to be a bug in the reader. With a clean result, later failures of the full detector can be blamed on spotting (job 1) or corners (job 2). The next step builds on this directly: nudge the corners on purpose (the noise test) and watch when the wrong-bit count starts to climb.

### Walkthrough
**Lines 1-6**
Standard imports. `Counter` (from `collections`) is a dictionary that starts every count at 0, so you can write `counter[key] += 1` for a key it hasn't seen yet without getting a `KeyError`. Only `cv2` is needed from outside Python, to load images and the dictionary. NumPy isn't imported because all the array work happens inside `decoder.py`.

**Lines 8-9**
When you run `python3 scripts/05_decode_oracle.py`, Python adds the folder containing the script (`scripts/`) to its search path, not the project root. Without the root on the path, `import src...` fails. `Path(__file__).resolve().parents[1]` is "the folder above the folder this file lives in", which is the project root. `insert(0, ...)` puts it first, so the project's `src` wins over any other package with that name.

**Lines 11-12**
The imports have to come *after* the path fix, which is why they sit below normal code. Code checkers often flag this as "import not at top of file". Here it's on purpose. Notice what *isn't* imported: `closest_distances`. This script uses the reader but doesn't need to recompute d.

**Line 14**
`sys.argv` is the list of words on the command line. `sys.argv[0]` is the script's own name, so `len(sys.argv) > 1` means "a dataset folder was given". It defaults to v2. That's how `python3 scripts/05_decode_oracle.py data/synthetic_v1` ran the same test on v1 without any code change.

**Lines 17-19**
`decode` is the whole reader in two lines: flatten → cells → drop the border → match. It's kept as its own function instead of being written inside the loop because the real detector will call exactly this, with the network's corners in place of label corners. The return value is either the `(id, turns, wrong bits)` tuple or `None`, which is the contract set by the cut-off in `match_bits`.

**Lines 23-26**
The answer key gets built once, outside the loops. Building it means generating 50 marker images, and doing that 1200 times would be wasted work. `labels.json` maps each image file name to a list of labels, each with `corners` (4 points, starting at the marker's top-left and going clockwise) and `id`.

**Lines 28-30**
These are three tallies, each answering a different question:
- `outcomes`: how often does each of the four results happen?
- `wrong_bits`: among the correct reads, how much error correction was needed? 0 = clean, 1 = rescued by the cut-off.
- `trouble`: *which* markers had problems? Each entry starts with the side length, so sorting the list puts the smallest markers first.

**Lines 31-34**
There are two nested loops: images, then markers in each image. Each image is loaded once, in grayscale, because `read_cells` thresholds brightness and colour adds nothing. `str(...)` is there because `cv2.imread` wants a plain string. Older OpenCV versions reject `Path` objects.

**Lines 35-44**
The checks run in order, and each `elif` only runs if every check before it passed:
1. **`None`**: the reader gave up (more than 1 wrong bit).
2. **Wrong id**: the worst case, a confident false answer. With d = 4 and a cut-off of 1, this can only happen when 3 or more bits are wrong.
3. **Wrong turn**: the id is right but the reader thinks the marker is rotated. Label corners always start at the top-left, so the flattened marker should always be upright. A non-zero turn here would mean a corner-order bug somewhere in the chain. It's a free consistency check.
4. **Correct**: only then do we record how many bits were fixed.

Checking `None` first matters: `result[0]` on `None` would crash with a `TypeError`.

**Lines 45-47**
Every marker gets counted. The `trouble` condition depends on `or` stopping early. If `outcome != "correct"` is True, Python never evaluates `result[2]`, which matters because `result` might be `None`. If the outcome *is* correct, `result` is a tuple, so `result[2]` is safe. Swapping the two sides of the `or` would crash on the first rejected marker.

**Lines 49-55**
The report. `f"{outcome:>10}"` right-aligns the label to 10 characters, so the colons line up. Looping over a fixed tuple, instead of `outcomes.items()`, means all four lines always print, including the zeros. A count that didn't happen is still worth seeing. `dict(sorted(...))` lists the wrong-bit counts in order: 0, 1. `sorted(trouble)[:10]` sorts by the first item in each tuple, the side length, so you see the 10 smallest problem markers. Small markers are the ones we expect to break first.

**The result**
`{0: 1200}` with an empty troublemaker list means every read was a perfect match, even on the smallest marker (about 18 px, roughly 3 px per cell). Two things explain it: the corners are exact, and the generator adds no blur, noise or lighting changes. So this test proves the reader is *correct*, but it can't show where the reader *breaks*. That's the job of the noise test.

### Check yourself
1. Why are the four outcomes checked in this order? What would go wrong if "wrong turn" were checked before "wrong id"?
2. The result was 1200/1200 with 0 wrong bits. Why doesn't that tell you how accurate the network's corners will need to be?
3. If you passed `max_wrong=0` to `match_bits` inside `decode`, would this run's numbers change? Would they change in the noise test?
