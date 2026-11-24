# Decoder: answer key, reject cut-off, oracle test and corner-noise test

## What we did
Built job 3 of our own detector, the reader, in `src/decoding/decoder.py`. It goes answer key → flatten → cells to bits → bits to id. We measured how far apart the markers in the dictionary are (d = 4) and added a reject cut-off of 1 wrong bit. Then we tested the reader on every v2 marker, first with perfect label corners (1200/1200, all 0 wrong bits) and then with randomly nudged corners. Committed and pushed as `e5416f4`.

## Files
- `src/decoding/decoder.py`: `dictionary_bits`, `all_rotations` (answer key `(50, 4, 4, 4)`), `closest_distances`, `unwarp` (48×48, 8 px per cell, half-pixel rule), `read_cells` (middle half of each cell, halfway threshold), `match_bits(max_wrong=1)` (returns `None` above the cut-off), and `decode`. The `__main__` block is a single-marker demo plus a bit-flip test.
- `scripts/05_decode_oracle.py`: decodes all markers with label corners. Outcomes: correct, wrong id, wrong turn, rejected. Takes an optional data-dir argument.
- `scripts/06_corner_noise.py`: adds Gaussian noise σ ∈ {0, 0.25, 0.5, 1, 1.5, 2, 3} px to the corners (seed 0), split by side bins 0-40/40-80/80+.
- `notes/lessons/reading-the-marker-hamming-distance-and-corner-accuracy.md`: new lesson with the results table.
- `notes/lessons/our-own-detector-the-plan-in-plain-english.md`, `session-guide.md` (plain-English rule, macOS commands), `CLAUDE.md`.
- `notes/reviews/src/decoding/decoder.py.md`, `notes/reviews/scripts/05_decode_oracle.py.md`.

## Decisions
- The reader is plain code, no learning. The network will only do job 1 (spot) and job 2 (corners).
- `max_wrong = (d − 1) // 2 = 1`. A wrong id is worse than a miss, so give up instead of guessing.
- `decode` lives in `decoder.py`, because scripts starting with a digit can't be imported and the detector will call it.
- "Wrong turn" counts as a confident wrong answer in the noise test.
- Noise test size bins are the same as the baseline (0/40/80/inf).

## Results
- Oracle: 1200/1200 correct with 0 wrong bits on v2 and v1, including the smallest marker (about 18 px).
- Noise test, small markers (n = 315): 100% up to σ = 0.5, then 97.1% at 1, 81.3% at 1.5, 66.3% at 2, 34.3% at 3 (12 wrong ids). Medium markers first drop at σ = 2, large at σ = 3.
- Rule of thumb: reading breaks when the corner error is about ¼ of a cell.
- Network target: σ ≤ 0.5 px on small markers, about OpenCV's level (median 0.25 px, p95 0.64 px). We'll probably need a corner-polishing step after the CNN.

## Concepts learned
- Hamming distance ("wrong bits"), d, fixing up to (d − 1) // 2 errors, and detecting more.
- Why 3 flips can give a wrong id even with the cut-off. About 5% of random 16-bit patterns pass the cut-off.
- Oracle test: isolate one stage by giving it perfect inputs.
- Corner error matters relative to cell size, not in absolute pixels.
- Broadcasting, `argmin` + `unravel_index`, `Counter`, `~` on NumPy bools, `.copy()` vs views, `or` stopping early.

## Open questions
- `max_wrong=0` vs `1` in the noise test: how many correct reads lost vs wrong ids prevented?
- Does the ¼-cell rule still hold with blur or noise?
- Real network errors may be linked (shift or scale), not independent per corner.
- Still open from last session: why does the frame break OpenCV? Today's clue: our reader decodes the markers OpenCV failed to decode, so its corners are the likely cause.

## Next step
Run the `max_wrong=0` vs `1` comparison in `06_corner_noise.py` (one-line change, predict first). Then plan step 2: the generator makes training patches plus their answers, and we draw them to check.
