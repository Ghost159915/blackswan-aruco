# Reading the marker: wrong bits, the safe cut-off, and how good corners must be

Job 3 of the detector (the reader) is done: `src/decoding/decoder.py`. This note covers how it decides an id, when it should give up, and what we learned by testing it.

## The reader in four steps
1. **Answer key:** the 16 bits of all 50 markers, each in 4 turns. Shape `(50, 4, 4, 4)`.
2. **Flatten:** use the 4 corners to un-stretch the marker into a 48×48 square (8 px per cell).
3. **Cells to bits:** average the middle of each cell (skip the grey edges), then call it white if it's brighter than halfway between the darkest and brightest cell.
4. **Bits to id:** count how many bits differ from every pattern in the answer key and take the closest.

All four steps are wrapped in one function, `decode(image, corners, reference)`. It returns `(id, turns, wrong bits)`, or `None` when it gives up.

## Wrong bits (Hamming distance)
- **Hamming distance** means the number of positions where two bit patterns differ. We call it "wrong bits".
- Example: `1011` vs `1001` differ in one spot, so the distance is 1.

## How far apart are the markers? (d)
- **d** is the smallest number of wrong bits between any two different markers, counting all turns.
- For DICT_4X4_50, **d = 4**. That's small: 16 bits isn't much room to keep 200 patterns (50 × 4 turns) apart.
- A marker is also at least 4 bits from itself turned. So the turn (which corner is top-left) is never ambiguous.

## The safe cut-off
- Think of two houses 4 steps apart. From 1 step away you always know which one is nearer. At 2 steps you could be exactly halfway.
- Rule: fix up to **(d − 1) // 2** wrong bits. Here that's **1**. Above that, return `None` ("not a marker").
- With 1 wrong bit, the right marker is 1 away and every other one is at least 3 away, so there's no tie.
- With 3 wrong bits, the reading can land 1 bit from a *different* marker. The cut-off can't catch that, and it gives a confident wrong id.
- **Why give up instead of guessing:** a missed marker costs a little recall. A wrong id is a false positive that something might act on.
- **Random junk:** about 200 × 17 / 65,536 ≈ 5% of random 16-bit patterns still pass. So the reader alone isn't a full "is this a marker?" filter.

## Test 1: perfect corners (oracle test), `scripts/05_decode_oracle.py`
- v2: **1200/1200 correct, all with 0 wrong bits**. v1: the same.
- Even the smallest marker (about 18 px, about 3 px per cell) reads perfectly.
- Meaning: the reader isn't the weak spot. Later failures will come from finding markers or finding corners.
- Side note: in v1, OpenCV failed to decode 21 markers. Our reader decodes all of them with true corners. So OpenCV's decoding failures most likely came from its own corner estimates (a clue, not proof).

## Test 2: nudged corners (noise test), `scripts/06_corner_noise.py`
Every corner's x and y gets a random nudge with typical size σ (sigma). About 2/3 of nudges are smaller than σ. Seed 0, v2, 315 / 396 / 489 markers per bin.

| σ (px) | 0-40 px | 40-80 px | 80+ px |
|---|---|---|---|
| 0 | 100% | 100% | 100% |
| 0.25 | 100% | 100% | 100% |
| 0.5 | 100% | 100% | 100% |
| 1 | 97.1% (9 rejected, 0 wrong) | 100% | 100% |
| 1.5 | 81.3% (57, 2) | 100% | 100% |
| 2 | 66.3% (104, 2) | 99.0% (4, 0) | 100% |
| 3 | 34.3% (195, 12) | 83.1% (66, 1) | 99.8% (1, 0) |

What it shows:
- **Reading breaks when the corner error reaches about ¼ of a cell,** whatever the marker size. Bigger markers have bigger cells, so they put up with bigger errors.
- **The cut-off mostly works.** It turns most bad reads into rejections, but a few (3+ wrong bits) still slip through as wrong ids.
- **Target for the network:** σ ≤ 0.5 px on small markers. That's about OpenCV's level (median 0.25 px, p95 0.64 px on v1). A CNN alone may struggle with this, so we'll likely need a corner-polishing step after it.

Caveats:
- The noise is random and separate for each corner. Real network errors may be linked, like a shift or a scale.
- The images are clean. Blur and noise would make every number worse.
- Each bin has about 300-500 markers, so the percentages are good to about ±1-2 points.

## Open questions
- `max_wrong=0` vs `1`: how many correct reads would we lose, and how many wrong ids would we stop? This is a one-line experiment with `06_corner_noise.py`.
- Is the about-¼-cell rule the same with blurry images?

## Check questions
1. What is d for DICT_4X4_50, and why does that mean we can only fix 1 wrong bit?
2. Why can 3 wrong bits produce a confident wrong id even with the cut-off?
3. The oracle test was perfect. Why did we still need the noise test?
4. Why does a 1 px corner error hurt a 20 px marker but not a 200 px marker?
5. What corner accuracy does the network need on small markers, and how does that compare with OpenCV?
