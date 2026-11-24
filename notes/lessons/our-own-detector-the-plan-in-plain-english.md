# Our own detector: the plan in plain English

## What the detector has to do
Picture handing someone a photo and asking "where are the markers, and which ones are they?" They would do three things:

1. **Spot** each marker: "there's one here, one there".
2. **Trace** it: put a finger on each of its 4 corners.
3. **Read** it: look at the black and white squares inside, like a tiny barcode, to get its number (id).

Our detector does the same three jobs.

| Job | Who does it | Learns from examples? |
|---|---|---|
| 1. Spot | the network (PyTorch) | yes |
| 2. Trace the corners | the network (PyTorch) | yes |
| 3. Read the id | plain code (the "reader") | no, it just compares with an answer key |

## Do we have labelled data for training?
Yes. A network learns by seeing many examples **together with the right answers** (labels). It guesses, gets told how wrong it was, and adjusts itself a little. That repeats thousands of times.

Our generator drew every marker itself, so it knows exactly where each corner is and which id it is. That means every image comes with its answers for free. This is the big advantage of synthetic data: no one has to label anything by hand.

- **Training images:** made fresh by the generator, using seeds other than the test seed.
- **Validation images:** another small separate set, used to pick settings.
- **Test set (`data/synthetic_v2`):** only used at the very end to score the detector, like an exam the student never sees while studying. If we tuned on it, the score would look better than it really is.

## What is OpenCV for, then?
The network is built with **PyTorch**, not OpenCV.

OpenCV is just a toolbox we use around the network:
- to **draw** marker pictures (the generator already does this)
- to **un-stretch** a tilted marker into a flat square (homography)
- to **run the OpenCV detector** we compare against

## The reader (job 3), step by step
1. Take the 4 corners the network found.
2. Un-stretch the marker into a flat square.
3. Cut the square into a 6×6 grid. The outer ring is the black border. The inner 4×4 cells are the 16 bits (white = 1, black = 0).
4. Compare those 16 bits with the **answer key**: the patterns of all 50 markers.
5. The closest pattern gives the id. The number of bits that didn't match tells us how sure to be (0 wrong bits = very sure).

### Why the answer key holds each pattern 4 times
A marker can be photographed turned any way. Turned a quarter turn, its bits look different. So the answer key stores every marker's pattern **in all 4 turns** (0, 1, 2 and 3 quarter turns). Whichever turn matches best also tells us which way up the marker is, which tells us which corner is its real top-left.

### The answer key array
`reference` has shape `(50, 4, 4, 4)`. Read it as:

- 50 markers
- each drawn in 4 turns
- each turn is a 4×4 grid of bits

So `reference[7, 1]` means **"the 4×4 bit pattern of marker number 7, turned one quarter turn"**. `reference[7, 0]` is marker 7 the normal way up, and `reference[7, 2]` is marker 7 upside down.

### How we build it
- Ask OpenCV to draw a marker only 6 pixels wide. Then each pixel is exactly one cell.
- Cut off the outer ring of pixels (the black border). What's left is the 4×4 bits.
- Rotate each pattern 4 times with `np.rot90`.

## Why build the reader before the network
- It's short and needs no training.
- We can test it with **perfect corners** taken straight from the labels. If it fails there, the bug is in the reader, not the network.
- Then we nudge those perfect corners a little at random and watch when reading starts to fail. That tells us how accurate the network's corners need to be. It's our accuracy target.

## The overall plan
1. **Reader:** answer key, un-stretch, read bits, match. Test with perfect corners, then nudged corners.
2. **Training data:** the generator makes small image pieces plus their answers, and we draw them to check.
3. **Network v0:** a tiny network that only does job 1 (a map with a bright spot at each marker centre).
4. **Add job 2** (corner steps from each centre), plug in the reader, score on v2: our first results row.
5. **Improve one thing at a time,** with a prediction before and a comparison after.
6. **Near-edge stress set,** then harder images (blur, noise, lighting).

## Check questions
1. Where do the training labels come from, and why don't we need to label anything by hand?
2. Why must `data/synthetic_v2` never be used while training or picking settings?
3. Which of the three jobs does the network do, and which does plain code do?
4. In plain words, what is `reference[3, 2]`?
5. Why does the answer key store every marker 4 times?
