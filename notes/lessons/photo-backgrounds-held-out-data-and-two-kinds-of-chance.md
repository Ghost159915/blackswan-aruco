# Photo backgrounds, held-out data and two kinds of chance

## Goal of the session
Put real photos into training, measure what that buys and what it costs, and decide. On the way: how to test on data the network has never seen, how to tell a real effect from luck, and how to find where a loss comes from before explaining it.

Numbers are from 3 Dec, 8,000-step screens on the PC. The full tables are in `docs/05-results.md`, section 16. The decisions are D96 to D100 in `docs/04-decisions.md`.

## 1. Junk quads: a detector can be right and still slow
Our detector works in two steps. The network proposes squares ("quads"). Then plain code polishes each quad's corners and the reader tries to read an id from it.

- **Junk quad:** a quad the network proposes where there is no marker.
- **False alarm:** a junk quad the reader accepts and gives an id.

Think of a guard at a door. He turns every fake ticket away, so nobody gets in who shouldn't. But he checks each ticket by hand, so a crowd of fakes makes the queue long. The guard is the reader. The crowd is the junk.

| On `dev_photo` | Trained without photos | Trained with photos |
|---|---|---|
| Junk quads a picture | about 60 | 0.3 |
| False alarms in 300 pictures | 2 and 1 | 0 and 0 |
| Time a picture | 410 to 426 ms | 34 ms |

The false alarms were already near zero. The time was not. Roughly:

$$\text{time} \approx \text{network} + (\text{time per quad}) \times (\text{number of quads})$$

From the two rows: $(410 - 34) / 58 \approx 6.5$ ms for each junk quad on the PC.

**Lesson:** recall and false alarms are not the whole score. Count the candidates and time the detector on the kind of picture it will meet. Every set we had before used drawn backgrounds, so this cost was invisible.

## 2. Why photos fix it
A network only learns what it is shown. Our drawn backgrounds have blobs, lines and a few shapes. Real photos have windows, tiles, keyboards, printed text: things with corners and dark-light squares.

- **Negative example:** a picture of something that is *not* a marker. The network learns "this is background" from it.

Photos are full of hard negative examples. One training scene in ten on a photo was enough to take the junk from 60 a picture to 0.3.

## 3. Hold data out before you train
- **Held-out data:** data put aside before training. The network never sees it. It is only used to test.

We moved 1,000 of the 5,000 photos out *before* building the bank. The order matters. Once the bank is built from all the photos, nobody can say which ones the network has seen, and a test on seen photos mostly shows memory.

The held-out photos are split again, 500 for `dev` and 500 for `test`. We look at `dev` while we make choices. Every choice made by looking at a set makes that set a little bit "seen", so the final numbers come from `test`, which nobody has looked at.

**Limit:** the held-out photos are from the same collection as the training photos. That tests *new photos*, not a *new kind of place*. Our own recorded clips are the test for that.

## 4. One change, against the right baseline
- **Baseline:** what a change is compared with.

Two choices made this screen readable.

- **The baseline is the recipe we will ship.** The plan said to compare with `b_base`. But the final network will train on pages and small markers too, so we compared with `b_page_small`. Good thing: the cost we found is on small markers, and `b_base` has none in training.
- **Only one thing moves.** Shares add to 100%, so photos must take their 15 points from somewhere. We took all of it from base and left pages and small markers alone.

The test set follows the same rule. `dev_photo` is `dev_clean` with photos behind it and nothing else changed. So a different score can only come from the photos.

## 5. Write the prediction first
Before the first result we wrote: the older sets stay within noise, and on photos there are fewer false alarms at the same recall.

| Predicted | Happened |
|---|---|
| Fewer false alarms on photos | Yes, but that was the small part. The big effect was junk and time |
| Same recall on photos | It went up |
| Older sets within noise | Yes for five. `dev_small` fell |

A prediction that comes true teaches little. The two misses showed what we had not understood: where the cost of junk really lands, and that the network was working outside its training on small markers.

## 6. Two kinds of chance
A difference between two runs can be luck in two separate ways.

**(a) Which pictures happen to be in the set.** A different 300 pictures would give a slightly different number. The usual error bar is

$$SE = \sqrt{\frac{p(1-p)}{n}}$$

with $n$ the number of markers. It assumes every marker is its own coin flip. Ours are not: six markers share one picture, with its blur and its background. One very blurred picture can lose all six. That is one unlucky draw, not six.

- **Bootstrap over pictures:** pretend we drew the set again. Pick 300 pictures at random from our 300, letting pictures repeat. Work out the difference between the two runs on that pick. Do it 4,000 times. The middle 95% of the answers is the range.

**(b) Which seed the training used.** Training starts from random weights and meets the scenes in a random order. Two runs of one recipe never match exactly.

- **Seed gap:** the difference between two runs of the same recipe with different seeds.

Worked example, in markers read (photos minus no photos):

| Set | Seed 1 | Range over pictures (seed 1) | Seed 2 | Verdict |
|---|---|---|---|---|
| `dev_page` | −12 | −26 to +1 | 0 | chance |
| `dev_small` | −25 | −43 to −7 | −29 | real |

The range for `dev_page` includes zero, so seed 1 could not say. Seed 2 said no. The range for `dev_small` stays below zero, and seed 2 agreed.

**Rule:** an effect counts when the range over pictures does not reach zero, a second seed shows the same sign and size, and it is bigger than the seed gap (here 9 and 13 markers on `dev_small`).

## 7. Break a number down before explaining it
"`dev_small` lost 27 markers" sounds like "photos hurt small markers". By size it reads differently:

| Side | Found without photos | Found with photos |
|---|---|---|
| 8 to 10 px | 0.857 | 0.808 |
| 10 to 12 px | 0.995 | 0.996 |
| 12 px and up | 1.000 | 1.000 |

All of the loss is in one band. That changed the explanation, and with it the fix:

- Before the table: put photos behind small markers.
- After the table: the network was never taught these sizes, so teach them.

This is the same idea as the mix effects in the synthetic-v2 lesson: one headline number hides *where* something happens.

## 8. What a network does outside what it was taught
The `small` kind draws markers of 10 to 28 px. A marker with an edge under 8 px is in the picture but is "neither rewarded nor punished". So no network here was ever taught a marker under 10 px.

- **Carry-over** (the technical word is *extrapolation*): what a network does on inputs outside its training, guessed from what it learned nearby.

Our networks still found 86% of the 8 to 10 px markers. That was carry-over from larger markers. It is fragile. Photos taught the network that small square texture is usually background, and the carry-over dropped to 81%. The sizes it *was* taught did not move at all.

**Lesson:** if a condition matters, put it in training. Do not count on carry-over, because any other change to training can shift it.

Why was the floor at 10 px? On 27 Nov the plain reader gave wrong ids below 10 px, so there was no point finding markers it could not read safely. Since then the learned reader reads those sizes without wrong ids. The decision was right when it was made, and its reason has changed. Writing the reason down next to the decision is what lets us see that.

## 9. Adding a setting without changing old data
- **Reproducible:** the same code and the same seed give the same pictures, bit for bit.

Random numbers come out of a generator in a fixed sequence. If new code draws one extra number, every number after it shifts, and every picture changes. Then no old result can be rebuilt.

The generator already did this: draw one number, and use a photo if it is under 0.7. The new setting `photo_share` only replaces the 0.7. Still one draw, in the same place. We then checked: three old sets built with the old and the new code are identical byte for byte.

One more guard. `10_make_testsets.py` writes every set to a folder with a fixed name. Its `--backgrounds` flag used to apply to every set. One careless run would have replaced our test sets with different pictures under the same names, silently. Now the flag reaches only the two photo sets.

## 10. The trade, and how we decided

| | Without photos | With photos |
|---|---|---|
| Time on a busy real background | 410 to 426 ms | 34 ms |
| Found at 8 to 10 px | 0.857 | 0.808 |
| Everything from 10 px up | same | same |

Photos stay. The gain is large and it is about the 20 FPS target. The cost is small, sits in one narrow band, and has a likely fix: teach the network markers from about 7 px.

## Still open
- Does teaching 7 to 10 px bring the band back, and do wrong ids stay at zero when more tiny quads reach the reader?
- The same test on the live frames from the Mac.
- How much of the 410 ms is the polish and how much the reader.

## Check questions
1. On `dev_photo` the network trained without photos had only 2 false alarms in 300 pictures. Why was it still not usable at 20 FPS?
2. Why did the 1,000 photos have to be moved out *before* the bank was built, and not after?
3. Why was `b_page_small` a better baseline than `b_base` for this screen? What would we have missed with `b_base`?
4. `dev_page` showed −12 markers with seed 1. Name the two checks that told us not to believe it, and what each one asks.
5. Why resample whole pictures and not single markers?
6. The loss on `dev_small` was all at 8 to 10 px. Why did the network find any markers there at all, and why did photos reduce it?
7. `photo_share` replaced a fixed 0.7. Why does it matter that the code still draws exactly one random number there?
8. Give one reason the 10 px floor was right on 27 Nov, and one reason to look at it again now.
