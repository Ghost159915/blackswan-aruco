# Synthetic v2: selection bias, canvas size and comparing across datasets

## Goal of the session
Fix the size skew in the synthetic generator, build `data/synthetic_v2`, and rerun the frozen OpenCV baseline on it. Then learn how to compare detectors fairly across datasets.

## 1. Log-uniform sizes and the expected split
Sides are drawn log-uniform in $[20, 200]$ px, so every doubling of size gets the same share:

$$P(a \le s < b) = \frac{\ln(b/a)}{\ln(200/20)}$$

| Bin | Factor | Expected share |
|---|---|---|
| 20–40 px | 2× | $\ln 2 / \ln 10 \approx 30.1\%$ |
| 40–80 px | 2× | $\approx 30.1\%$ |
| 80–200 px | 2.5× | $\ln 2.5 / \ln 10 \approx 39.8\%$ |

Log-uniform doesn't mean "more small than large". The large bin gets the most only because it spans a wider factor.

## 2. Selection bias in the generator
**Selection bias:** each draw is fair, but the filter that decides which draws survive isn't. Big markers have big footprints, so they collide more and get filtered out.

| Version | What happens on a collision | Markers kept | Split <40 / 40–80 / >80 |
|---|---|---|---|
| v1 | redraw size and position | 1200 | 51% / 32% / 17% (612/381/207) |
| fix 1 | keep size, redraw position; skip after 50 tries | 981 | 37% / 36% / 27% |
| fix 2 | + place largest first | 1015 | 36% / 35% / 29% |
| fix 3 | + 1920×1080 canvas | 1200 | 26% / 33% / 41% |

Fix 1 moved the bias from the redraws to the skips. Fix 2 barely helped. Fix 3 removed the cause.

## 3. Why ordering didn't help: a capacity limit
`random_corners` keeps the centre one side away from each edge, so the centre lives in a band of size $(W - 2s) \times (H - 2s)$. The footprint radius (including the quiet zone) is about

$$r \approx \frac{s}{\sqrt{2}} \cdot \frac{8}{6}$$

and two markers fit only if their centres are at least $2r$ apart.

For $s = 200$ on 640×480: the band is 240×80, so the farthest two centres can be is $\sqrt{240^2 + 80^2} \approx 253$ px. The required gap is $2r \approx 376$ px, so **two such markers can never fit**, however many tries you allow.

- Placement order only helps when small markers fragment space that exists. It can't create space.
- More `max_tries` doesn't help either, because no free spot exists.
- Fewer markers per image or a bigger canvas removes the cause. A phone video frame (1920×1080) also matches the target use.

## 4. Checking whether a share is just noise
Standard error of a share $p$ from $n$ samples:

$$SE = \sqrt{\frac{p(1-p)}{n}}$$

For $p = 0.3$ and $n = 1200$, $SE \approx 1.3\%$. The measured 26% is about 3 SE low. `scripts/check_size_split.py` drew 1200 sides alone under 5 seeds and got 28.4–30.5%, so the sampler is fine. The 26% is still unexplained (it could be partly noise plus measuring the side from jittered corners). Left open; the split is recorded instead.

## 5. A seed alone doesn't define a dataset
The same seed with different settings (canvas, `max_jitter`, size range) gives a different dataset, because the settings change how the random numbers are used. `labels.json` `meta` now records `canvas` and the **measured** `size_split`, not the nominal 30/30/40.

## 6. Overall recall is a weighted average, so it depends on the data mix
$$\text{recall} = \sum_b w_b \cdot \text{recall}_b, \quad w_b = \frac{n_b}{n}$$

v2's bigger frame has about 3× fewer near-edge markers, so overall recall rose although OpenCV didn't change.

| Detector | Data | Recall | edge_rel 0.17–0.33 | edge_rel 0.33–0.5 | Median err | p95 err |
|---|---|---|---|---|---|---|
| OpenCV | v1 (640×480) | 0.963 ± 0.005 | 0.436 ± 0.079 (n=39) | 0.768 ± 0.043 (n=95) | 0.25 px | 0.64 px |
| OpenCV | v2 (1920×1080) | 0.989 ± 0.003 | 0.500 ± 0.144 (n=12) | 0.854 ± 0.055 (n=41) | 0.22 px | 0.57 px |

The fine bins agree within about 1 combined SE, so the edge mechanism doesn't depend on the canvas.

**Mix effects one level down:** merging all `edge_rel < 0.5` gives v1 0.672 vs v2 0.774. That looks like a difference, but it comes only from v1 having a bigger share of the very hard 0.17–0.33 markers. The extreme case, where the merged trend reverses every sub-bin, is **Simpson's paradox**.

The same effect shows up elsewhere:
- `err_median_norm` halves on v2 (more large markers, and error divided by side shrinks).
- `mean_perimeter_ratio` goes 0.992 → 0.995. A constant inward shrink of $c$ px gives a ratio of about $1 - c/s$, so bigger markers bring it closer to 1. This supports the shrink idea but doesn't prove it.

**Rule:** compare detectors per fine bin, on the same dataset, not on headline recall.

## 7. How much data a comparison needs
Two recalls from independent samples:

$$SE_{\text{diff}} = \sqrt{SE_1^2 + SE_2^2}$$

Call a difference real at about $\ge 2\,SE_{\text{diff}}$. Example: 0.90 vs 0.854 at $n = 41$ gives $SE_{\text{diff}} \approx 0.072$ and a gap of 0.046, which is about 0.6 SE. That's only 2 markers, so it's not a real result. To show that gap at 2 SE:

$$n \ge \frac{p_1(1-p_1) + p_2(1-p_2)}{(\text{gap}/2)^2} \approx \frac{0.215}{0.023^2} \approx 400$$

Two fixes:
- **Stratified stress set:** place every marker near the frame (for example `edge_rel` uniform in 0.17–0.6) so each fine bin gets about 400 markers.
- **Paired comparison:** both detectors run on the same markers, so count only the markers where they disagree. This is more sensitive than comparing two independent recalls.

## Code changes
- `src/data/synthetic.py`: `find_free_spot(rng, side, ...)` takes the side and only redraws position. `make_image` draws all sides up front, sorted largest first.
- `scripts/03_make_dataset.py`: 1920×1080 canvas, writes `data/synthetic_v2`, and `print_size_split` returns the shares, which are saved in `meta`.
- `scripts/check_size_split.py`: sampler-only check across seeds.
- `scripts/04_run_baseline.py`: data dir from `sys.argv[1]` (default v1 so the frozen baseline reproduces), miss crops go to `outputs/misses/<dataset>/`.

## Check questions
1. Redrawing the size after a collision is fair on every single draw. Why does the kept set still skew small?
2. Why can't placing markers largest first, or raising `max_tries`, fix the skew on 640×480?
3. Two runs use `SEED = 0` but different `max_jitter`. Same dataset? What else must `meta` record?
4. Overall recall rose from 0.963 to 0.989 between v1 and v2 with the same detector. Explain why without saying "it got better".
5. Detector A gets 0.90 and B gets 0.85 on a bin with n = 40. Roughly how many markers per bin would you need before calling A better?
6. Why can a merged "near-edge" bin show a difference that none of its sub-bins show?
