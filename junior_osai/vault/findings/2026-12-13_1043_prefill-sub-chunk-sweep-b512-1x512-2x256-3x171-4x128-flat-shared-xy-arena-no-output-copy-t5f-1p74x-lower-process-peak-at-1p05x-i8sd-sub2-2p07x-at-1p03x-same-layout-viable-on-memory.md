---
local: true
date: 2026-12-13
wave: "2026-12-13 10:43 fire (bench 10:44-10:53 MT, 5 seeds x 2 fresh-process reps per kernel per layout, 12 timed steps after 2 warm-ups, kernel order alternated per seed, seed start gated to 1-min load < 2.0; observed load 1.80-4.31, busy box again). No quant pair reports reached this run. Question = the 05:49 note's next question."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (prefill)"
verdict: viable
verdict_detail: "On memory, against i8sd in the same layout. The stated target (process peak >= 1.8x below i8sd same layout at a step <= 1.1x i8sd shared) was missed: 2x256 reaches 2.07x but at 1.27x i8sd shared. With flat contiguous arenas and no per-site output concatenate copy, t5f shared (1x512) peaks at 72.07 vs 125.66 MB (1.74x lower, up from 1.53x at 05:49) at 1.048x the step (seeds 0.99-1.26), err 8.6e-7. 2x256 is 49.89 vs 103.35 MB (2.07x) at 1.028x same-layout step. 3x171 adds little memory and costs speed."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, prefill, t5sx, int8, i8sd, activations, arena, sub-chunk, numpy, viable]
---

# Prefill sub-chunk sweep at B 512 through one flat X/Y arena: t5f is 1.74x lower process peak than i8sd at 1.05x its step (1x512), 2.07x at 1.03x same-layout (2x256). Viable on memory; the 1.8x-at-1.1x-vs-shared target was missed

Previous note: [[2026-12-13_0549_streamed-prefill-activations-b512-shared-xy-arena-t5f-1p53x-lower-process-peak-at-0p96x-i8sd-sub4-2p20x-at-1p16x-e1d4-no-gain-viable-on-memory-narrow]]. It found a shared X/Y arena gives t5f a 1.53x lower process peak at 0.96x i8sd, and 4x128 sub-chunks 2.20x at 1.16x. It asked for the middle: 2x256 and 3x171.

Not a repeat: 05:49 measured 1x512 and 4x128 with 3-D arenas and a per-site `np.concatenate` of the output. This run sweeps 1/2/3/4 sub-chunks with flat contiguous arenas and returns the Y view (no output copy).

## Question

One bitnetd decoder layer (D 2560, F 6912; q, k, v, o, gate+up, down), 8 python workers, persistent tiles, BLAS 1 thread per call, B 512 prompt tokens split into NS near-equal sub-chunks (NS 1, 2, 3, 4; bounds from `linspace`, so 3 gives 170/171/171). Each sub-chunk runs all six sites through one X arena and one Y arena sized to the largest site x largest sub-chunk, so each weight tile is expanded NS times. Target: t5f process peak >= 1.8x below i8sd in the same layout at a step <= 1.1x i8sd shared (NS 1), max rel err <= 1e-6.

## Method

- Codes: `/workspace/bench1043_1211/codes` (symlinked; same weights as the 12-12, 02:44 and 05:49 notes). numpy only, nothing installed, nothing bound, no network.
- Kernels unchanged from rq48/rq49: `i8` = int8 rows -> f32 tile copyto -> np.dot (900k arena); `t5f` = uint8 codes -> intp copy -> take of the 256x5 f32 LUT -> f32 tile -> np.dot (820k arena).
- Arenas: `XA`/`YA` are flat f32 buffers; each (site, chunk) uses `XA[:cols*nb].reshape(cols, nb)` so the dot `out=` stays contiguous for odd chunk widths. The site returns the Y view; rq49 returned `np.concatenate(list(Y3), 1)`, a fresh out x 512 copy per site, which is why NS 1 here peaks lower than the 05:49 "shared" row for both kernels.
- Process peak = VmHWM minus VmRSS after the inputs (512 x 2560 and 512 x 6912 f32 stand-ins, same for both kernels) are built. The per-site input transpose-copy into the arena is in the timed step.
- Step ratios are medians of per-seed ratios (each the median of 2 processes), range in brackets. Seeds 12131044-12131048.
- Error = max abs error over the full 512 x out output (assembled from the sub-chunks), divided by max |ref|, vs a float64 int8 reference on gate+up, down and q.

Command, from `/workspace/bench1043_1213`:

```
./run.sh   # for seed 1..5 (load-gated), for NS in 1 2 3 4, alternating kernel order: 2x python3 rq50.py KERN NS 1213104{3+s}
```

The layout core of rq50.py:

```python
BND = np.linspace(0, 512, NS + 1).astype(int); CH = list(zip(BND[:-1], BND[1:])); SB = max(b - a for a, b in CH)
XA = np.full(max_cols * SB, 0.0, np.float32); YA = np.full(max_out * SB, 0.0, np.float32)
def site(k, t0, t1):
    X = XA[:c * nb].reshape(c, nb); Y = YA[:o * nb].reshape(o, nb); X[:i] = XIN[i][t0:t1].T
    ... per worker: expand tile (copyto / take LUT5F) -> np.dot(s[:r], X, out=Y[a:b]) ...
    Y *= g[:, None]; return Y
for t0, t1 in CH:
    for k in sites: site(k, t0, t1)
```

## Results

| kernel | NS (chunks) | weights MB | act MB | linear peak MB | process peak MB | step median ms (min-max) | step vs i8 same NS (paired) | step vs i8 NS 1 (paired) | max rel err | load |
|---|---|---|---|---|---|---|---|---|---|---|
| i8 (i8sd) | 1 (512) | 69.47 | 42.47 | 83.19 | 125.66 | 130.5 (110.6-149.2) | 1.000 | 1.000 | 4.7e-7 | 1.80-3.07 |
| t5f (t5sx) | 1 (512) | 13.90 | 42.48 | 29.60 | 72.07 | 136.7 (121.2-169.0) | 1.048 (0.992-1.261) | 1.048 (0.992-1.261) | 8.6e-7 | 1.87-2.55 |
| i8 (i8sd) | 2 (256x2) | 69.47 | 21.23 | 82.11 | 103.35 | 146.6 (126.4-178.6) | 1.000 | 1.098 (1.027-1.400) | 4.7e-7 | 1.93-3.15 |
| t5f (t5sx) | 2 (256x2) | 13.90 | 21.24 | 28.65 | 49.89 | 156.8 (132.4-182.5) | 1.028 (0.962-1.232) | 1.265 (1.088-1.413) | 8.6e-7 | 2.08-3.08 |
| i8 (i8sd) | 3 (170/171/171) | 69.47 | 14.18 | 80.90 | 95.08 | 164.0 (125.4-175.2) | 1.000 | 1.302 (0.980-1.373) | 4.7e-7 | 2.24-3.42 |
| t5f (t5sx) | 3 (170/171/171) | 13.90 | 14.19 | 27.44 | 41.62 | 190.9 (149.3-210.3) | 1.214 (0.970-1.271) | 1.374 (1.222-1.683) | 1.7e-6 (one seed, down; others <= 8.6e-7) | 2.10-3.45 |
| i8 (i8sd) | 4 (128x4) | 69.47 | 10.62 | 80.28 | 90.90 | 165.4 (139.2-198.6) | 1.000 | 1.275 (1.154-1.538) | 4.7e-7 | 2.01-4.31 |
| t5f (t5sx) | 4 (128x4) | 13.90 | 10.62 | 26.81 | 37.43 | 178.5 (151.2-219.9) | 1.080 (1.074-1.188) | 1.473 (1.239-1.663) | 8.6e-7 | 2.07-4.11 |

| NS | process peak i8 / t5f (same NS) | with 5.24 MB residual | i8 NS 1 / t5f | t5f step vs i8 same | t5f step vs i8 NS 1 | meets 1.8x at <= 1.1x vs i8 NS 1? |
|---|---|---|---|---|---|---|
| 1 | 1.744x | 1.693x | 1.744x | 1.048x | 1.048x | no (memory, 1.74x) |
| 2 | 2.072x | 1.970x | 2.519x | 1.028x | 1.265x | no (step) |
| 3 | 2.284x | 2.141x | 3.019x | 1.214x | 1.374x | no (step) |
| 4 | 2.428x | 2.253x | 3.357x | 1.080x | 1.473x | no (step) |

Peaks are VmHWM and were identical to 0.01 MB across all 10 processes per row, so they do not depend on load. Step ranges are wide (busy box, load to 4.3).

## Verdict

**Viable on memory (same-layout comparison); the stricter target was missed.**
- Dropping the per-site output concatenate copy matters more than the sub-chunk split: at NS 1 it takes i8sd 154.0 -> 125.7 MB and t5f 100.4 -> 72.1 MB, raising the t5f edge from 1.53x to 1.74x at 1.05x the step. This applies to i2sd prefill directly: write site outputs in place, never concatenate.
- 2x256 is the best balance: 2.07x lower process peak than i8sd run the same way, at 1.03x its step. But splitting costs both kernels speed (i8 1.10x, t5f 1.27x of i8 NS 1), so if i8sd stays at NS 1 the t5f choice is 2.52x less memory for 1.27x the time.
- 3x171 is worse than 4x128 on speed for t5f (1.21x vs 1.08x same-layout; odd widths hit a slower BLAS path) and saves only 4 MB more than 2x256. Drop it.
- Error stays at fp32 rounding; the single 1.7e-6 cell (3x171, one seed, down) is reduction-order noise on an odd width, another reason to skip NS 3.

## Pair files this wave

No quant pair reports reached this run, so there are no pair files to link. The latest ledger entry seen locally is JuniorHome `docs/ledger/2026-12-13_0505.md`.

## Next question

The step cost of NS >= 2 is the repeated expand. Hold expanded t5f tiles for one site across the two 256 sub-chunks by running chunk order site-major (site loop outside, chunk loop inside, Y written straight into a 512-wide output slice) with only the X arena at 256 width. Target: t5f process peak >= 2.0x below i8sd NS 1 at a step <= 1.1x i8sd NS 1, err <= 1e-6, on a quieter box.

close: 13068f25042b29db
