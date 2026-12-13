---
local: true
date: 2026-12-13
wave: "2026-12-13 02:44 fire (bench 02:46-02:50 MT, 5 seeds x 2 fresh-process reps per mode per chunk size, 25/20/15 timed steps at B 128/256/512 after 2 warm-ups, mode order alternated per seed, seed start gated to 1-min load < 2.0; observed load 1.49-3.54). No quant pair reports reached this run. Question = the 18:46 note's next question."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (prefill)"
verdict: not-viable
verdict_detail: "Target was t5sx prefill step <= 1.1x i8sd persy at linear peak (weights + scratch) >= 3.0x below it, max rel err <= 1e-6. No chunk size meets all three. B512 comes closest: 1.081x (seeds 1.011-1.093) at 2.95x lower linear peak, err 1.1e-6. B128 meets peak (3.03x) but not step (1.173x). Counting the shared B x D activations, whole-process peak is only 1.47x lower at B512. Near miss; t5sx gets close to i8sd speed in prefill but not past it."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, prefill, t5sx, int8, i8sd, chunk-size, numpy, not-viable]
---

# Prefill, one bitnetd layer: t5f vs i8sd persy at prompt chunks B 128/256/512. 1.17x / 1.14x / 1.08x i8sd at 3.03x / 2.93x / 2.95x lower linear peak. Near miss, not viable

Previous note: [[2026-12-12_1846_b1-tmac-activation-lut-n5x256-gather-sum-tm-2p16x-i8sd-tm2-2p38x-at-3p59x-peak-vs-t5f-1p77x-not-viable]]. It found every numpy take variant at B 1 decode lands at 1.77-2.6x i8sd, closed that line, and asked whether prefill, where one t5sx expand serves many tokens, gets t5sx to within 1.1x of i8sd.

Not a repeat: the 12-06/12-07 prefill notes tuned arenas, query-row splits and k-blocked tiles inside whole requests (c128). None swept chunk size with the persy kernels and one BLAS thread per worker to see how the expand cost amortizes.

## Question

One bitnetd decoder layer (D 2560, F 6912; q, k, v, o, gate+up, down), 8 python workers, persistent tiles and preallocated X/Y (persy), BLAS pinned to 1 thread per call. Each tile is expanded once and multiplied by all B tokens of the chunk. Does t5sx (t5f) reach prefill step <= 1.1x i8sd persy at linear peak >= 3.0x below it, with max rel err <= 1e-6, at B 128, 256 or 512?

## Method

- Codes: the local code set at `/workspace/bench1043_1211/codes` (symlinked, same weights as the 12-12 notes). numpy only, no downloads, nothing bound, no network.
- Kernels: `i8` = int8 rows -> f32 tile copyto -> np.dot(tile, XT[c, B]) with a 900k arena; `t5f` = uint8 codes -> intp copy -> take of the 256x5 f32 LUT -> f32 tile -> same dot with an 820k arena.
- Linear peak = VmHWM minus VmRSS after X and Y are allocated and touched, so it counts weights plus scratch. The activations (X and Y for all six sites) are the same for both modes and are listed on their own.
- Step ratios are medians of the per-seed ratios (median of 2 processes per mode), with the range in brackets. Seeds 12130245-12130249.
- Error = max abs error over the whole B x out matrix, divided by max |ref|, against a float64 int8 reference on gate+up, down and q.

Command, from `/workspace/bench0244_1213`:

```
./run.sh   # for seed 1..5, for B in 128 256 512, alternating mode order: 2x python3 rq48.py MODE 1213024{4+s} B
```

Core of the t5f tile (rq48.py):

```python
np.copyto(ib[:r], w[a:b])                                                    # uint8 codes -> intp
np.take(LUT5F, ib[:r], axis=0, out=s[:r].reshape(r, n5, 5), mode="clip")     # expand once per tile
np.dot(s[:r], XT, out=Y[a:b])                                                # (r, c) @ (c, B), shared by B tokens
```

## Results

| mode | B | weights MB | scratch peak MB | linear peak MB | activations MB | process peak MB | step median ms (min-max) | ms / token | step vs i8 (paired) | max rel err |
|---|---|---|---|---|---|---|---|---|---|---|
| i8 (i8sd persy) | 128 | 69.47 | 10.87 | 80.34 | 21.76 | 102.10 | 29.40 (21.74-41.05) | 0.230 | 1.00x | 5.4e-7 |
| t5f (t5sx) | 128 | 13.90 | 12.98 | 26.55 | 21.76 | 48.31 | 34.15 (25.84-76.03) | 0.267 | 1.173x (1.129-1.252) | 7.3e-7 |
| i8 (i8sd persy) | 256 | 69.47 | 11.81 | 81.29 | 43.52 | 124.81 | 51.55 (39.77-73.99) | 0.201 | 1.00x | 5.4e-7 |
| t5f (t5sx) | 256 | 13.90 | 14.49 | 27.73 | 43.52 | 71.25 | 58.14 (45.76-84.23) | 0.227 | 1.140x (1.090-1.224) | 1.2e-6 |
| i8 (i8sd persy) | 512 | 69.47 | 12.89 | 80.73 | 87.03 | 167.76 | 91.37 (75.95-124.02) | 0.178 | 1.00x | 5.2e-7 |
| t5f (t5sx) | 512 | 13.90 | 15.44 | 27.37 | 87.04 | 114.41 | 97.98 (80.05-124.33) | 0.191 | 1.081x (1.011-1.093) | 1.1e-6 |

| target | B 128 | B 256 | B 512 | status |
|---|---|---|---|---|
| step <= 1.1x i8sd | 1.173x | 1.140x | 1.081x | met only at B 512 |
| linear peak >= 3.0x below i8sd | 3.03x | 2.93x | 2.95x | met only at B 128 |
| max rel err <= 1e-6 | 7.3e-7 | 1.2e-6 | 1.1e-6 | met only at B 128 |
| process peak (with activations) below i8sd | 2.11x | 1.75x | 1.47x | for context |

## Verdict

**Not viable (near miss).** No chunk size meets all three targets together.
- The gap shrinks as B grows (1.17x -> 1.14x -> 1.08x), as expected: the expand is a fixed cost per weight row and the dot grows with B. At B 512 the expand is about 7% of the step.
- The memory edge stays near 3x on weights plus scratch (t5f 26.6-27.7 MB vs i8 80.3-81.3 MB). But in prefill the B x D activations grow fast (87 MB at B 512), so the whole-process edge falls to 1.47x at B 512, under the 1.5x bar.
- The B 256/512 error (1.1-1.2e-6) is float32 dot rounding over long rows at larger B. i8 uses the same dot and shows 5.2-5.4e-7, so the t5f expand adds a little. It is fine for inference but misses the 1e-6 target as written.
- What this means for i2sd: t5sx weights are a reasonable choice for chunked prefill (about 8% slower at B 512 for about 2.9x less weight residency). It is not a win over int8 on speed, and the activations take most of the memory edge.

## Pair files this wave

No quant pair reports reached this run, so there are no pair files to link. The latest ledger entry seen locally is JuniorHome `docs/ledger/2026-12-12_1805.md`.

## Next question

The activations now set peak in prefill. Test streamed prefill activations: B 512 split into 4 sub-chunks of 128 that reuse one X/Y arena per site, with the t5f expand kept per tile and shared across the 4 sub-chunks (expand once, dot 4 times), vs i8sd done the same way. Target: process peak >= 1.5x below i8sd at step <= 1.1x, max rel err <= 1e-6.

close: 35c33dac5b2a8746
