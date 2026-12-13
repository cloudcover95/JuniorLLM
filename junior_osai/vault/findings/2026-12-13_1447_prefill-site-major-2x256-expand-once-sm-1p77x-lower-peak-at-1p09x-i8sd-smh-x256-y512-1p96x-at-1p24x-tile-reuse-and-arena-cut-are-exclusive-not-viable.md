---
local: true
date: 2026-12-13
wave: "2026-12-13 14:47 fire (bench 14:49-14:57 MT, 5 seeds x 2 fresh-process reps per kernel per layout, 12 timed steps after 2 warm-ups, kernel order alternated per seed, seed start gated to 1-min load < 2.0; observed load 1.33-4.87). No quant pair reports reached this run. Question = the 10:43 note's next question."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (prefill)"
verdict: not-viable
verdict_detail: "Target (t5f process peak >= 2.0x below i8sd 1x512 at a step <= 1.1x i8sd 1x512, err <= 1e-6) missed by every layout. Site-major with the tile expanded once and dotted against both 256 chunks (SM) wins back the re-expand cost (1.089x vs 1.236x for 2x256 chunk-major) but must hold both chunks' X and Y, so its peak is 71.13 MB (1.767x), no better than 1x512. The literal form (X arena 256, Y 512, SMH) cannot reuse tiles and lands at 1.962x at 1.241x. No new gain over the 10:43 note."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, prefill, t5sx, int8, i8sd, activations, arena, site-major, tile-reuse, numpy, not-viable]
---

# Site-major prefill at B 512: expanding each t5f tile once for both 256 chunks recovers the step (1.089x i8sd) but gives back the memory (1.767x); X-256/Y-512 gets 1.962x at 1.241x. Not viable: tile reuse and the arena cut are mutually exclusive

Previous note: [[2026-12-13_1043_prefill-sub-chunk-sweep-b512-1x512-2x256-3x171-4x128-flat-shared-xy-arena-no-output-copy-t5f-1p74x-lower-process-peak-at-1p05x-i8sd-sub2-2p07x-at-1p03x-same-layout-viable-on-memory]]. It found a flat shared X/Y arena gives t5f a 1.74x lower process peak than i8sd at 1.05x its step (1x512), and 2x256 sub-chunks 2.07x same-layout but 1.27x the i8sd 1x512 step because every tile is expanded twice. It asked whether site-major order (site loop outside, chunk loop inside) lets expanded tiles be reused across the two chunks, with X arena at 256 and Y 512-wide.

Not a repeat: 10:43 ran every layout chunk-major (each sub-chunk walks all six sites). This run adds two site-major layouts and reruns 1x512 and 2x256 chunk-major as same-session controls.

## Question

One bitnetd decoder layer (D 2560, F 6912; q, k, v, o, gate+up, down), 8 python workers, persistent per-worker tiles, BLAS 1 thread per call, B 512 prompt tokens. Does site-major order with each expanded t5f tile dotted against both 256-token chunks bring the t5f process peak >= 2.0x below i8sd at 1x512, at a step <= 1.1x i8sd 1x512, max rel err <= 1e-6?

## Method

- Codes: `/workspace/bench1043_1211/codes` (symlinked; same weights as the 12-12 and 12-13 notes). numpy only, nothing installed, nothing bound, no network.
- Kernels unchanged from rq50: `i8` = int8 rows -> f32 tile copyto -> np.dot (900k arena); `t5f` = uint8 codes -> intp copy -> take of the 256x5 f32 LUT -> f32 tile -> np.dot (820k arena).
- Layouts (flat contiguous X/Y arenas, outputs left in place, no concatenate):
  - **L1**: 1x512 chunk-major (10:43 control). X c x 512, Y o x 512.
  - **L2**: 2x256 chunk-major (10:43 control). X c x 256, Y o x 256, each tile expanded twice per step.
  - **SM**: site-major; both chunks' X (2 x c x 256) and Y (2 x o x 256) resident; each worker expands a tile once and runs two dots (one per chunk). This is the only way to reuse an expanded tile across chunks, because a worker cycles through many tiles per site and cannot keep them all expanded.
  - **SMH**: site-major, literal form of the 10:43 question: X arena 256 (refilled per chunk), Y 512-wide (2 x o x 256). Each chunk is its own pool round, so tiles are re-expanded.
- Process peak = VmHWM minus VmRSS after the inputs are built. Step ratios are medians of per-seed ratios (each the median of 2 processes), range in brackets. Seeds 12131448-12131452.
- Error = max abs error over the full 512 x out output vs a float64 int8 reference on gate+up, down and q, divided by max |ref|.

Command, from `/workspace/bench1447_1213`:

```
./run.sh   # for seed 1..5 (load-gated), for LAY in L1 L2 SM SMH, alternating kernel order: 2x python3 rq51.py KERN LAY 1213144{7+s}
```

The site-major core of rq51.py:

```python
def run(k, Xs, Ys):            # each tile expanded once, dotted against every chunk in Xs
    def work(x, a0, a1):
        for a in range(a0, a1, R):
            b = min(a + R, a1); s = expand(x, w, a, b, R, c, n5)   # copyto (i8) or LUT5F take (t5f)
            for X, Y in zip(Xs, Ys): np.dot(s, X, out=Y[a:b])
    list(pool.map(lambda cc: work(*cc), [(x, o*x//W, o*(x+1)//W) for x in range(W)]))
# SM : for k in sites: run(k, [X0, X1], [Y0, Y1])            (both chunks resident)
# SMH: for k in sites: for j in 0,1: run(k, [X256 <- chunk j], [Yj])
# L2 : for j in 0,1: for k in sites: run(k, [X256 <- chunk j], [Y256])
```

## Results

| kernel | layout | weights MB | act MB | linear peak MB | process peak MB | step median ms (min-max) | step vs i8 same layout (paired) | step vs i8 L1 (paired) | max rel err | load |
|---|---|---|---|---|---|---|---|---|---|---|
| i8 (i8sd) | L1 1x512 chunk-major | 69.47 | 42.47 | 83.20 | 125.66 | 113.5 (100.8-157.1) | 1.000 | 1.000 | 5.7e-7 | 1.43-3.12 |
| t5f (t5sx) | L1 1x512 chunk-major | 13.90 | 42.48 | 29.60 | 72.08 | 124.1 (109.8-181.9) | 1.063 (0.995-1.135) | 1.063 (0.995-1.135) | 8.5e-7 | 1.51-2.95 |
| i8 (i8sd) | L2 2x256 chunk-major | 69.47 | 21.23 | 82.11 | 103.35 | 126.6 (112.3-160.2) | 1.000 | 1.121 (1.034-1.169) | 5.7e-7 | 1.33-3.65 |
| t5f (t5sx) | L2 2x256 chunk-major | 13.90 | 21.24 | 28.65 | 49.89 | 141.9 (126.1-178.3) | 1.108 (1.084-1.114) | 1.236 (1.146-1.267) | 8.5e-7 | 1.36-3.15 |
| i8 (i8sd) | SM 2x256 site-major, expand once, X+Y both chunks | 69.47 | 42.47 | 82.12 | 124.58 | 115.9 (105.7-217.0) | 1.000 | 1.027 (0.899-1.138) | 5.7e-7 | 1.35-3.38 |
| t5f (t5sx) | SM 2x256 site-major, expand once, X+Y both chunks | 13.90 | 42.48 | 28.65 | 71.13 | 119.4 (101.6-180.2) | 1.084 (0.942-1.105) | 1.089 (0.885-1.244) | 8.5e-7 | 1.40-3.52 |
| i8 (i8sd) | SMH 2x256 site-major, X arena 256, Y 512, re-expand | 69.47 | 35.39 | 82.12 | 117.51 | 132.3 (106.7-178.7) | 1.000 | 1.224 (0.956-1.389) | 5.7e-7 | 1.79-4.87 |
| t5f (t5sx) | SMH 2x256 site-major, X arena 256, Y 512, re-expand | 13.90 | 35.39 | 28.65 | 64.05 | 140.4 (122.2-222.8) | 1.071 (0.956-1.142) | 1.241 (1.085-1.408) | 8.5e-7 | 1.81-4.48 |

| layout | process peak i8 / t5f (same layout) | i8 L1 / t5f | t5f step vs i8 L1 | meets 2.0x at <= 1.1x? |
|---|---|---|---|---|
| L1 | 1.743x | 1.743x | 1.063x | no (memory) |
| L2 | 2.072x | 2.519x | 1.236x | no (step) |
| SM | 1.752x | 1.767x | 1.089x | no (memory) |
| SMH | 1.835x | 1.962x | 1.241x | no (both) |

Peaks are VmHWM and were identical to 0.01 MB across all 10 processes per row. Step ranges are wide (busy box, load up to 4.9).

## Verdict

**Not viable; the target is missed, and nothing beats the 10:43 note.**
- Tile reuse works for speed: SM runs t5f at 1.089x the i8sd 1x512 step against 1.236x for 2x256 chunk-major, so the 2x256 slowdown really is the second expand.
- But reuse needs both chunks' X and Y in memory at once, so SM peaks at 71.13 MB, the same as 1x512 (72.08 MB). Cutting the arena and reusing expanded tiles cannot both happen in this design, because each worker cycles through many tiles per site and keeping them all expanded in f32 would cost more than the arena saves.
- SMH (X 256, Y 512) saves 7 MB over SM but re-expands, so it is as slow as L2 (1.241x) with less memory gain (1.962x vs 2.519x).
- For i2sd prefill the 10:43 choice stands: 1x512 flat arena (1.743x at 1.063x this run) when speed matters, 2x256 chunk-major (2.519x at 1.236x) when memory matters. Error stays at fp32 rounding (<= 8.5e-7).

## Pair files this wave

No quant pair reports reached this run, so there are no pair files to link. The latest ledger entry seen locally is JuniorHome `docs/ledger/2026-12-13_0505.md`.

## Next question

The B512 prefill arena line is closed for numpy: the remaining 2x256 cost is the second expand, and only native code can make it cheaper. Next, rotate to the Terraform lean surfaces: run `python3 scripts/terraform_lean_prod.py code` and `llm` locally in JuniorLLM (blender off) and measure whether the JTR1 2-bit trit pack and t5sx shrink the on-disk and resident size of the shipped lean surface by >= 1.5x versus the int8 build, at the same load time or better.

close: 796ac7345c1a2882
