---
local: true
date: 2026-12-13
wave: "2026-12-13 05:49 fire (bench 05:53-06:02 MT, 5 seeds x 2 fresh-process reps per kernel per layout, 12 timed steps after 2 warm-ups, kernel order alternated per seed, seed start gated to 1-min load < 2.0; observed load 1.48-4.43, busy box). No quant pair reports reached this run. Question = the 02:44 note's next question."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (prefill)"
verdict: viable
verdict_detail: "Narrow, on memory only. Target was a whole-process peak >= 1.5x below i8sd at a step <= 1.1x, max rel err <= 1e-6, at B 512. With one X arena and one Y arena shared by all six sites (expand once per tile, 512 tokens per dot), t5f peaks at 100.44 MB vs 154.03 MB for i8sd in the same layout (1.53x lower) at 0.959x its step (seeds 0.898-1.087), err 6.9e-7. If the B x D residual stream (5.24 MB) is counted, the edge is 1.51x. Against the 02:44 per-site-buffer i8sd it is 1.98x lower at 1.016x. Splitting into 4x128 sub-chunks (sub4) gives 2.20x lower but 1.157x step; expand-once-dot-4 (e1d4) adds no memory over shared and no speed."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, prefill, t5sx, int8, i8sd, activations, arena, numpy, viable]
---

# Streamed prefill activations, one bitnetd layer, B 512: a shared X/Y arena puts t5f at 1.53x lower process peak than i8sd at 0.96x its step. Viable on memory, narrowly

Previous note: [[2026-12-13_0244_prefill-chunk-sweep-b128-256-512-t5f-vs-i8sd-persy-1p17x-1p14x-1p08x-at-3p03x-2p93x-2p95x-lower-linear-peak-near-miss-not-viable]]. It found t5f at B 512 runs at 1.08x i8sd with about 2.95x lower weights plus scratch. But the per-site B x D activations (87 MB) cut the whole-process edge to 1.47x, just under the 1.5x bar. It asked whether streaming activations through one arena gets the process peak past 1.5x at a step of at most 1.1x.

Not a repeat: the 02:44 note held separate X/Y buffers for every site. The 12-06/12-07 prefill notes tuned weight arenas and tiles, not the activation buffers.

## Question

One bitnetd decoder layer (D 2560, F 6912; q, k, v, o, gate+up, down), 8 python workers, persistent tiles (persy), BLAS pinned to 1 thread per call, B 512 prompt tokens. Can t5f reach a whole-process peak at least 1.5x below i8sd at a step of at most 1.1x, max rel err <= 1e-6, if the activations stream through one arena instead of per-site buffers? Four layouts, each run by both kernels:

- `full`: per-site X (cols x 512) and Y (out x 512), the 02:44 layout.
- `shared`: one X arena and one Y arena, sized to the largest site and reused by all six sites. Each tile is expanded once and multiplied by all 512 tokens.
- `e1d4`: shared arenas split into 4 column blocks of 128. Expand once per tile, then 4 dots of (r, c) @ (c, 128).
- `sub4`: 4 sub-chunks of 128 tokens through one 128-token X/Y arena. Each sub-chunk runs every site, so each tile is expanded 4 times.

## Method

- Codes: the local code set at `/workspace/bench1043_1211/codes` (symlinked, the same weights as the 12-12 and 02:44 notes). numpy only, no downloads, nothing bound, no network.
- Kernels are unchanged from rq48: `i8` = int8 rows -> f32 tile copyto -> np.dot (900k arena). `t5f` = uint8 codes -> intp copy -> take of the 256x5 f32 LUT -> f32 tile -> np.dot (820k arena).
- Inputs: one stand-in tensor per input width (512 x 2560 and 512 x 6912 f32, 19.40 MB, the same for both kernels). Each site copies its input, transposed, into its X arena on every step. That copy is in the timed step for every layout.
- Process peak = VmHWM minus VmRSS right after the inputs are built. It counts the activation arenas, weights and scratch. act = arena bytes after they are touched. linear = VmHWM minus VmRSS after the arenas.
- Step ratios are medians of per-seed ratios (each the median of 2 processes), with the range in brackets. "vs i8 same" pairs each kernel with i8 in the same layout. "vs i8 full" pairs it with the 02:44 per-site i8 layout. Seeds 12130550-12130554.
- Error = max abs error over the whole 512 x out matrix, divided by max |ref|, against a float64 int8 reference on gate+up, down and q. The output is assembled from sub-chunks where there are any.

Command, from `/workspace/bench0549_1213`:

```
./run.sh   # for seed 1..5, for VAR in full shared e1d4 sub4, alternating kernel order: 2x python3 rq49.py KERN VAR 1213054{9+s}
```

The layout change in rq49.py:

```python
XA = np.full((G, max_cols, SG), 0.0, np.float32)   # one X arena for all sites (G=4, SG=128 for e1d4; G=1 otherwise; SG=128 for sub4)
YA = np.full((G, max_out, SG), 0.0, np.float32)    # one Y arena for all sites
for j in range(g): X3[j, :i] = XIN[i][t0 + j*sg : t0 + (j+1)*sg].T      # stream this site's input in
... expand tile once (copyto / take LUT5F) ...
for j in range(g): np.dot(s[:r], X3[j], out=Y3[j, a:b])                # 1 dot (shared) or 4 dots (e1d4)
```

## Results

| kernel | layout | weights MB | act MB | linear peak MB | process peak MB | step median ms (min-max) | step vs i8 same (paired) | step vs i8 full (paired) | max rel err | load |
|---|---|---|---|---|---|---|---|---|---|---|
| i8 (i8sd persy) | full | 69.47 | 87.03 | 111.56 | 198.59 | 139.9 (110.6-183.2) | 1.000 (1.000-1.000) | 1.000 (1.000-1.000) | 5.4e-7 | 1.48-3.21 |
| t5f (t5sx) | full | 13.90 | 87.04 | 57.97 | 145.01 | 144.8 (119.4-207.8) | 1.071 (0.897-1.128) | 1.071 (0.897-1.128) | 6.9e-7 | 1.48-2.39 |
| i8 (i8sd persy) | shared | 69.47 | 42.47 | 111.56 | 154.03 | 138.2 (104.9-276.2) | 1.000 (1.000-1.000) | 1.042 (0.756-1.189) | 5.4e-7 | 1.63-3.20 |
| t5f (t5sx) | shared | 13.90 | 42.47 | 57.97 | 100.44 | 136.8 (108.9-178.0) | 0.959 (0.898-1.087) | 1.016 (0.822-1.116) | 6.9e-7 | 1.61-3.60 |
| i8 (i8sd persy) | e1d4 | 69.47 | 42.47 | 108.64 | 151.11 | 150.6 (117.0-208.1) | 1.000 (1.000-1.000) | 1.074 (0.940-1.177) | 5.4e-7 | 1.67-4.12 |
| t5f (t5sx) | e1d4 | 13.90 | 42.47 | 55.18 | 97.65 | 145.9 (118.2-198.2) | 1.009 (0.930-1.112) | 1.151 (0.874-1.309) | 6.9e-7 | 1.77-3.69 |
| i8 (i8sd persy) | sub4 | 69.47 | 10.62 | 87.41 | 98.03 | 161.6 (119.9-234.9) | 1.000 (1.000-1.000) | 1.197 (0.960-1.384) | 5.4e-7 | 2.36-3.91 |
| t5f (t5sx) | sub4 | 13.90 | 10.62 | 33.96 | 44.58 | 181.4 (143.0-219.2) | 1.157 (0.907-1.166) | 1.313 (1.120-1.507) | 6.9e-7 | 2.60-4.43 |

| layout | process peak i8 / t5f | with 5.24 MB residual | t5f step vs i8 same | meets >= 1.5x and <= 1.1x? |
|---|---|---|---|---|
| full | 1.37x | 1.357x | 1.071x | no (memory) |
| shared | 1.53x | 1.507x | 0.959x | **yes** |
| e1d4 | 1.55x | 1.520x | 1.009x | yes on paper, but no gain over shared (step 1.151x vs i8 full) |
| sub4 | 2.20x | 2.073x | 1.157x | no (step) |

## Verdict

**Viable on memory, narrowly.** The shared layout meets the target: t5f has a 1.53x lower process peak than i8sd in the same layout (100.4 vs 154.0 MB) at 0.96x its step, with error 6.9e-7. With the B x D residual stream counted it is 1.51x, just over the bar.
- Sharing one X/Y arena across sites halves the activations (87.0 -> 42.5 MB) for both kernels and costs no step time (i8 shared 1.04x of i8 full, within noise). This is the change that matters; it helps i8sd as much as t5sx.
- e1d4 (expand once, dot 4 times on 128 columns) needs the full 512-token Y, so it saves no memory over shared, and the smaller dots are a little slower. Drop it.
- sub4 cuts activations to 10.6 MB and gives the biggest edge (2.20x, 44.6 vs 98.0 MB), but re-expanding each tile 4 times puts t5f at 1.16x i8sd sub4 and 1.31x i8 full. That is the B 128 cost again (02:44 note: 1.17x).
- Caveats: the box was busy (load up to 4.4, worst in the sub4 runs), so the step ranges are wide (t5f shared 0.90-1.09x paired). The memory numbers are VmHWM and do not depend on load. The 1.5x edge depends on the arena sizes chosen here; a bigger t5f arena or a longer prompt chunk would narrow it.
- What this means for i2sd prefill: use one shared activation arena per layer for both kernels. With that layout, t5sx weights make a 1.5x smaller prefill process than int8 at the same speed. Below B 512 per pass, the re-expand cost brings back the speed gap.

## Pair files this wave

No quant pair reports reached this run, so there are no pair files to link. The latest ledger entry seen locally is JuniorHome `docs/ledger/2026-12-13_0205.md`.

## Next question

Find the middle point between shared (1.53x, 0.96x) and sub4 (2.20x, 1.16x): 2 sub-chunks of 256 through one shared arena (activations about 21 MB, each tile expanded twice), and 3 of about 171. Target: process peak >= 1.8x below i8sd in the same layout at a step <= 1.1x i8sd shared, err <= 1e-6, run on a quieter box (load < 2).

close: f44a2db4259ebf5a
