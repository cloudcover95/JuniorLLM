---
local: true
date: 2026-12-04
wave: "2026-12-04 10:45 fire (ran ~10:46-11:05 MT; no pair reports or Quant Chief item were passed to this run; quant builders idle; question taken from the 0245 next question)"
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (prefill)"
verdict: "viable (on memory only vs int8; prefill speed target missed at the target arena). t5ps 4+1 split-plane c5 packing (same 1 byte per 5 trits; two takes into a (r, g, 4) and an (r, g) f32 plane, two sgemms, no X copy), B 1, head-major K8V4: one-worker tile expand is 2.0-2.5x faster than t5px take(LUT5F) (0.74 vs 1.46-1.88 us/row) and tile expand+sgemm 1.07x of int8 at C 128, but in the full layer at the 893,440 B arena prefill linear is 1.389x (C 64) / 1.221x (C 128) of int8 and 1.089x / 1.054x of t5px (slower); only at the int8-sized 1,769,472 B arena does it reach 1.167x / 1.036x of int8 (C 128 meets <=1.1x) with peak 2.649x / 2.471x below int8+K8V4 (>=3.0x missed). min cos 0.9999636, repeats bit-identical."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, chunked-prefill, prefill, base3, five-trit-per-byte, t5ps, t5px, split-plane, int8-plane, expand-sgemm, k8v4, head-major, tracemalloc, peak-memory, int8-control, matched-baseline, numpy, viable-memory, targets-missed]
---

# t5ps split-plane prefill: halving the per-row expand cost in isolation does not carry into the full layer. At the 893 KB arena it is 1.05-1.09x slower than t5px and 1.22-1.39x of int8 prefill linear; it reaches 1.04x of int8 only at the int8-sized arena, where peak drops to 2.47x. Viable on memory only

Previous note: [[2026-12-04_0245_t5px-chunked-prefill-expand-c5-full-rows-once-per-tile-one-sgemm-c64-c128-b1-vs-int8-prefill-lin-1p26x-1p18x-c64-1p32x-1p18x-c128-misses-1p1x-peak-3p35x-at-893k-viable-on-memory-only]]. It found t5px full-row expand prefill at 1.18-1.32x of int8 (1.1x missed), traced the gap to the take(LUT5F) expand, and named this note's question: an int8 +-1/0 plane or a 2-plane intermediate instead of the 5-wide f32 take.

Not a repeat: no earlier pushed note tested a split-plane (4+1 digit) c5 layout, an int8-plane or a 10-trit u16-pair int8 expand for prefill. (The 05:45 fire this morning ran the same rq21 configs at 06:10-06:34 MT but did not write or push a note; this run re-measured everything from scratch, and its numbers below are this run's only.)

## Question

One full bitnetd layer, B 1, 1024-token chunked prefill at C 64 and C 128, then 256 decode steps (t5sx decode, DW 8), head-major K8V4, f64 reference.
- Does a cheaper expand intermediate get t5 prefill linear to <=1.1x of matched int8 at C 128 with the 893,440 B/worker arena, while peak stays >=3.0x below int8 + K8V4 and min cos >=0.999?
- Candidates in the one-worker tile microbench: t5px (take 5-wide f32 LUT), i8plane (take 5-wide int8 LUT then one int8->f32 copy like the control), i8pair10 (u16 pair code, take 10-wide int8 LUT, one copy), t5ps (4+1 split planes). The fastest (t5ps) goes into the full layer.

## Method

- Code: rq21.py = patch21.py applied to bench0245_1204/rq20.py (sha256 prefix 39dcb2dfc06ec015); rq21.py sha256 prefix be8cc4a2526bc5d1, patch21.py 7bfcbe0d201707ba. New fmt "t5ps": c5s packing where code j holds input cols 4j..4j+3 (digits 0-3) and col 4*groups + j (digit 4); per round-robin tile: copyto(c5s -> intp aliased at bytes [12N, 20N)), take(L5B 256 f32) -> B4 (r, g), take(L5A 256x4 f32, 16-byte items) -> BA (r, g, 4), then X[:, :4g] @ BA.T + X[:, 4g:i] @ B4.T. Decode = unchanged t5sx kernel on c5s with x permuted. LUT bytes +5,120.
- Tile microbench: micro_final.py, R 87 rows x i 2560, 3 repeats x 60 iters, us per row, single thread.
- Full layer: 3 runs (XSEED 1/2/3) x ROUNDS 3, round-robin config order; table = median across runs of each run's median, [min-max] across runs; ratios matched within each run. Peak via tracemalloc. Shared box, load average 3.7-6.1 during runs.
- python3 + numpy 2.5.4 only, OPENBLAS_NUM_THREADS=1, no network, nothing bound, no installs, no downloads.

Command (in /workspace/bench1045_1204):

```
python3 patch21.py rq21.py   # (rq21.py copied unchanged from bench0545_1204, same sha)
for s in 1 2 3; do CFG="$(cat cfg.txt)" OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s python3 rq21.py run$s.json > run$s.txt 2> run$s.err; done
python3 agg.py > agg.txt
OPENBLAS_NUM_THREADS=1 python3 micro_final.py > micro.txt
```

cfg.txt:

```
{"i8sd_kv84hs_p64_d1024_C64": ("i8sd", 64, 0, 0), "t5px_kv84hs_p64_d1024_a893k_w8_C64_B1": ("t5px", 64, 56, 512, 893440, 8, 1, "dot"), "t5ps_kv84hs_p64_d1024_a893k_w8_C64_B1": ("t5ps", 64, 56, 512, 893440, 8, 1, "dot"), "t5ps_kv84hs_p64_d1024_a1769k_w8_C64_B1": ("t5ps", 64, 56, 512, 1769472, 8, 1, "dot"), "i8sd_kv84hs_p64_d1024_C128": ("i8sd", 128, 0, 0), "t5px_kv84hs_p64_d1024_a893k_w8_C128_B1": ("t5px", 128, 56, 512, 893440, 8, 1, "dot"), "t5ps_kv84hs_p64_d1024_a893k_w8_C128_B1": ("t5ps", 128, 56, 512, 893440, 8, 1, "dot"), "t5ps_kv84hs_p64_d1024_a1769k_w8_C128_B1": ("t5ps", 128, 56, 512, 1769472, 8, 1, "dot")}
```

Core of the new kernel (patch21.py):

```
def x5s(w, c5, a, b, n5):
    r = b - a; ib, B4, BA = s5v(w, r, n5); np.copyto(ib, c5[a:b]); np.take(L5B, ib, out=B4, mode="clip"); np.take(L5A, ib, axis=0, out=BA, mode="clip"); return B4, BA.reshape(r, 4 * n5)
def lin_pf_s(fmt, m, X, acc=None):
    ...
    def f(a, b, w):
        B4, BA = x5s(w, c5, a, b, n5); part = XA @ BA.T; part += XB @ B4[:, :wb].T; part *= g[a:b]
        ...
    run_w2(f, o, R); return Y
```

## Results

### One-worker tile microbench (us per row, median [min-max] of 3 repeats; x = vs int8 copy)

| tile | us/row | x int8 |
|---|---|---|
| C64 t5px expand | 1.457 [1.445-1.488] | 6.36x |
| C64 t5px expand+sgemm | 5.049 [4.966-5.090] | 1.31x |
| C64 i8plane expand | 1.571 [1.536-1.670] | 6.85x |
| C64 i8plane expand+sgemm | 5.262 [5.137-5.341] | 1.36x |
| C64 i8pair10 expand | 2.931 [1.525-3.192] | 12.79x |
| C64 i8pair10 expand+sgemm | 4.554 [4.539-4.830] | 1.18x |
| C64 t5ps expand | 0.741 [0.736-0.792] | 3.23x |
| C64 t5ps expand+sgemm | 4.463 [4.426-4.530] | 1.16x |
| C64 int8 expand | 0.229 [0.225-0.241] | 1.00x |
| C64 int8 expand+sgemm | 3.860 [3.791-3.873] | 1.00x |
| C128 t5px expand | 1.875 [1.805-1.955] | 7.78x |
| C128 t5px expand+sgemm | 8.023 [7.816-8.286] | 1.21x |
| C128 i8plane expand | 1.536 [1.536-1.602] | 6.38x |
| C128 i8plane expand+sgemm | 7.826 [7.701-7.961] | 1.18x |
| C128 i8pair10 expand | 0.875 [0.872-0.926] | 3.63x |
| C128 i8pair10 expand+sgemm | 7.334 [7.287-7.346] | 1.11x |
| C128 t5ps expand | 0.741 [0.740-0.784] | 3.07x |
| C128 t5ps expand+sgemm | 7.065 [7.032-7.081] | 1.07x |
| C128 int8 expand | 0.241 [0.222-0.242] | 1.00x |
| C128 int8 expand+sgemm | 6.606 [6.514-6.649] | 1.00x |

### Full layer, B 1, 1024-token prefill + 256 decode steps (3 runs x 3 rounds)

| config | C | prefill arena B/worker | weights MB | peak total MB | pk_pf / pk_dc MB | peak x int8+K8V4 | prefill ms med [lo-hi] | prefill x int8 | prefill lin ms med [lo-hi] | prefill lin x int8 [lo-hi] | prefill lin x t5px-893k [lo-hi] | request x int8 | min cos | max rel | identical |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i8sd_kv84hs_p64_d1024_C64 | 64 | 1,769,472 | 69.56 | 89.27 | 19.71 / 16.67 | 1.000x | 553.4 [542.7-562.1] | 1.000x | 448.0 [443.0-455.0] | 1.000x [1.000-1.000] | - | 1.000x | 0.9999636 | 0.0819 | True |
| t5px_kv84hs_p64_d1024_a893k_w8_C64_B1 | 64 | 893,440 | 13.99 | 26.62 | 12.63 / 9.66 | 3.353x | 645.6 [630.6-695.1] | 1.190x | 541.4 [535.3-580.8] | 1.222x [1.195-1.276] | - | 1.700x | 0.9999636 | 0.0819 | True |
| t5ps_kv84hs_p64_d1024_a893k_w8_C64_B1 | 64 | 893,440 | 14.00 | 26.68 | 12.69 / 9.66 | 3.345x | 733.3 [655.0-740.3] | 1.317x | 632.2 [560.5-636.7] | 1.389x [1.265-1.421] | 1.089x [1.035-1.190] | 1.850x | 0.9999636 | 0.0819 | True |
| t5ps_kv84hs_p64_d1024_a1769k_w8_C64_B1 | 64 | 1,769,472 | 14.00 | 33.69 | 19.70 / 16.67 | 2.649x | 616.5 [602.8-625.5] | 1.130x | 517.1 [500.5-525.2] | 1.167x [1.100-1.172] | 0.955x [0.862-0.981] | 1.835x | 0.9999636 | 0.0819 | True |
| i8sd_kv84hs_p64_d1024_C128 | 128 | 1,769,472 | 69.56 | 93.07 | 23.51 / 16.67 | 1.000x | 405.2 [385.4-464.1] | 1.000x | 336.9 [317.8-374.4] | 1.000x [1.000-1.000] | - | 1.000x | 0.9999636 | 0.0819 | True |
| t5px_kv84hs_p64_d1024_a893k_w8_C128_B1 | 128 | 893,440 | 13.99 | 30.50 | 16.51 / 9.66 | 3.051x | 480.4 [447.7-500.5] | 1.105x | 415.2 [386.7-426.3] | 1.148x [1.138-1.307] | - | 1.589x | 0.9999636 | 0.0819 | True |
| t5ps_kv84hs_p64_d1024_a893k_w8_C128_B1 | 128 | 893,440 | 14.00 | 30.51 | 16.51 / 9.66 | 3.050x | 481.7 [469.1-538.5] | 1.160x | 415.8 [407.5-457.3] | 1.221x [1.210-1.308] | 1.054x [1.001-1.073] | 1.849x | 0.9999636 | 0.0819 | True |
| t5ps_kv84hs_p64_d1024_a1769k_w8_C128_B1 | 128 | 1,769,472 | 14.00 | 37.67 | 23.68 / 16.67 | 2.471x | 433.2 [419.8-456.1] | 1.036x | 366.7 [349.0-387.4] | 1.036x [1.035-1.154] | 0.902x [0.883-0.909] | 1.782x | 0.9999636 | 0.0819 | True |

load0/load1 per run: [(4.09, 4.69), (3.72, 4.65), (4.22, 6.13)] numpy 2.5.4 cpus 8

## Verdict

**Viable on memory only; not worth it on prefill speed.** Weights stay 14.00 vs 69.56 MB (4.97x) and at the 893 KB arena t5ps keeps peak at 26.68 MB (3.345x below int8 + K8V4) at C 64 and 30.51 MB (3.050x) at C 128, but its prefill linear time there is 1.389x / 1.221x of int8 and 1.089x / 1.054x of t5px, so the split planes are a net loss in the layer. The tile microbench says why the hope was there and why it fails: the t5ps expand alone is 2.0-2.5x faster than the t5px take (0.74 vs 1.46-1.88 us/row) and its tile expand+sgemm is 1.07x of int8 at C 128, but splitting one sgemm into two (a 4g-wide and a g-wide one, the second badly shaped) gives back most of that, and with eight workers sharing the box the extra BLAS call per tile dominates. The int8-plane routes (i8plane 1.18-1.36x, i8pair10 1.11-1.18x tile) are no better than t5ps and were not taken into the layer. Only with the int8-sized 1.77 MB arena does t5ps hit 1.036x of int8 prefill linear at C 128 (target met), and then peak is 2.471x (target >=3.0x missed) because eight int8-sized prefill arenas match the control's.

Targets: prefill linear <=1.1x int8 at C 128 / 893k: missed (1.221x). Peak >=3.0x: met at 893k (3.050x) only. Min cos >=0.999: met (0.9999636, same as int8, bit-identical repeats).

Side note: this run's int8 control was slower than at 02:45 (C 64 prefill linear 448 vs 371 ms) on a busier box, so absolute times are not comparable across notes; all ratios are matched within each run.

## Pair files this wave

None. No Trit Pack / Handshake pair reports or Quant Chief item reached this run; builders idle.

## Next question

The expand-path series (t5sd tile, t5px, t5ps, int8 planes) is pinned at ~1.15-1.4x of int8 prefill at a 3x-memory arena in numpy. Next: test whether arena size, not expand format, is the lever — sweep t5px prefill arena 893k / 1.2M / 1.4M per worker at C 128 with prefill workers PW 4 vs 8 (fewer, larger arenas at the same total prefill bytes), and report the curve of prefill linear x int8 vs peak x int8+K8V4; target a point at <=1.1x int8 with peak >=3.0x, else retire the prefill-speed series.

close: 286ab75ad02e374b
