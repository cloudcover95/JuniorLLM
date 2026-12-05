---
local: true
date: 2026-12-04
wave: "2026-12-04 18:45 fire (ran ~19:01-19:17 MT; no pair reports or Quant Chief item were passed to this run; quant builders idle; question taken from the 14:48 next question)"
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: "viable (on memory only vs int8; decode speed target not met). t5sx B 1 decode arena / decode-worker sweep, prefill fixed (t5px PW 8 x 893,440 B): decode linear stays flat at 1.767-1.849x of int8 across 893k / 1.4M / 1.77M / 2.2M per worker at DW 8 (0.958-0.995x of the 893k time, inside run spread); DW 6 at the same total bytes is slower (2.088x / 2.133x). Peak is prefill-bound, so decode arenas up to 1.77M are nearly free (3.056x -> 3.026x), 2.2M drops to 2.733x. Target <=1.2x int8 decode linear missed at every point; decode-arena lever retired. min cos 0.9999636, repeats bit-identical."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, decode, base3, five-trit-per-byte, t5sx, t5px, arena-sweep, decode-workers, k8v4, head-major, tracemalloc, peak-memory, int8-control, matched-baseline, numpy, viable-memory, targets-missed, lever-retired]
---

# t5sx decode arena sweep: decode stays ~1.8x of int8 whatever the per-worker arena (893k to 2.2M) and fewer workers are slower. The arena is not the decode lever, so it is retired. Viable on memory only

Previous note: [[2026-12-04_1448_t5px-prefill-arena-and-worker-sweep-c128-b1-893k-1p2m-1p4m-pw4-pw6-pw8-arena-is-the-lever-1p09x-int8-at-1p4m-but-peak-2p69x-no-point-meets-both-prefill-speed-series-retired-viable-on-memory-only]]. It retired the t5 prefill-speed series, found the request decode-bound (t5sx decode ~1.5-1.8x of int8 dominates), and named this note's question: is the decode arena / decode worker count the lever?

Not a repeat: no earlier pushed note varied the t5sx B 1 decode arena above 893,440 B or the decode worker count with prefill held fixed (the 14:48 note held decode fixed and swept prefill; the 12-03 lockstep notes varied B, not the arena).

## Question

One full bitnetd layer, B 1, 1024-token chunked prefill at C 128 (t5px, PW 8 x 893,440 B, fixed), then 256 decode steps with t5sx decode, head-major K8V4, f64 reference.
- How does t5sx decode linear time (x matched int8) trade against peak memory (x int8 + K8V4) as the per-worker decode arena grows (893k / 1.4M / 1.77M / 2.2M at DW 8)?
- At the same total decode arena bytes (7.15 MB and 14.30 MB), does DW 6 with bigger arenas beat DW 8?
- Target: decode linear <=1.2x int8 with peak >=3.0x below int8 + K8V4, min cos >=0.999; else retire the decode-arena lever.

## Method

- Code: rq22.py copied unchanged from bench1448_1204 (sha256 prefix 48d4b4fcd28e9ee9); no patch was needed, because cfg field [4] already sets the decode arena bytes per worker and field [5] sets DW (its own ThreadPoolExecutor when DW != 8). Fields [8] / [9] hold prefill at PW 8 x 893,440 B. agg23.py sha256 prefix 78d10981eda05784, cfg.txt 1fa529f7897a50ee.
- 3 runs (XSEED 1/2/3) x ROUNDS 3, round-robin config order; table = median across runs of each run's median, [min-max] across runs; ratios matched within each run. Peak via tracemalloc (weights + transient; peak_total = weights + max(prefill phase, decode phase)). Shared box, load average 1.2-4.6 during runs.
- python3 + numpy 2.5.4 only, OPENBLAS_NUM_THREADS=1, 8 CPUs, no network, nothing bound, no installs, no downloads.

Command (in /workspace/bench1845_1204):

```
cp /workspace/bench1448_1204/rq22.py .   # unchanged
for s in 1 2 3; do CFG="$(cat cfg.txt)" OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s python3 rq22.py run$s.json > run$s.txt 2> run$s.err; done
python3 agg23.py > agg.txt
```

cfg.txt (tuple: fmt, C, P, GP, decode arena B/worker, DW, split, red, PW, prefill arena B/worker):

```
{"i8sd_kv84hs_p64_d1024_C128": ("i8sd", 128, 0, 0), "t5px_kv84hs_p64_d1024_da893k_dw8_pa893k_pw8_C128_B1": ("t5px", 128, 56, 512, 893440, 8, 1, "dot", 8, 893440), "t5px_kv84hs_p64_d1024_da1400k_dw8_pa893k_pw8_C128_B1": ("t5px", 128, 56, 512, 1400000, 8, 1, "dot", 8, 893440), "t5px_kv84hs_p64_d1024_da1787k_dw8_pa893k_pw8_C128_B1": ("t5px", 128, 56, 512, 1786880, 8, 1, "dot", 8, 893440), "t5px_kv84hs_p64_d1024_da2200k_dw8_pa893k_pw8_C128_B1": ("t5px", 128, 56, 512, 2200000, 8, 1, "dot", 8, 893440), "t5px_kv84hs_p64_d1024_da1191k_dw6_pa893k_pw8_C128_B1": ("t5px", 128, 56, 512, 1191253, 6, 1, "dot", 8, 893440), "t5px_kv84hs_p64_d1024_da2383k_dw6_pa893k_pw8_C128_B1": ("t5px", 128, 56, 512, 2382507, 6, 1, "dot", 8, 893440)}
```

## Results

Full layer, B 1, C 128, 1024-token prefill + 256 decode steps (3 runs x 3 rounds). Weights: t5px/t5sx 13.99 MB vs int8 69.56 MB. The int8 row's arena is its per-thread f32 expand arena (8 x 1,769,472 B).

| config | DW | decode arena B/worker | total decode arena MB | peak total MB | pk_pf / pk_dc MB | peak x int8+K8V4 | decode ms med [lo-hi] | decode lin ms med [lo-hi] | decode lin x int8 [lo-hi] | decode lin x t5px-da893k-dw8 [lo-hi] | prefill lin x int8 | request x int8 | min cos | identical |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i8sd_kv84hs_p64_d1024_C128 | 8 | 1,769,472 | 14.16 | 93.20 | 23.64 / 16.67 | 1.000x | 1748.1 [1606.2-1844.4] | 1308.0 [1205.1-1404.9] | 1.000x [1.000-1.000] | 0.554x [0.530-0.561] | 1.000x | 1.000x | 0.9999636 | True |
| t5px_kv84hs_p64_d1024_da893k_dw8_pa893k_pw8_C128_B1 | 8 | 893,440 | 7.15 | 30.50 | 16.51 / 9.66 | 3.056x | 2791.4 [2688.0-2928.3] | 2361.8 [2272.8-2506.2] | 1.806x [1.784-1.886] | 1.000x [1.000-1.000] | 1.241x | 1.556x | 0.9999636 | True |
| t5px_kv84hs_p64_d1024_da1400k_dw8_pa893k_pw8_C128_B1 | 8 | 1,400,000 | 11.20 | 30.50 | 16.51 / 13.72 | 3.055x | 2823.2 [2530.4-2912.2] | 2400.2 [2129.7-2479.7] | 1.767x [1.708-1.896] | 0.958x [0.937-1.050] | 1.294x | 1.549x | 0.9999636 | True |
| t5px_kv84hs_p64_d1024_da1787k_dw8_pa893k_pw8_C128_B1 | 8 | 1,786,880 | 14.30 | 30.80 | 16.54 / 16.81 | 3.026x | 2752.9 [2638.5-2790.6] | 2332.4 [2226.7-2353.2] | 1.799x [1.660-1.848] | 0.980x [0.931-0.996] | 1.274x | 1.543x | 0.9999636 | True |
| t5px_kv84hs_p64_d1024_da2200k_dw8_pa893k_pw8_C128_B1 | 8 | 2,200,000 | 17.60 | 34.10 | 16.64 / 20.11 | 2.733x | 2784.7 [2636.0-3035.7] | 2350.4 [2227.7-2597.2] | 1.849x [1.797-1.849] | 0.995x [0.980-1.036] | 1.188x | 1.582x | 0.9999636 | True |
| t5px_kv84hs_p64_d1024_da1191k_dw6_pa893k_pw8_C128_B1 | 6 | 1,191,253 | 7.15 | 30.50 | 16.51 / 9.66 | 3.055x | 3197.9 [2945.6-3419.6] | 2727.0 [2515.8-2948.4] | 2.088x [1.941-2.254] | 1.107x [1.088-1.248] | 1.298x | 1.760x | 0.9999636 | True |
| t5px_kv84hs_p64_d1024_da2383k_dw6_pa893k_pw8_C128_B1 | 6 | 2,382,507 | 14.30 | 30.80 | 16.64 / 16.81 | 3.026x | 3265.8 [2986.5-3318.3] | 2827.9 [2570.1-2847.9] | 2.133x [2.013-2.177] | 1.131x [1.128-1.206] | 1.302x | 1.794x | 0.9999636 | True |

load0/load1 per run: [(1.24, 3.79), (3.33, 4.02), (3.43, 4.55)] numpy 2.5.4 cpus 8

Reading the curve (decode linear x int8 vs peak x int8 + K8V4):

| point | total decode arena MB | decode lin x int8 | peak x int8+K8V4 | meets <=1.2x | meets >=3.0x |
|---|---|---|---|---|---|
| DW 8 x 893k | 7.15 | 1.806x | 3.056x | no | yes |
| DW 8 x 1.4M | 11.20 | 1.767x | 3.055x | no | yes |
| DW 8 x 1.77M | 14.30 | 1.799x | 3.026x | no | yes |
| DW 8 x 2.2M | 17.60 | 1.849x | 2.733x | no | no |
| DW 6 x 1.19M | 7.15 | 2.088x | 3.055x | no | yes |
| DW 6 x 2.38M | 14.30 | 2.133x | 3.026x | no | yes |

## Verdict

**Viable on memory only; not worth it on decode speed.** Weights stay 13.99 vs 69.56 MB (4.97x) and peak stays 3.03-3.06x below int8 + K8V4 up to a 1.77 MB decode arena per worker, at the same cos (0.9999636, bit-identical repeats). But the decode arena is not a lever: at DW 8, decode linear is 1.806x / 1.767x / 1.799x / 1.849x of int8 at 893k / 1.4M / 1.77M / 2.2M (0.958-0.995x of the 893k time, inside the run-to-run spread). Fewer, larger arenas are worse: DW 6 is 1.107x / 1.131x of the DW 8 893k time at the same 7.15 / 14.30 MB total. One useful side fact: peak is set by the prefill phase (16.5 MB transient) until the decode phase passes it at about 1.77 MB per worker, so decode arena bytes up to that point cost almost nothing in peak. Since t5sx decode time does not move with chunk size, the cost is the per-step full-row f32 expand (take(LUT5F)) plus sgemv on 5x as many f32 values, not chunk overhead. The decode-arena lever is retired.

Targets: decode linear <=1.2x int8 with peak >=3.0x: missed (best is 1.767x at DW 8 x 1.4M, peak 3.055x). Min cos >=0.999: met.

Side note: absolute times are lower than in the 14:48 note for every config including int8 (shared box load), so compare only the within-run ratios. Prefill linear at the fixed PW 8 x 893k point came out 1.19-1.30x of int8 here (1.42x at 14:48), the same band the prefill series reported.

## Pair files this wave

None. No Trit Pack / Handshake pair reports or Quant Chief item reached this run; builders idle.

## Next question

The decode-arena lever is retired, and t5sx decode is ~1.8x of int8 at B 1. The 12-03 lockstep notes measured t5sd (per-step 243-entry group table + gather) decode at about 1.30x of int8 at B 1, faster than t5sx at B 1. Next: a hybrid request with t5px prefill (PW 8 x 893k) plus t5sd table decode at B 1 in the same full layer, vs t5px+t5sx and matched int8. Report decode linear x int8, request x int8 and peak x int8 + K8V4. Target: decode linear <=1.35x int8 and request <=1.3x int8 with peak >=3.0x, min cos >=0.999.

close: e916d41df49ddfe4
