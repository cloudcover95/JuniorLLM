---
local: true
date: 2026-12-04
wave: "2026-12-04 14:48 fire (ran ~14:49-15:01 MT; no pair reports or Quant Chief item were passed to this run; quant builders idle; question taken from the 10:45 next question)"
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (prefill)"
verdict: "viable (on memory only vs int8; prefill speed and peak targets not met together). t5px C 128 B 1 prefill arena / prefill-worker sweep, decode fixed (t5sx DW 8, 893,440 B): prefill arena size is the lever and fewer workers is not. PW 8: 893k 1.422x, 1.2M 1.210x, 1.4M 1.090x of int8 prefill linear (<=1.1x met at 1.4M) but peak falls 3.043x -> 2.828x -> 2.687x below int8+K8V4 (>=3.0x missed). Same 7.15 MB total prefill bytes with fewer, larger arenas: PW 6 1.309x, PW 4 1.806x (worse). No point meets <=1.1x and >=3.0x; prefill-speed series retired. min cos 0.9999636, repeats bit-identical."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, chunked-prefill, prefill, base3, five-trit-per-byte, t5px, arena-sweep, prefill-workers, k8v4, head-major, tracemalloc, peak-memory, int8-control, matched-baseline, numpy, viable-memory, targets-missed, series-retired]
---

# t5px prefill arena sweep: a bigger per-worker arena closes prefill to 1.09x of int8 at 1.4 MB, but peak drops to 2.69x; fewer, larger arenas at the same total bytes are slower. No point hits both targets, so the prefill-speed series is retired. Viable on memory only

Previous note: [[2026-12-04_1045_t5ps-4plus1-split-plane-c5-prefill-two-takes-two-sgemms-c64-c128-b1-vs-int8-and-t5px-tile-expand-2x-faster-but-in-layer-lin-1p05-1p09x-of-t5px-at-893k-1p04x-int8-only-at-1p77m-peak-2p47x-viable-on-memory-only]]. It found t5ps split planes no faster than t5px in the full layer, said the expand-format series was pinned at ~1.15-1.4x of int8 prefill at a 3x-memory arena, and named this note's question: is arena size (and worker count), not expand format, the lever?

Not a repeat: no earlier pushed note swept the t5px prefill arena above 893,440 B with the decode arena held fixed, or varied the prefill worker count (all earlier t5 prefill notes used PW 8 = W).

## Question

One full bitnetd layer, B 1, 1024-token chunked prefill at C 128, then 256 decode steps (t5sx decode, DW 8, decode arena fixed at 893,440 B/worker), head-major K8V4, f64 reference.
- How does t5px prefill linear time (x matched int8) trade against peak memory (x int8 + K8V4) as the per-worker prefill arena grows (893k / 1.2M / 1.4M at PW 8)?
- At the same 7.15 MB total prefill arena bytes, do fewer, larger arenas (PW 6 x 1.19 MB, PW 4 x 1.79 MB) beat PW 8 x 893k?
- Target: a point with prefill linear <=1.1x int8 and peak >=3.0x below int8 + K8V4, min cos >=0.999; else retire the prefill-speed series.

## Method

- Code: rq22.py = patch22.py applied to bench1045_1204/rq21.py (sha256 prefix be8cc4a2526bc5d1); rq22.py sha256 prefix 48d4b4fcd28e9ee9, patch22.py 9d56ec03be590434, agg22.py d643a545cf020778. Changes only: optional cfg fields [8] PW (prefill workers; own ThreadPoolExecutor when != 8, round-robin tiles over PW) and [9] prefill arena bytes per worker (rows per tile R = arena // (groups x 20)); field [4] stays the DW 8 decode arena. Everything else (t5px expand, one sgemm per tile, t5sx decode, int8 control) is byte-identical to rq21.
- 3 runs (XSEED 1/2/3) x ROUNDS 3, round-robin config order; table = median across runs of each run's median, [min-max] across runs; ratios matched within each run. Peak via tracemalloc (weights + transient). Shared box, load average 2.0-5.6 during runs.
- python3 + numpy 2.5.4 only, OPENBLAS_NUM_THREADS=1, 8 CPUs, no network, nothing bound, no installs, no downloads.

Command (in /workspace/bench1448_1204):

```
python3 patch22.py rq22.py   # rq21.py copied unchanged from bench1045_1204
for s in 1 2 3; do CFG="$(cat cfg.txt)" OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s python3 rq22.py run$s.json > run$s.txt 2> run$s.err; done
python3 agg22.py > agg.txt
```

cfg.txt:

```
{"i8sd_kv84hs_p64_d1024_C128": ("i8sd", 128, 0, 0), "t5px_kv84hs_p64_d1024_pa893k_pw8_C128_B1": ("t5px", 128, 56, 512, 893440, 8, 1, "dot", 8, 893440), "t5px_kv84hs_p64_d1024_pa1200k_pw8_C128_B1": ("t5px", 128, 56, 512, 893440, 8, 1, "dot", 8, 1200000), "t5px_kv84hs_p64_d1024_pa1400k_pw8_C128_B1": ("t5px", 128, 56, 512, 893440, 8, 1, "dot", 8, 1400000), "t5px_kv84hs_p64_d1024_pa1191k_pw6_C128_B1": ("t5px", 128, 56, 512, 893440, 8, 1, "dot", 6, 1191253), "t5px_kv84hs_p64_d1024_pa1787k_pw4_C128_B1": ("t5px", 128, 56, 512, 893440, 8, 1, "dot", 4, 1786880), "t5px_kv84hs_p64_d1024_pa2400k_pw4_C128_B1": ("t5px", 128, 56, 512, 893440, 8, 1, "dot", 4, 2400000)}
```

Core of the change (patch22.py):

```
def run_w2(fn, o, rt):   # RQ22: prefill worker count PW = LEAN["PW"] (default W); own pool when PW != W
    PW = LEAN.get("PW", W); pl = pool if PW == W else (pool6.get(("pf", PW)) or pool6.setdefault(("pf", PW), ThreadPoolExecutor(PW)))
    tl = [(r, min(r + rt, o)) for r in range(0, o, rt)]; parts = [tl[w::PW] for w in range(PW)]
    list(pl.map(lambda w: [fn(a, b, w) for a, b in parts[w]], range(PW)))
# request(): LEAN["PW"] = cfg[8]; LEAN["pbytes"] = cfg[9]; prefill arenas = PW x pbytes; lin_pf_x / linz_pf_x: R = LEAN["pbytes"] // (n5 * 20)
```

## Results

Full layer, B 1, C 128, 1024-token prefill + 256 decode steps (3 runs x 3 rounds). The int8 row's arena is its per-thread f32 expand arena (8 x 1,769,472 B).

| config | PW | prefill arena B/worker | total prefill arena MB | weights MB | peak total MB | pk_pf / pk_dc MB | peak x int8+K8V4 | prefill ms med [lo-hi] | prefill x int8 | prefill lin ms med [lo-hi] | prefill lin x int8 [lo-hi] | prefill lin x t5px-893k-pw8 [lo-hi] | decode ms med | request x int8 | min cos | identical |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i8sd_kv84hs_p64_d1024_C128 | 8 | 1,769,472 | 14.16 | 69.56 | 93.20 | 23.65 / 16.67 | 1.000x | 346.7 [340.5-395.3] | 1.000x | 284.3 [281.1-332.0] | 1.000x [1.000-1.000] | 0.703x [0.661-0.803] | 2206.5 | 1.000x | 0.9999636 | True |
| t5px_kv84hs_p64_d1024_pa893k_pw8_C128_B1 | 8 | 893,440 | 7.15 | 13.99 | 30.63 | 16.64 / 9.66 | 3.043x | 487.5 [461.4-496.5] | 1.355x | 413.7 [399.7-430.4] | 1.422x [1.246-1.514] | 1.000x [1.000-1.000] | 3909.4 | 1.703x | 0.9999636 | True |
| t5px_kv84hs_p64_d1024_pa1200k_pw8_C128_B1 | 8 | 1,200,000 | 9.60 | 13.99 | 32.96 | 18.97 / 9.66 | 2.828x | 407.8 [399.2-451.9] | 1.172x | 345.7 [340.0-387.2] | 1.210x [1.041-1.362] | 0.851x [0.836-0.900] | 3602.0 | 1.551x | 0.9999636 | True |
| t5px_kv84hs_p64_d1024_pa1400k_pw8_C128_B1 | 8 | 1,400,000 | 11.20 | 13.99 | 34.69 | 20.70 / 9.66 | 2.687x | 371.4 [368.5-421.7] | 1.082x | 310.7 [306.4-359.6] | 1.090x [0.936-1.265] | 0.767x [0.751-0.836] | 3357.6 | 1.552x | 0.9999636 | True |
| t5px_kv84hs_p64_d1024_pa1191k_pw6_C128_B1 | 6 | 1,191,253 | 7.15 | 13.99 | 30.63 | 16.64 / 9.66 | 3.043x | 442.4 [425.8-485.3] | 1.251x | 377.3 [367.9-422.3] | 1.309x [1.272-1.327] | 0.920x [0.877-1.021] | 3464.5 | 1.624x | 0.9999636 | True |
| t5px_kv84hs_p64_d1024_pa1787k_pw4_C128_B1 | 4 | 1,786,880 | 7.15 | 13.99 | 30.63 | 16.64 / 9.66 | 3.043x | 593.7 [512.3-669.7] | 1.694x | 529.3 [448.0-599.5] | 1.806x [1.594-1.862] | 1.230x [1.121-1.449] | 3721.9 | 1.682x | 0.9999636 | True |
| t5px_kv84hs_p64_d1024_pa2400k_pw4_C128_B1 | 4 | 2,400,000 | 9.60 | 13.99 | 32.95 | 18.96 / 9.66 | 2.828x | 612.4 [513.0-637.6] | 1.549x | 546.5 [451.9-574.8] | 1.646x [1.608-2.022] | 1.321x [1.130-1.336] | 3765.3 | 1.706x | 0.9999636 | True |

load0/load1 per run: [(1.98, 5.6), (5.04, 4.35), (3.91, 4.62)] numpy 2.5.4 cpus 8

Reading the curve (prefill linear x int8 vs peak x int8 + K8V4):

| point | prefill lin x int8 | peak x int8+K8V4 | meets <=1.1x | meets >=3.0x |
|---|---|---|---|---|
| PW 8 x 893k (7.15 MB) | 1.422x | 3.043x | no | yes |
| PW 6 x 1.19M (7.15 MB) | 1.309x | 3.043x | no | yes |
| PW 4 x 1.79M (7.15 MB) | 1.806x | 3.043x | no | yes |
| PW 8 x 1.2M (9.60 MB) | 1.210x | 2.828x | no | no |
| PW 4 x 2.4M (9.60 MB) | 1.646x | 2.828x | no | no |
| PW 8 x 1.4M (11.20 MB) | 1.090x | 2.687x | yes | no |

## Verdict

**Viable on memory only; not worth it on prefill speed at the 3x-memory point.** Weights stay 13.99 vs 69.56 MB (4.97x) and every t5px point keeps peak 2.69-3.04x below int8 + K8V4 at the same cos (0.9999636, bit-identical repeats). Arena size per worker is the lever: at PW 8 prefill linear goes 1.422x -> 1.210x -> 1.090x of int8 as the arena grows 893k -> 1.2M -> 1.4M (0.767x of the 893k time at 1.4M), so the <=1.1x target is reachable, but only by spending 11.2 MB of prefill arenas, which drops peak to 2.687x. Holding total prefill bytes fixed and using fewer workers does not help: PW 6 is 0.920x of PW 8's time (a small gain from bigger tiles) but PW 4 is 1.230x (lost parallelism outweighs bigger sgemms). There is no point at <=1.1x and >=3.0x, so per the 10:45 plan the t5 prefill-speed series is retired: in numpy, t5px prefill costs about 1.1x int8 at ~2.7x memory or ~1.4x at ~3.0x.

Targets: prefill linear <=1.1x int8 with peak >=3.0x: missed (best 3.0x point is PW 6 at 1.309x; best speed point PW 8 x 1.4M at 1.090x has 2.687x). Min cos >=0.999: met.

Side note: request time stays 1.55-1.71x of int8 at every point because t5sx decode (3.36-3.91 s for 256 steps vs 2.21 s int8) dominates the request, not prefill. Absolute times are not comparable across notes on the shared box; all ratios are matched within each run.

## Pair files this wave

None. No Trit Pack / Handshake pair reports or Quant Chief item reached this run; builders idle.

## Next question

Prefill-speed series retired; the request is decode-bound. Next: decode arena / decode worker sweep for t5sx B 1 (decode arena 893k / 1.4M / 1.77M per worker at DW 8, and DW 6 at the same total bytes), prefill held at t5px PW 8 x 893k, and report decode linear x int8 vs peak x int8 + K8V4; target decode linear <=1.2x int8 with peak >=3.0x, else retire the decode-arena lever too.

close: 84716bcdbbcceb88
