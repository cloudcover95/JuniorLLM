---
local: true
date: 2026-12-06
wave: "2026-12-06 02:46 fire (ran ~02:48-03:25 MT; bench 02:52-03:16 MT; no pair reports or Quant Chief item were passed to this run; quant builders idle; question taken from the 12-05 14:47 next question, stagger half; C 64 half folded in from the unpublished 12-05 18:45 fire)"
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: viable
verdict_detail: "viable on memory only: t5px+t5sx at B 8 peaks 2.710x below int8 + K8V4 (G1) and 2.394x vs the matched i8sd G2 control (G2), above the 1.5x bar; request still 1.20-1.25x slower than int8. Staggered prefill is not a peak lever: the harness already prefills one stream at a time (G1 = the 14:47 control), and G2 RAISES peak (2.710x -> 2.211x). Target peak >= 3.0x at request <= 1.3x vs i8sd B 8 C128: NOT met by any point (G1 2.710x at 1.237x; unpublished 18:45 C64 PW 600k 3.022x at 1.455x)."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, decode, prefill, staggered-prefill, multi-stream, lockstep, base3, five-trit-per-byte, t5sx, t5px, b8, k8v4, head-major, tracemalloc, peak-memory, int8-control, matched-baseline, numpy, viable-memory, target-missed]
---

# Staggered prefill at B 8: the harness already prefills one stream at a time, so G1 is the 14:47 control (2.710x, request 1.237x); grouping two streams (G2) makes prefill 1.21x faster but raises peak to 2.211x. The 3.0x-at-1.3x target is still missed. Viable on memory only

Previous note: [[2026-12-05_1447_t5px-t5sx-arena-sweep-b8-pa893k-600k-450k-da1p4m-893k-600k-peak-2p55-2p80x-vs-int8-k8v4-kv-dominates-3x-gate-missed-best-joint-pa600k-2p71x-at-request-1p27x-viable-on-memory-only]]. It found that at B 8, shrinking arenas tops out at 2.798x below int8 + K8V4, and that the best joint point is PW 600k / DW 893k (2.710x at request 1.273x). Its next question: at B 8, stagger prefill (1-2 streams at a time, then lockstep decode) or prefill at C 64 so the prefill transient scales like B 1-2. Target: peak >= 3.0x at request <= 1.3x of the i8sd B 8 control, which needs a prefill transient at or below ~9.2 MB excluding KV.

Not a repeat: no earlier note varied how many streams are prefilled together. The C 64 half was measured by the 2026-12-05 18:45 fire but never aggregated or pushed. It is published here for the first time as a companion table, clearly labeled.

## Question

One full bitnetd layer, B 8 independent streams (1024-token chunked prefill at C 128, then 256 lockstep decode steps with t5sx expand decode, head-major K8V4, f64 reference per stream). Does staggered prefill, with streams prefilled in groups of G = 1 or G = 2 one group after another before all 8 decode in lockstep, lower the prefill transient enough to reach peak >= 3.0x below int8 + K8V4 at request <= 1.3x of i8sd B 8 C 128? Controls: i8sd B 8 C 128 at the same G (G1 and G2), and the 14:47 t5px PW 8 x 600k / DW 8 x 893k point.

## Finding about the harness (important for reading the previous two notes)

Reading the request() prefill loop in rq23.py (unchanged since RQ17): `for b in range(B): for p0 in range(0, P_LEN, C): layer84(xs[b][p0:p0 + C], ...)`. The B streams are **already prefilled one after another**, one C-token chunk at a time. So the "all-at-once B 8 prefill" control assumed by the 14:47 next question is in fact G = 1 staggered prefill. The KV-excluded prefill transient confirms it does not scale with B: it is 12.92 MB at B 8 (this run, and 14:47) and also 12.92 MB at B 4 (12-05 10:47: 32.44 - 13.99 weights - 5.53 KV). B only enters the prefill peak through the K8V4 caches (8 x 1.38 = 11.06 MB, all allocated up front and all live at decode anyway). Stagger cannot go below G1. The only open question was whether G > 1 buys speed, and at what peak cost.

## Method

- python3 + numpy 2.5.4 only, OPENBLAS_NUM_THREADS=1, 8 CPUs, no network, nothing bound, no installs, no downloads.
- New harness rq24.py (/workspace/bench0246_1206/rq24.py) = rq23.py plus a 3-line docstring and one minimal change. An optional config-name suffix `_G<g>` prefills the streams g at a time: the g streams' C-token chunks are concatenated into one (g*C, D) block through every linear site (qkv, o, fused gate/up, down), kv84_put and attention run per stream on that stream's own cache (pool over g x 5 heads), groups run one after another, and decode is unchanged. No suffix keeps the exact rq23 code path. Essentials:

```
GG = nG(cfg)   # _G<g>, default 1
if GG == 1: (unchanged rq23 loop: for b: for p0: layer84(xs[b][p0:p0+C], ...))
else:
  for g0 in range(0, B, GG):
    bs = range(g0, min(g0+GG, B))
    for p0 in range(0, P_LEN, C):
      yp = layer84G(concat([xs[b][p0:p0+C] for b in bs]), pfmt, lp, [Cs[b] for b in bs], p0, tp)
layer84G: rms -> qkv lin on g*C rows -> per-stream kv84_put + att84hm_head(q[j*C:(j+1)*C], Cs[j], ...) -> o lin + residual -> rms -> linz_pf -> down lin (acc into x2)
```

- Numerical identity was checked first (probe.py, XSEED 1, keep=True full B 8 outputs, 8 x 1280 x 2560). t5px G2 vs G1: array_equal True, max abs diff 0.0. t5px G8 vs G1: array_equal True, 0.0. i8sd G2 vs G1: array_equal True, 0.0. In the bench all configs give the same cos and identical=True across repeats. G1 peak bytes match the 14:47 and 18:45 rq23 runs (102.89 / 37.97 MB).
- ROUNDS=3 per process, 3 processes with XSEED 1/2/3. Values are medians of the per-run medians, with [min-max] across runs. Peak memory comes from tracemalloc (weights + KV + transient). Ratios are computed per run against controls co-run in the same process. Bench wall time was 24 min (02:52-03:16 MT).

Command (in /workspace/bench0246_1206):

```
CFG='{"i8sd_kv84hs_p64_d1024_C128_B8": ("i8sd", 128, 0, 0), "i8sd_kv84hs_p64_d1024_C128_B8_G2": ("i8sd", 128, 0, 0), "t5px_kv84hs_p64_d1024_da893k_dw8_pa600k_pw8_C128_B8": ("t5px", 128, 56, 512, 893440, 8, 1, "dot", 8, 600000), "t5px_kv84hs_p64_d1024_da893k_dw8_pa600k_pw8_C128_B8_G2": ("t5px", 128, 56, 512, 893440, 8, 1, "dot", 8, 600000)}'
for s in 1 2 3; do CFG="$CFG" OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s python3 rq24.py run$s.json > run$s.txt 2> run$s.err; done
python3 agg27.py > agg.txt
```

## Results: staggered prefill (this run, 2026-12-06 02:52-03:16 MT)

| config | prefill group G | peak total MB | pk_pf / pk_dc MB | prefill transient excl. KV MB | peak x int8+K8V4 (i8sd G1) | prefill ms med [lo-hi] | prefill x i8sd G1 [lo-hi] | decode lin x i8sd G1 [lo-hi] | step ms med | request ms med [lo-hi] | request x i8sd G1 [lo-hi] | request x i8sd same G [lo-hi] | request x t5px G1 [lo-hi] | min cos | min stream cos | identical |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i8sd_kv84hs_p64_d1024_C128_B8 | 1 | 102.89 | 33.33 / 26.60 | 22.27 | 1.000x | 2126.1 [1856.2-2264.7] | 1.000x [1.000-1.000] | 1.000x [1.000-1.000] | 18.17 | 6816.9 [6445.9-7237.0] | 1.000x [1.000-1.000] | 1.000x [1.000-1.000] | 0.808x [0.783-0.814] | 0.9999644 | 0.9999632 | True |
| i8sd_kv84hs_p64_d1024_C128_B8_G2 | 2 | 111.42 | 41.86 / 26.60 | 30.81 | 0.923x | 1877.7 [1699.7-1916.5] | 0.901x [0.829-0.916] | 0.959x [0.938-0.973] | 17.71 | 6556.0 [6215.1-6719.4] | 0.962x [0.928-0.964] | 1.000x [1.000-1.000] | 0.756x [0.755-0.777] | 0.9999644 | 0.9999632 | True |
| t5px_kv84hs_p64_d1024_da893k_dw8_pa600k_pw8_C128_B8 | 1 | 37.97 | 23.98 / 19.59 | 12.92 | 2.710x | 2831.7 [2578.1-3028.7] | 1.337x [1.332-1.389] | 1.534x [1.505-1.548] | 21.82 | 8432.3 [8230.8-8892.2] | 1.237x [1.229-1.277] | 1.237x [1.229-1.277] | 1.000x [1.000-1.000] | 0.9999644 | 0.9999632 | True |
| t5px_kv84hs_p64_d1024_da893k_dw8_pa600k_pw8_C128_B8_G2 | 2 | 46.54 | 32.55 / 19.60 | 21.49 | 2.211x | 2330.6 [2123.5-2505.3] | 1.106x [1.096-1.144] | 1.569x [1.533-1.618] | 21.65 | 8019.8 [7745.0-8661.4] | 1.197x [1.176-1.202] | 1.246x [1.223-1.289] | 0.951x [0.941-0.974] | 0.9999644 | 0.9999632 | True |

max peak_total spread across runs (bytes): 196688
load0/load1 per run: [(3.03, 3.63), (3.67, 4.67), (4.11, 3.41)] numpy 2.5.4 cpus 8

Matched-G view: t5px G2 vs the i8sd G2 control is 111.42 / 46.54 MB = **2.394x** lower peak at request **1.246x** [1.223-1.289].

Single-seed probe (XSEED 1, one tracemalloc request each, not timed under ROUNDS, 02:50-02:52 MT): all-at-once **t5px G8 C 128 peaks at 94.22 MB** (pk_pf 80.23 MB, 1.092x below i8sd G1), G2 at 46.41 MB, and G1 at 37.99 MB. The prefill transient grows about 8.5-8.6 MB for every extra stream in a group (t5px +8.57 MB, i8sd +8.54 MB from G1 to G2). That is one stream's C 128 activation set (qkv 1.97 MB, gate/up partial and z 3.5 MB, x2 / h / att 1.3 MB each), stacked.

## Companion: prefill C 64 (measured 2026-12-05 18:45-19:28 MT by the 18:45 fire, rq23.py unchanged, 3 seeds x ROUNDS=3; never aggregated or pushed until now)

| config | C | peak total MB (median of runs) | pk_pf / pk_dc MB | prefill transient excl. KV MB | peak x int8+K8V4 C128 | peak x int8+K8V4 C64 | prefill ms med [lo-hi] | prefill lin x int8 C128 [lo-hi] | decode lin x int8 [lo-hi] | step ms med | request ms med [lo-hi] | request x int8 C128 [lo-hi] | request x int8 C64 [lo-hi] | request x t5px C128 PW 600k [lo-hi] | min cos | min stream cos | dmae | identical |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i8sd_kv84hs_p64_d1024_C128_B8 | 128 | 102.89 | 33.33 / 26.60 | 22.27 | 1.000x | 0.962x | 2141.7 [2033.1-2172.8] | 1.000x [1.000-1.000] | 1.000x [1.000-1.000] | 18.79 | 7082.0 [7065.4-7115.3] | 1.000x [1.000-1.000] | 0.877x [0.790-0.885] | 0.781x [0.759-0.790] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| i8sd_kv84hs_p64_d1024_C64_B8 | 64 | 98.98 | 29.42 / 26.60 | 18.36 | 1.039x | 1.000x | 3314.8 [3102.5-3365.4] | 1.506x [1.488-1.519] | 1.005x [0.998-1.238] | 19.05 | 8055.7 [8036.0-8961.0] | 1.140x [1.129-1.265] | 1.000x [1.000-1.000] | 0.893x [0.866-0.988] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da893k_dw8_pa600k_pw8_C128_B8 | 128 | 37.97 | 23.98 / 19.59 | 12.92 | 2.710x | 2.607x | 3006.4 [2934.7-3052.2] | 1.499x [1.459-1.528] | 1.607x [1.598-1.838] | 23.45 | 9071.7 [9003.1-9303.1] | 1.281x [1.265-1.317] | 1.120x [1.012-1.155] | 1.000x [1.000-1.000] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da893k_dw8_pa893k_pw8_C64_B8 | 64 | 36.39 | 22.40 / 19.60 | 11.34 | 2.827x | 2.720x | 3674.0 [3543.6-3926.2] | 1.837x [1.647-1.863] | 1.608x [1.596-1.772] | 23.35 | 9689.3 [9647.2-10101.4] | 1.368x [1.356-1.430] | 1.200x [1.081-1.254] | 1.072x [1.068-1.086] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da893k_dw8_pa600k_pw8_C64_B8 | 64 | 34.05 | 20.06 / 19.60 | 9.00 | 3.022x | 2.907x | 4145.8 [3937.4-4714.6] | 1.975x [1.881-2.447] | 1.732x [1.621-1.742] | 23.99 | 10303.0 [10072.8-11285.7] | 1.455x [1.426-1.586] | 1.250x [1.150-1.404] | 1.136x [1.083-1.254] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da893k_dw8_pa450k_pw8_C64_B8 | 64 | 33.59 | 18.84 / 19.60 | 7.78 | 3.063x | 2.947x | 4583.8 [4282.0-5074.5] | 2.389x [2.061-2.512] | 1.597x [1.577-1.833] | 23.74 | 10413.7 [10281.1-11425.3] | 1.464x [1.452-1.617] | 1.296x [1.147-1.418] | 1.157x [1.133-1.228] | 0.9999644 | 0.9999632 | 0.0058099 | True |

max peak_total spread across runs (bytes): 70608
load0/load1 per run: [(1.55, 3.23), (2.59, 4.88), (4.28, 4.32)] numpy 2.5.4 cpus 8

## Summary vs target (peak >= 3.0x below i8sd B 8 C 128 = 102.89 MB, request <= 1.3x of i8sd B 8 C 128)

| point | peak MB | peak x int8+K8V4 | request x i8sd C128 | peak >= 3.0x | request <= 1.3x |
|---|---|---|---|---|---|
| t5px PW 600k C128 G1 (= 14:47 control, this run) | 37.97 | 2.710x | 1.237x | no | yes |
| t5px PW 600k C128 G2 (this run) | 46.54 | 2.211x | 1.197x | no | yes |
| t5px PW 600k C128 G8 (probe, 1 seed) | 94.22 | 1.092x | n/a | no | n/a |
| t5px PW 893k C64 G1 (12-05 18:45, unpublished) | 36.39 | 2.827x | 1.368x | no | no |
| t5px PW 600k C64 G1 (12-05 18:45, unpublished) | 34.05 | 3.022x | 1.455x | yes | no |
| t5px PW 450k C64 G1 (12-05 18:45, unpublished) | 33.59 | 3.063x | 1.464x | yes | no |

## Verdict

**Viable on memory only. Staggered prefill is not the lever, and the 3.0x-at-1.3x target is not met.**

1. Stagger: the previous harness already ran G1 (one stream at a time), so the hoped-for drop from "B 8-scaled" to "B 1-2-scaled" prefill transient was already banked in the 14:47 numbers. G2 is strictly worse on memory: the KV-excluded prefill transient rises 12.92 -> 21.49 MB and peak 37.97 -> 46.54 MB (2.710x -> 2.211x). The matched i8sd G2 control rises in step (102.89 -> 111.42 MB).
2. Speed: G2 is a real prefill speed lever. Doubling the sgemm rows makes t5px prefill 1.21x faster (2831.7 -> 2330.6 ms; 1.337x -> 1.106x of i8sd G1), so request improves 1.237x -> 1.197x of i8sd G1. The i8sd prefill also gains (0.901x), so against the matched i8sd G2 control t5px G2 is still 1.246x slower. Decode is unchanged (1.53-1.57x of int8 lin).
3. C 64 (companion): C 64 does reach 3.0x (PW 600k 3.022x, PW 450k 3.063x), but request is 1.455-1.464x, over 1.3x. Peak is then set jointly by prefill (20.06 MB) and the decode floor (19.60 MB = KV 11.06 + decode transient ~8.5 MB). Even a zero-cost prefill would cap at 102.89 / (13.99 + 19.60) = 3.063x.
4. Error: min cos 0.9999644, min stream cos 0.9999632 for every config, same as int8, and repeats bit-identical. G > 1 is bit-identical to G1.

Ternary stays a large memory win at B 8 (2.2-3.06x, all far over the 1.5x bar) but not a speed win (1.20-1.46x slower per request than int8 in numpy). The only points meeting the 3.0x peak gate (C 64) miss the request gate by about 0.16x.

## Pair files this wave

None. No Quant Chief item or Trit Pack / Handshake pair reports reached chat this wave; builders idle. No pair files to link.

## Next question

At B 8 C 128 PW 600k / DW 893k, stream the MLP over F-column blocks (gate/up tile -> silu*up -> immediately accumulate that block's down partial into x2, so the C x F z and gate/up never fully materialize) and free qkv before o. Can that cut the KV-excluded prefill transient from 12.92 to <= ~9.2 MB (needed for 3.0x), ideally <= 8.5 MB (the decode floor) while keeping C 128 prefill speed? Combine with G2 only if it fits. Target: peak >= 3.0x below i8sd B 8 C 128 (102.89 MB) at request <= 1.3x; the ceiling is 3.063x unless the decode transient also shrinks.

close: 71a784ff8a215939
