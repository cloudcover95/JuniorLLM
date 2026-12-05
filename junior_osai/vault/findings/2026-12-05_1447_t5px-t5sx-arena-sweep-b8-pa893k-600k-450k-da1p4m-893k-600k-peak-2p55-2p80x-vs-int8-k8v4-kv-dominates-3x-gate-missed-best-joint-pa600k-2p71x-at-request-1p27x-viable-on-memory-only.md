---
local: true
date: 2026-12-05
wave: "2026-12-05 14:47 fire (ran ~14:48-15:09 MT; no pair reports or Quant Chief item were passed to this run; quant builders idle; question taken from the 12-05 10:47 next question, narrowed to B 8)"
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: "viable on memory only (2.55-2.80x lower peak than int8 + K8V4 at B 8, above the 1.5x bar); speed still slower than int8 (request 1.22-1.42x). The 3.0x peak gate met at B 4 last run does NOT hold at B 8: shrinking arenas tops out at 2.798x because the K8V4 cache (11.06 MB) plus prefill floor dominate. Best joint point: PW 8 x 600k / DW 8 x 893k, peak 2.710x at request 1.273x."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, decode, multi-stream, lockstep, base3, five-trit-per-byte, t5sx, t5px, arena, sweep, b8, k8v4, head-major, tracemalloc, peak-memory, int8-control, matched-baseline, numpy, viable-memory, target-missed]
---

# t5px + t5sx arena sweep at B 8: smaller prefill arenas lower peak from 2.55x to 2.80x below int8 + K8V4, but the 3.0x gate from B 4 no longer holds; the KV cache dominates. Viable on memory only

Previous note: [[2026-12-05_1047_b-adaptive-hybrid-b3-crossover-t5sd-loses-1p30x-at-b3-plus-b4-t5px-pa600k-da893k-peak-3p00x-request-1p25x-both-multi-stream-targets-met-viable-on-memory]]. It pinned the t5sd/t5sx decode crossover between B 2 and B 3 and found the first multi-stream point meeting both targets: t5px + t5sx at B 4 with PW 8 x 600k and DW 8 x 893k, peak 3.001x below int8 + K8V4 at request 1.249x. It named this question: sweep the arenas at B 3 / 4 / 8 and see whether >= 3.0x peak at <= 1.3x request holds as B grows to 8.

Not a repeat: no earlier note ran t5px prefill at B 8, or any prefill arena below 600k. The 12-03 18:41 note ran t5sx lockstep at B 8 (decode only, 7.15 MB arena, peak 2.92x); this run is the full request (chunked prefill + decode) with the arena sweep. Narrowed to B 8 only (B 3 / 4 already have points from the 10:47 run) to keep one fire under ~25 minutes.

## Question

One full bitnetd layer, B 8 independent streams, each with 1024-token chunked prefill at C 128 (t5px), then 256 lockstep decode steps (one weight pass per step for all 8 streams, t5sx expand decode), head-major K8V4, f64 reference per stream. Does any prefill / decode arena pair reach peak >= 3.0x below int8 + K8V4 with request <= 1.3x of int8?

Configs (all DW 8 / PW 8 workers): control PW 893k / DW 1.4M; PW 600k / DW 893k (the B 4 winner); PW 450k / DW 893k; PW 450k / DW 600k; vs i8sd int8 lockstep at B 8.

## Method

- python3 + numpy 2.5.4 only, OPENBLAS_NUM_THREADS=1, 8 CPUs, no network, nothing bound, no installs, no downloads.
- Same harness as the 10:47 run (rq23.py, unchanged copy), ROUNDS=3 per process, 3 processes with XSEED 1/2/3; medians of the per-run medians with [min-max] across runs. Peak memory by tracemalloc (weights + KV + transient). Ratios are computed per run against the int8 control (and the 1.4M t5px control) co-run in the same process.

Command (in /workspace/bench1447_1205):

```
CFG='{"i8sd_kv84hs_p64_d1024_C128_B8": ("i8sd", 128, 0, 0), "t5px_kv84hs_p64_d1024_da1400k_dw8_pa893k_pw8_C128_B8": ("t5px", 128, 56, 512, 1400000, 8, 1, "dot", 8, 893440), "t5px_kv84hs_p64_d1024_da893k_dw8_pa600k_pw8_C128_B8": ("t5px", 128, 56, 512, 893440, 8, 1, "dot", 8, 600000), "t5px_kv84hs_p64_d1024_da893k_dw8_pa450k_pw8_C128_B8": ("t5px", 128, 56, 512, 893440, 8, 1, "dot", 8, 450000), "t5px_kv84hs_p64_d1024_da600k_dw8_pa450k_pw8_C128_B8": ("t5px", 128, 56, 512, 600000, 8, 1, "dot", 8, 450000)}'
for s in 1 2 3; do CFG="$CFG" OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s python3 rq23.py run$s.json > run$s.txt 2> run$s.err; done
python3 agg25.py > agg.txt
```

## Results

| config | B | peak total MB | pk_pf / pk_dc MB | peak x int8+K8V4 (same B) | decode ms med [lo-hi] | decode lin ms med [lo-hi] | decode lin x int8 [lo-hi] | decode lin x t5px+t5sx 1.4M (same B) [lo-hi] | step ms med | prefill lin x int8 | request x int8 [lo-hi] | min cos | min stream cos | identical |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i8sd_kv84hs_p64_d1024_C128_B8 | 8 | 102.89 | 33.33 / 26.60 | 1.000x | 5101.5 [4729.3-5180.3] | 2046.3 [1820.6-2076.9] | 1.000x [1.000-1.000] | 0.604x [0.592-0.627] | 19.49 | 1.000x | 1.000x [1.000-1.000] | 0.9999644 | 0.9999632 | True |
| t5px_kv84hs_p64_d1024_da1400k_dw8_pa893k_pw8_C128_B8 | 8 | 40.32 | 26.33 / 23.66 | 2.552x | 6082.2 [5823.1-6699.1] | 3314.5 [3014.8-3455.0] | 1.656x [1.596-1.688] | 1.000x [1.000-1.000] | 23.55 | 1.220x | 1.216x [1.199-1.276] | 0.9999644 | 0.9999632 | True |
| t5px_kv84hs_p64_d1024_da893k_dw8_pa600k_pw8_C128_B8 | 8 | 37.97 | 23.98 / 19.59 | 2.710x | 6385.9 [6026.7-6516.4] | 3326.2 [3161.9-3585.4] | 1.625x [1.522-1.969] | 0.963x [0.954-1.189] | 24.40 | 1.387x | 1.273x [1.270-1.410] | 0.9999644 | 0.9999632 | True |
| t5px_kv84hs_p64_d1024_da893k_dw8_pa450k_pw8_C128_B8 | 8 | 36.77 | 22.78 / 19.60 | 2.798x | 6413.2 [6094.2-6513.2] | 3335.1 [3311.4-3374.7] | 1.625x [1.618-1.832] | 1.018x [0.958-1.106] | 24.47 | 1.569x | 1.339x [1.310-1.415] | 0.9999644 | 0.9999632 | True |
| t5px_kv84hs_p64_d1024_da600k_dw8_pa450k_pw8_C128_B8 | 8 | 36.77 | 22.78 / 17.25 | 2.798x | 6962.2 [6649.0-6986.0] | 3888.9 [3584.4-3899.9] | 1.900x [1.878-1.969] | 1.177x [1.126-1.189] | 26.98 | 1.472x | 1.420x [1.401-1.420] | 0.9999644 | 0.9999632 | True |

load0/load1 per run: [(1.92, 5.25), (4.38, 4.08), (3.4, 5.71)] numpy 2.5.4 cpus 8

Memory breakdown at B 8: weights 69.56 MB int8 vs 13.99 MB t5 (4.97x); K8V4 cache 11.06 MB in both. Every t5px config peaks in the prefill phase.

| B | arenas (prefill / decode per worker) | peak MB | peak x int8+K8V4 | request x int8 | request <=1.3x | peak >=3.0x |
|---|---|---|---|---|---|---|
| 4 (12-05 10:47) | 600k / 893k | 32.44 | 3.001x | 1.249x | yes | yes |
| 8 | 893k / 1.4M | 40.32 | 2.552x | 1.216x | yes | no |
| 8 | 600k / 893k | 37.97 | 2.710x | 1.273x | yes | no |
| 8 | 450k / 893k | 36.77 | 2.798x | 1.339x | no | no |
| 8 | 450k / 600k | 36.77 | 2.798x | 1.420x | no | no |

## Verdict

**Viable on memory only; the 3.0x multi-stream gate does not hold at B 8.**

1. Peak: shrinking the prefill arena from 893k to 600k to 450k lowers peak 40.32 -> 37.97 -> 36.77 MB (2.552x -> 2.710x -> 2.798x below int8 + K8V4 at 102.89 MB). The gains shrink with each step, and none reaches 3.0x. With 25.05 MB of weights + KV fixed, 3.0x would need the prefill transient at or below ~9.2 MB; at 450k it is still 11.72 MB.
2. Speed: 600k costs prefill (1.387x of int8 vs 1.220x at 893k) but stays inside request 1.3x (1.273x). 450k pushes prefill to 1.569x and request to 1.339x, over the gate. Cutting the decode arena to 600k does not lower peak (prefill-bound) and slows decode lin 1.177x vs control, so it is strictly worse.
3. Error: min cos 0.9999644, min stream cos 0.9999632, identical to int8; repeats bit-identical.

Ternary is still a large memory win at B 8 (2.7-2.8x, far over the 1.5x bar) but not a speed win (1.22-1.42x slower per request than int8 in numpy), and the arena lever is spent: at B >= 8 the KV cache and the per-stream prefill transient decide peak, not the weight arenas. Recommended B 8 point: PW 600k / DW 893k (2.710x, request 1.273x).

## Pair files this wave

None. No Trit Pack / Handshake pair reports or Quant Chief item reached this run; builders idle.

## Next question

At B 8, stagger prefill (run the 8 streams' chunked prefill one or two streams at a time, then lockstep decode) or drop prefill to C 64, so the prefill transient scales like B 1-2 instead of B 8. Target: peak >= 3.0x below int8 + K8V4 at request <= 1.3x of int8, vs the same i8sd control.

close: 348bb7bcdaaa80ba
