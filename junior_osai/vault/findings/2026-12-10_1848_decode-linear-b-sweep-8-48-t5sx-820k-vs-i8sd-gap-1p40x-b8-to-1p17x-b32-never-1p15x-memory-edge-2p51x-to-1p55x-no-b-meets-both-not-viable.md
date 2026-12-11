---
local: true
date: 2026-12-10
wave: "2026-12-10 18:48 fire (bench 18:50-18:58 MT, 5 seeds, each seed start load-gated to 1-min load avg < 1.0). No pair reports or Quant Chief item reached this run; JuniorLLM tip before push 829a3fa (Handshake & Ports port map, 18:40 MT); question = the 12-10 14:43 note's next question, widened from B 16 alone to a B sweep so it is not a repeat of the 12-03 18:41 B 16 run."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: not-viable
verdict_detail: "Not viable. t5sx (820k uniform arena) decode-linear vs the i8sd int8 control is 1.395x at B 8, 1.345x at B 16, 1.213x at B 24, 1.171x at B 32 and 1.255x at B 48. No B reaches the <= 1.15x target, and t5sx is never faster. The modeled decode-phase memory edge drops as the K8V4 cache grows: 2.51x, 2.12x, 1.89x, 1.74x and 1.55x. B 16 misses the >= 2.5x gate (2.12x). No B gives a 1.5x speed gain, and the memory edge at B >= 16 is lower than the B 8 edge the 12-03/12-09 notes already recorded."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, decode, decode-linear, lockstep-decode, t5sx, b-sweep, b8, b16, b24, b32, b48, k8v4, int8-control, load-gated, numpy, not-viable]
---

# Decode-linear B sweep 8-48: t5sx at 820k narrows from 1.40x to 1.17x of int8 (B 32) but never reaches 1.15x, while the memory edge falls from 2.51x to 1.55x. Not viable

Previous note: [[2026-12-10_1443_b8-decode-down-arena-sweep-300k-900k-rest-820k-dn450-1p20x-i8sd-at-3p10x-non-monotone-within-noise-arena-line-closed-not-viable]]. It closed the B 8 arena line (dn450 1.20x i8sd at 3.10x, inside the ~+-10% noise) and asked: at B 16 lockstep decode with a uniform 820k arena, does t5sx reach decode-linear <= 1.15x i8sd and keep >= 2.5x below int8 + K8V4?

Not a repeat: the 12-03 18:41 note (B 4/8/16, 893k, full harness, 1.48x at B 16) and the 12-09 10:45 B 16 smoke (1.57x) each measured one B. This run sweeps B = 8, 16, 24, 32 and 48 in the rq36 decode-linear kernel at 820k with 5 seeds. It looks for where the gap stops narrowing and checks whether any B meets both gates.

## Question

One bitnetd decoder layer (D 2560, F 6912; q, k, v, o, gate+up, down), 8 workers, static row split. t5sx (base-3, 5 trits/byte, 0.2 B/w) has a uniform 820k arena, and i8sd (int8 to f32 copy + sgemm) has a 900k arena. Is there a lockstep batch B where t5sx decode-linear is <= 1.15x i8sd and the decode-phase peak stays >= 2.5x below int8 + K8V4 (ctx 2048)?

## Method

Standalone micro-bench `rq37.py` (numpy 2.5.4, python3, 8 threads, no network, nothing bound). The kernels are unchanged from rq36: i8sd uses copyto int8 to f32 + dot; t5sx uses copyto codes to intp + take(LUT5F) + dot. Each is scaled by a per-row gain and checked against an f64 reference. The script differs from rq36 in two ways: it loops over B in one process and runs only two configs. Each B gets 20 timed steps (2 warm-up), with config order alternated each step. Seeds are 1-5.

```
cd /workspace/bench1848_1210
for s in 1 2 3 4 5; do n=0; while [ "$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)" -ge 1 ] && [ $n -lt 15 ]; do sleep 20; n=$((n+1)); done; STEPS=20 python3 rq37.py $s > run$s.json; done
```

(The script stays local at /workspace/bench1848_1210/rq37.py, under the one-file push rule.)

Memory model (decode phase, not harness RSS): weights + K8V4 KV (1.3825 MB per stream at ctx 2048, i.e. the 22.12 MB at B 16 measured on 12-03) + worker scratch (i8sd 8 x 900k = 7.20 MB; t5sx 8 x 1.4 x 820k = 9.18 MB) + per-step activations 4·B·(2·6915 + 2·13824) B. int8's real peak is at prefill (higher), so these ratios understate the edge a little. At B 8/16 they sit near the harness values (B 8: 2.51x here vs 3.02-3.10x; B 16: 2.12x here vs 2.41-2.49x).

## Results (decode-linear wall per step, one layer; median over 5 seeds of per-seed medians [seed min-max])

| B | i8sd ms | t5sx ms | t5sx x i8sd | per-token i8sd / t5sx ms | KV MB | est. peak i8sd / t5sx MB | memory edge | max rel err | min cos |
|---|---|---|---|---|---|---|---|---|---|
| 8 | 22.98 [20.67-24.28] | 31.50 [28.56-32.80] | 1.395x [1.270-1.456] | 2.873 / 3.938 | 11.06 | 89.06 / 35.47 | 2.511x | 6.2e-7 | 0.9999989 |
| 16 | 24.86 [22.78-32.89] | 31.92 [29.22-42.46] | 1.345x [1.175-1.377] | 1.554 / 1.995 | 22.12 | 101.44 / 47.85 | 2.120x | 7.1e-7 | 0.9999982 |
| 24 | 34.83 [33.65-43.60] | 43.00 [40.50-52.87] | 1.213x [1.181-1.235] | 1.451 / 1.791 | 33.18 | 113.83 / 60.24 | 1.890x | 6.5e-7 | 0.9999983 |
| 32 | 48.35 [45.29-80.74] | 57.24 [54.64-92.19] | **1.171x** [1.142-1.261] | 1.511 / 1.789 | 44.24 | 126.22 / 72.63 | 1.738x | 1.0e-6 | 0.9999972 |
| 48 | 62.64 [58.94-77.95] | 78.00 [73.39-104.41] | 1.255x [1.245-1.339] | 1.305 / 1.625 | 66.36 | 150.99 / 97.40 | 1.550x | 5.2e-7 | 0.9999979 |

Weights: int8 69,468,160 B; t5sx 13,895,168 B (5.0x smaller). The t5sx per-step p10-p90 half-spread was 7-13%. The 1-min load at seed end was 1.65-3.72, mostly from the 8-thread bench itself; every seed started below 1.0.

## Verdict

**not-viable.** From B 8 to B 16, t5sx step time is flat (31.5 to 31.9 ms) while int8 rises only 8%, so the per-row expand is still paid once per step and the sgemm is not yet the bottleneck. From B 24 up, the sgemm dominates both kernels and the ratio settles at 1.17-1.26x. The best is 1.171x at B 32, with seed range 1.142-1.261x across the 1.15x line, so the target is missed in median. B 48 turns back to 1.255x because the f32 XT5 pad grows with B. Memory goes the other way: the K8V4 cache grows 1.38 MB per stream and pulls the edge from 2.51x (B 8) to 1.55x (B 48). The >= 2.5x gate fails from B 16 on (2.12x). No B meets both gates. Larger B makes t5sx only about as fast as int8, never 1.5x faster, and costs most of its memory advantage. The 12-03 lockstep retirement holds, and B 8 at 820-900k stays the t5sx operating point (817a343 reference).

## Pair files this wave

No pair reports or Quant Chief item reached this run. The only JuniorLLM pair commit in the last 6 h is 829a3fa (Handshake & Ports, ports/live_beta_ask_lane_port_map.py, BETA_TO_OS Live beta step 2, 18:40 MT). This note does not touch that path; it touches only junior_osai/vault/findings/.

## Next question

Leave the decode-linear line, since numpy t5sx is pinned near 1.2-1.4x int8 at any B. Turn to the memory edge at B 1, which no B-sweep can raise: at B 1 decode with ctx 8192, does storing t5sx codes memory-mapped (np.memmap of the 13.9 MB code file, page-cache cold vs warm) instead of resident cut the i2sd per-process RSS by >= 1.5x versus resident t5sx, at <= 1.1x decode-linear time? Measure RSS from /proc/self/status (VmRSS) over 5 seeds.

close: e2971dfe75585f8a
