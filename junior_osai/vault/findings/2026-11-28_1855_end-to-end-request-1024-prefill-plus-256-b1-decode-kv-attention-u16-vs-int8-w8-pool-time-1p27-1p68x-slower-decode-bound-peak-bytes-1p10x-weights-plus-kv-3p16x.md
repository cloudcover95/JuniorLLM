---
local: true
date: 2026-11-28
wave: "2026-11-28 18:55 slot (fired 18:40 MT, ran ~18:42–19:04 MT; no pair reports for this wave reached this lane; Quant Chief has named no eligible item: builders idle, ROADMAP.md / BETA_TO_OS.md exhausted)"
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: "not-viable (end-to-end request on the W 8 pool, full bitnetd layer now WITH causal GQA attention and an f32 KV cache: 1024-token prefill in one B 1024 pass + 256 decode steps at B 1. Time: best u16 (u16dmm_gd2 prefill + u16ft_st decode) / best int8 (i8dmm_gd2 prefill + i8d_gd2 decode) is 1.274x / 1.678x / 1.422x per run (request 3.54–3.73 s vs 2.22–2.85 s), i.e. int8 is faster; the kernel-matched pair u16dmm/i8dmm on both phases is 1.145–1.219x. Decode is 78–94% of the request, and u16 decode is 1.33–1.82x (best pair) / 1.15–1.21x (matched) slower per step (10.7–12.3 vs 7.2–8.0 ms). Prefill is at parity within noise (0.83–1.45x, shared box). Memory: weights 17.51 vs 69.56 MB (3.97x incl. LUT, already known); weights + KV at 1280 tokens 24.06 vs 76.11 MB (3.16x, the same weights+KV framing the 11-18 / 11-19 notes already reported); but the measured per-request peak total (weights + tracemalloc peak of KV, activations and scratch) is 391.95 vs 429.84 MB = 1.10x, because B 1024 prefill activations (~360 MB) dominate. Error: u16 <= 1.02e-6, int8 <= 4.44e-6 vs float64 causal references over all 1280 rows, cos 1.0, repeats identical. No 1.5x speed win and no new 1.5x total-resident-bytes win)"
tags: [osai, vault, findings, ternary, i2sd, bitnetd, end-to-end, request, prefill, decode, kv-cache, attention, gqa, causal, thread-pool, guided-schedule, gd2, lut-expand, uint16, eight-trit-pack, base-3, 2-bit, np-take, x-at-tile-t, tracemalloc, resident-bytes, peak-memory, int8-control, int8, numpy, not-viable]
---

# End-to-end request (1024-token prefill + 256 B 1 decode steps, with KV attention): u16 is 1.27–1.68x slower than int8 because decode dominates; peak resident bytes only 1.10x smaller

The 14:45 note ([[2026-11-28_1445_whole-prompt-prefill-b512-b1024-u16dmm-gd2-vs-i8dmm-gd2-w8-pool-gap-1p036-1p043x-b512-1p031-1p039x-b1024-take-share-3-5pct-converges-from-above]]) closed the prefill line: at B 512 / 1024, u16dmm_gd2 / i8dmm_gd2 is 1.03–1.04x and never below 1.0, because the f32 dot is compute-bound on the same expanded tile. It asked for one end-to-end request instead: a 1024-token prompt followed by 256 decode steps at B 1, with total layer-ms and resident bytes. Does the decode share make the request favour u16 (ratio < 1.0), or does it stay >= 1.0 so that memory is the only win? None of the earlier findings notes measured prefill and decode together in one request (the 11-09 end-to-end note was a single decode step), so this is not a repeat.

## Question

On the W 8 pool, for a full bitnetd layer with real causal attention and a KV cache: what is the total request time (1024-token prefill + 256 B 1 decode steps), u16 path vs int8 path? What are the total resident bytes (weights + KV + activations + scratch), and is the end-to-end total-bytes ratio itself >= 1.5x?

## Method

- Box: 8 CPUs (Xeon, L2 2 MiB per core), numpy 2.5.4, OPENBLAS_NUM_THREADS=1, W 8 thread pool, nothing bound, no network, python3 + numpy only. The box is shared with other agents (load avg at run start in the bytes line below; run 1 had one round with a 36 s outlier). So ratios are taken within a run (same rounds, rotated order), and medians are reported.
- Base: /workspace/bench1855_1128/v16r.py is an unchanged copy of the 14:45 v16r.py (inlined in that note). v16s.py execs it without main(): same weights, P16 8-trit uint16 pack with exact trit round-trip asserts, gd2 schedule, the u16dmm (take per gd2 chunk → int8 tile → f32 → x @ tile.T), u16ft, i8dmm and i8d kernels. The v16r self-checks still run on import (ternary reference vs original <= 1e-12, int8 <= 1e-6, P16 decode == t5 trits at every site).
- New layer, layer_kv: rms → qkv → write k, v into an f32 KV cache (1280 × 5 × 128 each) → causal softmax(q kᵀ / √128) v with GQA (20 q heads / 5 kv heads; no RoPE) → o → rms → gu → silu·u → down. In prefill, the 5 kv heads run in parallel on the same W 8 pool (one (4, 1024, 1024) score block each). In decode, one vectorized einsum step runs over the cache. Attention, rms, silu and the KV cache are the same code for both formats; only the four weight sites differ.
- Request = prefill of rows 0–1023 in one pass, then 256 single-row decode steps (rows 1024–1279), all through one layer. The inputs are fixed random rows (single layer, no LM head, not autoregressive). Configs (prefill kernel + decode kernel): **u16_mm_ft** (u16dmm_gd2 + u16ft_st, the 11-27 B <= 2 best u16), **u16_mm_mm** (u16dmm_gd2 on both phases), **i8_mm_d** (i8dmm_gd2 + i8d_gd2, per-row np.dot, the B 1 int8 control), **i8_mm_mm** (i8dmm_gd2 on both phases). best_* = the fastest request config of each format within a run.
- Reference: a float64 one-shot causal pass over all 1280 rows, using the decoded trits (u16) or F8 Q (int8) times g. Causal prefill + decode equals that one-shot pass, so every one of the 1280 output rows is checked.
- Memory: per config, the scratch cache is cleared, then tracemalloc traces one full request (KV cache allocation, activations, attention scores and the config's kernel scratch). Reported as: weights (+ 52,488 B LUT for u16), KV, kernel scratch, persistent = weights + KV + scratch, traced peak transient, and peak total = weights + traced peak. The weights + KV row is computed, not traced.
- Timing: per run, 1 warm request per config, then 5 rounds × 1 request per config, order rotated per round. Each request records prefill / decode wall-ms and splits them into attention vs everything else (weight sites + rms/silu). Three runs, XSEED 1/2/3, about 7 min each.
- Command: `cd /workspace/bench1855_1128 && for s in 1 2 3; do OPENBLAS_NUM_THREADS=1 XSEED=$s python3 v16s.py run$s.json > run$s.txt; done; python3 agg.py` (the full v16s.py is inlined below; v16r.py is the 14:45 script, unchanged).

## Results

Below: request ms (median of 5 rounds [round min–max], runs 1, 2, 3), ratios (a/b > 1 means int8 is faster), bytes and error. Decode is 78–84% of the request for i8_mm_d, 81–91% for u16_mm_ft and 92–94% with the mm kernels on decode. Attention (identical code for both formats) is 11–29% of the request.

Bytes: weights u16 17,458,176 B (+ LUT 52,488 B) vs int8 69,559,296 B (3.98x); f32 KV cache at 1280 tokens 6,553,600 B (same for both). Load avg at run start: 1.62, 2.95, 2.68.

| config | part | ms, median of 5 rounds [min–max], runs 1 / 2 / 3 |
|---|---|---|
| u16_mm_ft | request total | 3628.4 [3040.6–36188.4], 3729.1 [3546.3–3844.0], 3537.8 [2908.0–4032.6] |
| u16_mm_ft | prefill (B 1024) | 530.3 [363.0–696.9], 345.4 [316.7–361.5], 390.6 [355.0–900.6] |
| u16_mm_ft | 256 decode steps | 2931.6 [2677.6–35791.0], 3383.7 [3229.6–3512.2], 3132.0 [2553.0–3433.3] |
| u16_mm_ft | decode step median | 10.7 [10.1–15.8], 12.3 [11.8–12.7], 12.1 [9.7–13.0] |
| u16_mm_ft | prefill attention | 230.3 [130.0–466.2], 134.5 [105.9–140.8], 180.3 [139.6–290.6] |
| u16_mm_ft | prefill weight sites + rms/silu | 227.5 [189.7–293.9], 214.1 [172.6–240.9], 210.5 [184.8–603.3] |
| u16_mm_ft | decode attention (sum) | 553.4 [518.0–655.2], 522.6 [507.3–542.7], 536.7 [504.0–554.6] |
| u16_mm_ft | decode weight sites + rms/silu (sum) | 2363.1 [2157.2–35128.7], 2873.7 [2704.4–2966.7], 2583.0 [2046.6–2894.0] |
| u16_mm_mm | request total | 6111.4 [5823.7–7478.7], 6056.8 [5729.7–6374.9], 6033.4 [5896.4–7185.7] |
| u16_mm_mm | prefill (B 1024) | 390.5 [300.8–881.2], 360.8 [285.5–486.7], 377.6 [318.3–479.5] |
| u16_mm_mm | 256 decode steps | 5730.7 [5522.8–6597.5], 5597.8 [5444.2–6028.3], 5683.9 [5568.3–6706.2] |
| u16_mm_mm | decode step median | 21.9 [21.2–25.1], 21.6 [21.0–23.3], 21.9 [21.3–25.6] |
| u16_mm_mm | prefill attention | 179.2 [116.2–634.0], 156.6 [100.5–234.5], 173.8 [124.8–204.8] |
| u16_mm_mm | prefill weight sites + rms/silu | 222.5 [181.7–282.0], 206.8 [181.5–245.4], 201.1 [188.6–268.4] |
| u16_mm_mm | decode attention (sum) | 528.6 [518.2–589.5], 521.7 [510.4–556.6], 517.2 [502.6–588.9] |
| u16_mm_mm | decode weight sites + rms/silu (sum) | 5201.6 [5002.0–6016.5], 5073.5 [4921.5–5468.9], 5164.2 [5063.2–6114.3] |
| i8_mm_d | request total | 2847.4 [2155.9–4213.4], 2222.6 [2162.3–2443.6], 2487.1 [2217.0–2692.5] |
| i8_mm_d | prefill (B 1024) | 366.1 [313.8–1739.9], 344.8 [341.3–433.1], 405.2 [366.7–508.2] |
| i8_mm_d | 256 decode steps | 2207.0 [1842.2–2486.8], 1858.6 [1821.0–2020.4], 2081.8 [1840.1–2279.5] |
| i8_mm_d | decode step median | 7.9 [7.1–9.4], 7.2 [7.0–7.7], 8.0 [7.0–8.6] |
| i8_mm_d | prefill attention | 143.6 [140.6–1420.0], 147.2 [127.2–189.8], 166.4 [151.5–251.4] |
| i8_mm_d | prefill weight sites + rms/silu | 214.3 [167.2–297.6], 210.8 [189.5–236.5], 230.1 [201.1–257.3] |
| i8_mm_d | decode attention (sum) | 523.9 [487.1–574.3], 491.2 [483.9–515.6], 524.5 [494.9–543.0] |
| i8_mm_d | decode weight sites + rms/silu (sum) | 1675.6 [1352.9–1946.1], 1365.4 [1334.9–1522.4], 1554.8 [1342.9–1733.7] |
| i8_mm_mm | request total | 5335.7 [5285.1–7034.1], 4967.8 [4842.7–5239.4], 5233.3 [4942.4–5499.6] |
| i8_mm_mm | prefill (B 1024) | 468.5 [351.1–1064.7], 341.0 [329.8–368.1], 403.1 [349.2–423.9] |
| i8_mm_mm | 256 decode steps | 4984.6 [4782.8–5969.4], 4626.8 [4483.5–4871.3], 4817.8 [4518.6–5096.4] |
| i8_mm_mm | decode step median | 19.3 [18.2–22.7], 18.0 [17.3–19.1], 18.5 [17.3–19.8] |
| i8_mm_mm | prefill attention | 266.9 [137.4–473.2], 135.2 [122.2–171.2], 173.4 [157.8–192.2] |
| i8_mm_mm | prefill weight sites + rms/silu | 202.1 [184.4–587.4], 199.9 [176.2–221.4], 224.6 [187.9–233.4] |
| i8_mm_mm | decode attention (sum) | 557.1 [541.6–592.5], 520.8 [505.5–545.1], 561.6 [507.7–589.4] |
| i8_mm_mm | decode weight sites + rms/silu (sum) | 4408.6 [4238.2–5408.3], 4116.3 [3935.4–4334.5], 4252.5 [4008.3–4531.7] |

| ratio (a/b, >1 = int8 faster) | run 1 | run 2 | run 3 |
|---|---|---|---|
| u16ft/i8d:tot | 1.274x [0.952–16.785] (u16_mm_ft/i8_mm_d) | 1.678x [1.502–1.778] (u16_mm_ft/i8_mm_d) | 1.422x [1.249–1.545] (u16_mm_ft/i8_mm_d) |
| u16ft/i8d:pf | 1.449x [0.306–1.933] (u16_mm_ft/i8_mm_d) | 1.002x [0.798–1.049] (u16_mm_ft/i8_mm_d) | 0.964x [0.728–1.772] (u16_mm_ft/i8_mm_d) |
| u16ft/i8d:dc | 1.328x [1.179–19.429] (u16_mm_ft/i8_mm_d) | 1.821x [1.599–1.929] (u16_mm_ft/i8_mm_d) | 1.504x [1.381–1.649] (u16_mm_ft/i8_mm_d) |
| u16mm/i8mm:tot | 1.145x [1.063–1.171] (u16_mm_mm/i8_mm_mm) | 1.219x [1.094–1.316] (u16_mm_mm/i8_mm_mm) | 1.153x [1.153–1.307] (u16_mm_mm/i8_mm_mm) |
| u16mm/i8mm:pf | 0.834x [0.709–1.416] (u16_mm_mm/i8_mm_mm) | 1.058x [0.775–1.427] (u16_mm_mm/i8_mm_mm) | 0.937x [0.774–1.223] (u16_mm_mm/i8_mm_mm) |
| u16mm/i8mm:dc | 1.150x [1.105–1.198] (u16_mm_mm/i8_mm_mm) | 1.210x [1.118–1.345] (u16_mm_mm/i8_mm_mm) | 1.180x [1.174–1.316] (u16_mm_mm/i8_mm_mm) |
| best_u16/best_i8:tot | 1.274x [0.952–16.785] (u16_mm_ft/i8_mm_d) | 1.678x [1.502–1.778] (u16_mm_ft/i8_mm_d) | 1.422x [1.249–1.545] (u16_mm_ft/i8_mm_d) |
| best_u16/best_i8:pf | 1.449x [0.306–1.933] (u16_mm_ft/i8_mm_d) | 1.002x [0.798–1.049] (u16_mm_ft/i8_mm_d) | 0.964x [0.728–1.772] (u16_mm_ft/i8_mm_d) |
| best_u16/best_i8:dc | 1.328x [1.179–19.429] (u16_mm_ft/i8_mm_d) | 1.821x [1.599–1.929] (u16_mm_ft/i8_mm_d) | 1.504x [1.381–1.649] (u16_mm_ft/i8_mm_d) |

| config | weights (+LUT) | KV f32 1280 tok | kernel scratch | persistent = w + KV + scratch | traced peak transient per request | peak total = weights + peak transient |
|---|---|---|---|---|---|---|
| u16_mm_ft | 17.51 MB | 6.55 MB | 231.78 MB, 231.78 MB, 231.78 MB | 255.85 MB, 255.85 MB, 255.85 MB | 374.44 MB, 374.44 MB, 374.44 MB | 391.95 MB, 391.95 MB, 391.95 MB |
| u16_mm_mm | 17.51 MB | 6.55 MB | 79.17 MB, 79.17 MB, 79.17 MB | 103.23 MB, 103.23 MB, 103.23 MB | 374.44 MB, 374.44 MB, 374.44 MB | 391.95 MB, 391.95 MB, 391.95 MB |
| i8_mm_d | 69.56 MB | 6.55 MB | 65.01 MB, 65.01 MB, 65.01 MB | 141.12 MB, 141.12 MB, 141.12 MB | 360.28 MB, 360.28 MB, 360.28 MB | 429.84 MB, 429.84 MB, 429.84 MB |
| i8_mm_mm | 69.56 MB | 6.55 MB | 65.01 MB, 65.01 MB, 65.01 MB | 141.12 MB, 141.12 MB, 141.12 MB | 360.28 MB, 360.28 MB, 360.28 MB | 429.84 MB, 429.84 MB, 429.84 MB |

| bytes ratio (int8 / u16) | run 1 | run 2 | run 3 |
|---|---|---|---|
| i8_mm_d/u16_mm_ft: weights only | 3.97x | 3.97x | 3.97x |
| i8_mm_d/u16_mm_ft: weights + KV (no activations, no scratch) | 3.16x | 3.16x | 3.16x |
| i8_mm_d/u16_mm_ft: persistent incl. scratch | 0.55x | 0.55x | 0.55x |
| i8_mm_d/u16_mm_ft: peak total per request | 1.10x | 1.10x | 1.10x |
| i8_mm_mm/u16_mm_mm: weights only | 3.97x | 3.97x | 3.97x |
| i8_mm_mm/u16_mm_mm: weights + KV (no activations, no scratch) | 3.16x | 3.16x | 3.16x |
| i8_mm_mm/u16_mm_mm: persistent incl. scratch | 1.37x | 1.37x | 1.37x |
| i8_mm_mm/u16_mm_mm: peak total per request | 1.10x | 1.10x | 1.10x |

| config | max abs err vs f64 ref (all 1280 rows), runs 1 / 2 / 3 | prefill rows | decode rows | cos (min) | repeat identical |
|---|---|---|---|---|---|
| u16_mm_ft | 1.02e-06, 9.89e-07, 8.87e-07 | 1.02e-06, 9.89e-07, 8.87e-07 | 7.99e-07, 7.36e-07, 6.85e-07 | 1.000000000000 | True |
| u16_mm_mm | 1.02e-06, 9.89e-07, 8.87e-07 | 1.02e-06, 9.89e-07, 8.87e-07 | 7.99e-07, 7.36e-07, 6.85e-07 | 1.000000000000 | True |
| i8_mm_d | 4.44e-06, 4.39e-06, 3.64e-06 | 4.44e-06, 4.39e-06, 3.64e-06 | 3.17e-06, 3.55e-06, 3.20e-06 | 1.000000000000 | True |
| i8_mm_mm | 4.44e-06, 4.39e-06, 3.64e-06 | 4.44e-06, 4.39e-06, 3.64e-06 | 3.17e-06, 3.55e-06, 3.20e-06 | 1.000000000000 | True |

Format gap (not kernel error): u16 output vs int8 output max abs 4.719, 4.694, 4.651; cos 0.8039, 0.8039, 0.8040 (f64 ternary ref vs f64 int8 ref: 4.719, 4.694, 4.651).

## Verdict

**not-viable.** The decode share does not save u16; it decides the result against it. Over a whole request (1024-token prefill + 256 decode steps), the fastest u16 path (u16dmm_gd2 prefill + u16ft_st decode) takes 3.54–3.73 s against 2.22–2.85 s for the fastest int8 path (i8dmm_gd2 + i8d_gd2): best u16 / best int8 = 1.274x, 1.678x and 1.422x in runs 1, 2 and 3. With the same kernel family on both phases (u16dmm vs i8dmm), the ratio is 1.145–1.219x. Prefill alone is at parity within this box's noise (0.83–1.45x, round spread 0.31–1.93x; the 14:45 note measured 1.03–1.04x for the weight sites alone, and here attention adds ~105–470 ms of shared noisy work). Decode is 78–94% of the request, and at B 1 the u16 decode step is slower: 10.7–12.3 ms (u16ft) vs 7.2–8.0 ms (i8d), i.e. 1.33–1.82x, or 1.15–1.21x for u16dmm vs i8dmm. So the 3.98x smaller weight stream does not turn into decode speed in numpy: each step still expands every trit to an int8 → f32 tile before the dot, and the take + cast cost more than the int8 cast saves in bandwidth. The request ratio follows the decode ratio.

Memory, honestly framed. Weights alone are 17.51 vs 69.56 MB (3.97x incl. the LUT). That is already known and not counted as a new win. Weights + the f32 KV cache at 1280 tokens is 24.06 vs 76.11 MB (3.16x), but that weights + KV total-bytes framing is the one the 11-18 / 11-19 notes already reported viable, so it is not new either. The measured end-to-end figure is the per-request peak (weights + tracemalloc peak of KV, activations, attention scores and kernel scratch): 391.95 vs 429.84 MB = **1.10x**, well below 1.5x. The B 1024 prefill transients (~360–374 MB: five (4, 1024, 1024) f32 score blocks, the 1024 × 13,824 gu output, the residual stream and the B 1024-sized scratch) dwarf the 52 MB weight saving. Persistent bytes incl. kernel scratch are 0.55x for the best pair (u16ft's per-worker scratch is sized for RMAX rows, 231.8 MB, a bench artifact) and 1.37x for the matched mm pair. So no total-resident framing reaches 1.5x here. Error is fine: u16 <= 1.02e-6 and int8 <= 4.44e-6 vs their float64 causal references over all 1280 rows (prefill and decode rows separately listed), cos 1.0, repeated requests bit-identical. (u16 vs int8 outputs differ by up to 4.7, cos 0.80. That is the two formats being different weight sets, exactly as their f64 references differ, not kernel error.)

## Pair files this wave

No Trit Pack / Handshake / Quant Chief pair report for the 2026-11-28 18:55 wave reached this lane, and no Chief-named item was found (pairs idle), so this fire took the chained question from the 14:45 note. This note only adds one new file under junior_osai/vault/findings/; HEAD at clone and the last-6-hours check are in the push commit message.

## Next question

Two things stop an end-to-end ternary win: B 1 decode speed (u16 1.33–1.82x slower per step) and peak memory set by prefill activations (1.10x). The memory side is the one that can plausibly reach 1.5x. Next, chunked prefill on the same request: 1024 tokens as 4 × 256 (or 8 × 128) causal chunks, with attention per chunk against the growing KV cache and scratch sized to the chunk. Measure the tracemalloc peak total bytes per request (weights + KV + activations + scratch) and the request time, u16 vs int8. Does the peak-total ratio int8 / u16 reach >= 1.5x once the transients shrink below ~85 MB, and what does chunking cost in prefill time (B 256 was 1.07–1.13x in the 10:55 note)?

## Script (v16s.py)

```python
#!/usr/bin/env python3
"""V16S: END-TO-END request on the W 8 pool, full bitnetd layer WITH causal GQA attention + KV cache (no RoPE): one 1024-token prompt
(prefill in one B 1024 weight pass) then 256 decode steps at B 1, total layer-ms per request and resident bytes, u16 path vs int8 path,
18:5x MT 11/28. Base: /workspace/bench1855_1128/v16r.py (copy of bench1445_1128/v16r.py) exec'd without main(): same weights, P16 8-trit
uint16 pack with exact trit round-trip asserts, gd2 schedule, u16dmm (take per gd2 chunk -> int8 -> f32 -> x @ tile.T) and i8dmm kernels.
New here: layer_kv() = rms -> qkv -> append k, v to an f32 KV cache (1280 x 5 x 128 each) -> causal softmax(q k^T / sqrt(128)) v per kv head
(prefill: the 5 kv heads in parallel on the same W 8 pool; decode: one vectorized step) -> o -> rms -> gu -> silu*u -> down.
Attention, rms, silu and KV are identical code for both paths; only the four weight sites differ.
Request configs (prefill kernel + decode kernel):
  u16_mm_ft  : u16dmm_gd2 prefill + u16ft_st decode (11-27 B<=2 best u16: fused take per worker range, per-b np.dot)
  u16_mm_mm  : u16dmm_gd2 prefill + u16dmm_gd2 decode
  i8_mm_d    : i8dmm_gd2 prefill + i8d_gd2 decode (per-row np.dot, T 128; the 11-26/11-27 B1 int8 control)
  i8_mm_mm   : i8dmm_gd2 prefill + i8dmm_gd2 decode
Decode inputs are fixed random rows (single layer, no LM head), so the request = causal pass over 1280 rows; reference = float64 one-shot
causal pass over all 1280 rows with the decoded trits (u16) or F8 Q (int8) times g.
Usage: OPENBLAS_NUM_THREADS=1 XSEED=s python3 v16s.py out.json"""
import json, os, sys, gc, tracemalloc
import numpy as np
_S = open("/workspace/bench1855_1128/v16r.py").read(); _S = _S[:_S.rstrip().rfind("main()")]
_argv = sys.argv; exec(compile(_S, "v16r.py", "exec")); sys.argv = _argv
P_LEN, N_DEC = 1024, 256; NT = P_LEN + N_DEC; KVD = KVH * HD; G_ = QH // KVH; SC = 1.0 / np.sqrt(HD)
ROUNDS = 5
RQ = {"u16_mm_ft": (("u16dmm", 128, "gd2"), ("u16ft", 8, "st")), "u16_mm_mm": (("u16dmm", 128, "gd2"), ("u16dmm", 128, "gd2")),
      "i8_mm_d": (("8dmm", 128, "gd2"), ("8d", 128, "gd2")), "i8_mm_mm": (("8dmm", 128, "gd2"), ("8dmm", 128, "gd2"))}
UQ = ["u16_mm_ft", "u16_mm_mm"]; IQ = ["i8_mm_d", "i8_mm_mm"]
def att_head(q, Kc, Vc, h, p0, n):   # q (n, QH, HD) rows at positions p0..p0+n-1; causal over Kc[:p0+n]
    L = p0 + n; qh = np.ascontiguousarray(q[:, h * G_:(h + 1) * G_, :].transpose(1, 0, 2))   # (G, n, HD)
    s = np.matmul(qh, Kc[:L, h, :].T) * SC                                                    # (G, n, L)
    if n > 1: s += np.where(np.arange(L)[None, :] > (p0 + np.arange(n))[:, None], -np.inf, 0.0).astype(np.float32)
    s -= s.max(-1, keepdims=True); np.exp(s, out=s); s /= s.sum(-1, keepdims=True)
    return np.matmul(s, Vc[:L, h, :]).transpose(1, 0, 2)                                       # (n, G, HD)
def layer_kv(x, cfg, Kc, Vc, p0, tm):
    kind, T, mode = cfg; f = lambda k, a: mm(k, a, kind, T, mode, [])
    t0 = pc(); h1 = rms(x); q, kk, v = f("qkv", h1); tm["lin"] += pc() - t0; t0 = pc(); n = x.shape[0]
    Kc[p0:p0+n] = kk.reshape(n, KVH, HD); Vc[p0:p0+n] = v.reshape(n, KVH, HD); q = q.reshape(n, QH, HD)
    if n > 1:
        fs = [par.pool(W).submit(att_head, q, Kc, Vc, h, p0, n) for h in range(KVH)]; att = np.concatenate([fu.result() for fu in fs], axis=1).reshape(n, D)
    else:
        L = p0 + 1; s = np.einsum("hgd,lhd->hgl", q.reshape(KVH, G_, HD), Kc[:L]) * SC
        s -= s.max(-1, keepdims=True); np.exp(s, out=s); s /= s.sum(-1, keepdims=True); att = np.einsum("hgl,lhd->hgd", s, Vc[:L]).reshape(1, D)
    att = att.astype(np.float32); tm["att"] += pc() - t0; t0 = pc()
    o = f("o", att)[0]; x2 = x + o; h2 = rms(x2); g, u = f("gu", h2); z = (silu(g) * u).astype(np.float32)
    y = x2 + f("down", z)[0]; tm["lin"] += pc() - t0; return y
def request(xs, rq, keep=False):
    pf, dc = RQ[rq]; Kc = np.zeros((NT, KVH, HD), np.float32); Vc = np.zeros((NT, KVH, HD), np.float32)
    tp = dict(lin=0.0, att=0.0); td = dict(lin=0.0, att=0.0); steps = []
    t0 = pc(); yp = layer_kv(xs[:P_LEN], pf, Kc, Vc, 0, tp); t_pf = pc() - t0; ys = [yp] if keep else None
    t1 = pc()
    for j in range(N_DEC):
        ts = pc(); yd = layer_kv(xs[P_LEN + j:P_LEN + j + 1], dc, Kc, Vc, P_LEN + j, td); steps.append(pc() - ts)
        if keep: ys.append(yd)
    t_dc = pc() - t1
    r = dict(pf=t_pf * 1e3, dc=t_dc * 1e3, tot=(t_pf + t_dc) * 1e3, pf_att=tp["att"] * 1e3, pf_lin=tp["lin"] * 1e3, dc_att=td["att"] * 1e3, dc_lin=td["lin"] * 1e3,
             step_med=float(np.median(steps)) * 1e3, kv_bytes=Kc.nbytes + Vc.nbytes)
    return (r, np.concatenate(ys, 0)) if keep else r
def ref_kv(x, bits):
    x = x.astype(np.float64); r = lambda a: a / np.sqrt(np.mean(a ** 2, axis=-1, keepdims=True) + 1e-6); sg = lambda a: a / (1 + np.exp(-a))
    m_ = lambda a, k: a @ wq64(k, bits).T; n = x.shape[0]
    qkv = m_(r(x), "qkv"); q = qkv[:, :D].reshape(n, KVH, G_, HD); k = qkv[:, D:D + KVD].reshape(n, KVH, HD); v = qkv[:, D + KVD:].reshape(n, KVH, HD)
    s = np.einsum("ihgd,jhd->hgij", q, k) / np.sqrt(HD); s += np.where(np.arange(n)[None, :] > np.arange(n)[:, None], -np.inf, 0.0)
    s -= s.max(-1, keepdims=True); s = np.exp(s); s /= s.sum(-1, keepdims=True); att = np.einsum("hgij,jhd->ihgd", s, v).reshape(n, D)
    x2 = x + m_(att, "o"); gu = m_(r(x2), "gu"); z = sg(gu[:, :F]) * gu[:, F:]; return x2 + m_(z, "down")
def main():
    seed = int(os.environ.get("XSEED", "1")); res = dict(xseed=seed, numpy=np.__version__, cpus=os.cpu_count(), W=W, load=os.getloadavg(), time={}, err={}, mem={})
    W8 = sum(par.F8[k]["Q"].nbytes + par.F8[k]["g"].nbytes for k in SITES); W16 = sum(P16[k]["PR"].nbytes + P16[k]["g"].nbytes for k in SITES)
    xs = np.random.default_rng(seed * 100 + 7).standard_normal((NT, D)).astype(np.float32)
    REFS = {b: ref_kv(xs, b) for b in (2, 8)}; names = list(RQ)
    for c in names:   # error + instrumented-free determinism
        r0, y0 = request(xs, c, keep=True); r1, y1 = request(xs, c, keep=True); rf = REFS[8 if c.startswith("i8") else 2]
        res["err"][c] = dict(mab=float(np.abs(y0 - rf).max()), mab_prefill=float(np.abs(y0[:P_LEN] - rf[:P_LEN]).max()), mab_decode=float(np.abs(y0[P_LEN:] - rf[P_LEN:]).max()),
                             cos=cos(y0, rf), identical=bool(np.array_equal(y0, y1)))
        print("err", c, res["err"][c], flush=True)
    yu = request(xs, "u16_mm_ft", keep=True)[1]; yi = request(xs, "i8_mm_d", keep=True)[1]
    res["err"]["u16_vs_i8_out"] = dict(mab=float(np.abs(yu - yi).max()), cos=cos(yu, yi), ref_t_vs_ref_i8_mab=float(np.abs(REFS[2] - REFS[8]).max()))
    for c in names:   # memory: transient peak per request (KV + activations + this config's scratch), traced by tracemalloc
        _s.clear(); gc.collect(); tracemalloc.start(); request(xs, c); cur, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
        scrb = sum(a.nbytes for a in _s.values()); wb = W16 + LUT16U.nbytes if c.startswith("u16") else W8; kvb = 2 * NT * KVD * 4
        res["mem"][c] = dict(weights=wb, kv=kvb, scratch=scrb, peak_transient=peak, persistent=wb + kvb + scrb, peak_total=wb + peak)
        print("mem", c, res["mem"][c], flush=True)
    for c in names: request(xs, c)
    rm = {c: [] for c in names}
    for rd in range(ROUNDS):
        for c in names[rd % len(names):] + names[:rd % len(names)]: rm[c].append(request(xs, c))
    o = {}
    for c in names:
        o[c] = {k: dict(med=float(np.median([r[k] for r in rm[c]])), lo=min(r[k] for r in rm[c]), hi=max(r[k] for r in rm[c])) for k in rm[c][0] if k != "kv_bytes"}
        print(c, " ".join(f"{k} {v['med']:.1f}[{v['lo']:.1f}-{v['hi']:.1f}]" for k, v in o[c].items()), flush=True)
    bu = min(UQ, key=lambda c: o[c]["tot"]["med"]); bi = min(IQ, key=lambda c: o[c]["tot"]["med"]); rat = {}
    def pr_(a, b, key):
        for part in ("tot", "pf", "dc"):
            v = [p[part] / q[part] for p, q in zip(rm[a], rm[b])]; rat[f"{key}:{part}"] = dict(r=o[a][part]["med"] / o[b][part]["med"], lo=min(v), hi=max(v), a=a, b=b)
    pr_("u16_mm_ft", "i8_mm_d", "u16ft/i8d"); pr_("u16_mm_mm", "i8_mm_mm", "u16mm/i8mm"); pr_(bu, bi, "best_u16/best_i8")
    for k, v in rat.items(): print(f"ratio {k:24s} {v['r']:.3f}x [{v['lo']:.3f}-{v['hi']:.3f}] ({v['a']}/{v['b']})", flush=True)
    res["time"] = dict(cfg=o, ratios=rat, rounds={c: rm[c] for c in names})
    res["bytes"] = dict(u16=W16, int8=W8, lut=LUT16U.nbytes, kv=2 * NT * KVD * 4)
    json.dump(res, open(sys.argv[1], "w"), indent=1)
main()
```

close: f184d2ef4584d96f
