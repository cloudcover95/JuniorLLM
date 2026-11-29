---
local: true
date: 2026-11-29
wave: "2026-11-29 10:40 fire (fired 10:40 MT, ran ~10:41–11:15 MT; no Trit Pack / Handshake / Quant Chief pair report for this wave reached this lane; Quant Chief has named no eligible item: builders idle, ROADMAP.md / BETA_TO_OS.md exhausted)"
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: "viable on memory, not on speed (same chunked request as 05:55: 1024-token prefill against the growing f32 KV + 256 B 1 decode steps, W 8 pool, full bitnetd layer). With 64-row sub-ranges and the u16 take written straight into the f32 arena (8-trit LUT stored as 6561 x 8 f32, np.take mode clip), peak total int8 / u16 is 1.691x at C 128 (126.93 vs 75.05 MB) and 1.888x at C 64 (median of 2 runs, worst 1.879x; 109.76 vs 57.88 MB). The best-time pair (i8d / u16ft) gets the same 1.691x / 1.896x. Memory is nearly deterministic: the C 128 SR 64 numbers are identical in both runs. Keeping the uint64 take buffer at SR 64 gives 1.618x (C 128) / 1.784x (C 64). Speed: the request is still slower on u16, 1.14x (C 128) / 1.15x (C 64) for matched mm (was 1.30x at SR 128) and 1.32x / 1.35x for the best-time pair; C 64 prefill is 1.27x slower than C 128 for both formats. Taking straight into f32 makes the u16dmm decode step 0.78x of the uint64 SR 128 kernel. Error unchanged: u16 <= 1.02e-6, int8 <= 4.44e-6 vs float64, cos 1.0, all outputs bit-identical to the C 128 SR 128 output of the same format)"
tags: [osai, vault, findings, ternary, i2sd, bitnetd, end-to-end, request, chunked-prefill, prefill, decode, kv-cache, attention, gqa, thread-pool, gd2, uint16, eight-trit-pack, base-3, lut, take-into-f32, tracemalloc, peak-memory, kernel-scratch, scratch-arena, sub-range, int8-control, int8, numpy, viable]
---

# 64-row sub-ranges + u16 take straight into f32 + C 64 chunks: peak total int8 / u16 reaches 1.69x (C 128) and 1.89x (C 64). Viable on memory; the request is still 1.14–1.35x slower

The 05:55 note ([[2026-11-29_0555_shrunk-kernel-scratch-128-row-subranges-one-per-worker-arena-c128-chunked-request-peak-total-int8-over-u16-1p47x-short-of-1p5x-u16ft-sr256-1p07x-decode-cost-0p97x-sr128-1p18x]]) cut every kernel's staging to 128-row sub-ranges in one per-worker arena and got int8 / u16 peak total to 1.466x on the C 128 request (141.35 vs 96.39 MB), just under 1.5x. The gap was the u16 uint64 take buffer (7.1 MB) plus a 128-row f32 arena. Its next question: cut every kernel to 64-row sub-ranges, try u16 without a separate take buffer, and try C 64 chunks to shrink the ~43 MB of shared prefill activations. Does int8 / u16 cross 1.5x (est. ~1.6x at SR 64), and what do the extra loop iterations cost? No earlier note ran SR 64, a take straight into f32, or C 64, so this is not a repeat.

## Question

On the same request (same weights, gd2 chunk lists, attention, KV and layer code as 05:55): (1) peak total bytes (weights incl. LUT + tracemalloc peak) int8 / u16 for the matched mm pair and the best-time pair at SR 64, with and without the u16 uint64 take buffer, at C 128 and C 64. Is it >= 1.5x? (2) prefill time, decode step time and request time for SR 64 vs SR 128, take-into-f32 vs uint64 take, C 64 vs C 128, and u16 vs int8.

## Method

- Box: 8 CPUs, numpy 2.5.4, OPENBLAS_NUM_THREADS=1, W 8 thread pool, nothing bound, no network, python3 + numpy only, no installs, no model download. Shared box; ratios are taken within a run.
- Script v16v.py (below) exec's /workspace/bench1040_1129/v16u.py without its main(). v16u.py is the 05:55 script, and it exec's v16t.py -> v16s.py (05:55 copies; only their exec paths changed) -> /workspace/bench1855_1128/v16r.py ... So weights (seeded synthetic ternary, D 2560, F 6912, 20 q / 5 kv heads × 128), the P16 8-trit uint16 pack with exact trit round-trip asserts, gd2 chunk lists (kind "8d"), layer_kv() and ref_kv() are unchanged. The 8-trit LUT has 3^8 = 6561 codes. LUT16U is 6561 × uint64 (52,488 B). LUT16F holds the same bytes as 6561 × 8 f32 (209,952 B), asserted to round-trip to LUT16U, and is counted with the u16 weights.
- Kernels (same math and chunk lists; staging in one per-worker arena of SR rows that the prefill and decode kernels share):
  - u16dmmS{SR}: the 05:55 u16dmmS, i.e. np.take(LUT16U) into a uint64 buffer -> int8 view -> f32 -> x @ s.T.
  - u16dmmC{SR} (mem-only): the same with np.take(mode="clip"). numpy's default mode="raise" buffers the take output, a transient copy the size of the take buffer.
  - u16dmmF{SR} and u16ftF{SR}: no uint64 buffer. np.take(LUT16F, rows, axis=0, mode="clip", out=f32 arena viewed as (m, q, 8)), then x @ s.T (dmm) or per-b np.dot (ft). Indices are uint16 < 6561, so clip never changes them. numpy still makes a transient intp copy of the index block (m × q × 8 B).
  - i8dmmS{SR} and i8dS{SR}: int8 Q -> f32 SR-row tile -> matmul or per-b np.dot.
  - The tmp output tile is keyed by (C, SR).
- Timed configs (11): C 128: i8_mm_mm_S128, u16_mm_mm_S128 (05:55 repeat), i8_mm_mm_S64, u16_mm_mm_S64, u16_mm_mm_F64, u16_mm_ft_F64, i8_mm_d_S64. C 64: i8_mm_mm_S64_C64, u16_mm_mm_F64_C64, u16_mm_ft_F64_C64, i8_mm_d_S64_C64. Mem-only (8; error-checked, not timed): u16_mm_mm_C128, u16_mm_mm_C64, u16_mm_mm_F128, u16_mm_ft_F128, i8_mm_d_S128, u16_mm_mm_S64_C64, i8_mm_mm_S128_C64, u16_mm_mm_F128_C64.
- Error: every config is run twice vs the float64 causal references over all 1280 rows. Checks: bit-identity of repeats, and diff vs the same format's C 128 SR 128 output.
- Memory pass: per config, both scratch dicts are cleared, then tracemalloc runs over the whole request, with the peak reset between prefill and decode. peak_total = weights (+ LUT) + max phase peak.
- Timing: one warm request per timed config, then 3 rounds of all 11 in rotated order. Runs: XSEED 1 and 2 (~13 and ~10 min on this box). Run 3 was dropped to stay within the ~40 min budget. Memory numbers are identical across runs except two C 64 / mixed-SR pairs that differ by <= 2.5%.
- Command: `cd /workspace/bench1040_1129; for s in 1 2; do OPENBLAS_NUM_THREADS=1 XSEED=$s python3 v16v.py run$s.json > run$s.txt 2> run$s.err; done; python3 agg.py`

## Results

Runs: 2 (XSEED 1, 2), 8 CPUs, numpy 2.5.4, W 8, ROUNDS 3 per run, rotated order; load at start: 2.21; 1.88.

### Peak total bytes per request (weights incl. LUT + tracemalloc peak; scratch dicts cleared first; run 1 / run 2 identical unless shown, MB)

| config | timed | weights | kernel scratch | prefill peak | decode peak | peak total | peak phase |
|---|---|---|---|---|---|---|---|
| i8_mm_mm_S128 | yes | 69.56 | 28.84 | 71.79 | 35.82 | **141.35** | prefill |
| u16_mm_mm_S128 | yes | 17.51 | 35.91 | 78.88 | 56.17 | **96.39** | prefill |
| i8_mm_mm_S64 | yes | 69.56 | 14.42 | 57.37 | 21.41 | **126.93** | prefill |
| u16_mm_mm_S64 | yes | 17.51 | 17.96 | 60.92 | 32.02 | **78.44** | prefill |
| u16_mm_mm_F64 | yes | 17.67 | 14.42 | 57.38 | 24.94 | **75.05** | prefill |
| u16_mm_ft_F64 | yes | 17.67 | 14.42 | 57.38 | 24.94 | **75.05** | prefill |
| i8_mm_d_S64 | yes | 69.56 | 14.42 | 57.37 | 21.41 | **126.93** | prefill |
| i8_mm_mm_S64_C64 | yes | 69.56 | 14.29 | 40.20 / 39.22 | 21.28 | **109.76 / 108.78** | prefill |
| u16_mm_mm_F64_C64 | yes | 17.67 | 14.29 | 40.21 | 24.81 | **57.88** | prefill |
| u16_mm_ft_F64_C64 | yes | 17.67 | 14.29 | 40.21 | 24.81 | **57.88** | prefill |
| i8_mm_d_S64_C64 | yes | 69.56 | 14.29 | 40.20 | 21.28 | **109.76** | prefill |
| u16_mm_mm_C128 | mem-only | 17.51 | 35.91 | 78.88 | 49.54 | **96.39** | prefill |
| u16_mm_mm_C64 | mem-only | 17.51 | 17.96 | 60.92 | 28.48 | **78.44** | prefill |
| u16_mm_mm_F128 | mem-only | 17.67 | 28.84 | 71.80 | 42.46 | **89.47** | prefill |
| u16_mm_ft_F128 | mem-only | 17.67 | 28.84 | 71.80 | 42.90 | **89.47** | prefill |
| i8_mm_d_S128 | mem-only | 69.56 | 28.84 | 71.79 / 68.32 | 35.82 | **141.35 / 137.87** | prefill |
| u16_mm_mm_S64_C64 | mem-only | 17.51 | 17.83 | 43.75 | 31.89 | **61.26** | prefill |
| i8_mm_mm_S128_C64 | mem-only | 69.56 | 28.57 | 54.49 | 35.56 | **124.05** | prefill |
| u16_mm_mm_F128_C64 | mem-only | 17.67 | 28.57 | 54.50 | 42.19 | **72.17** | prefill |

### Peak total ratio int8 / u16 (higher = ternary uses less)

| pair | int8 / u16 MB | run 1 / run 2 | median | worst |
|---|---|---|---|---|
| C128 matched mm SR128 (05:55 repeat): i8_mm_mm_S128 / u16_mm_mm_S128 | 141.35 / 96.39 | 1.466x / 1.466x | 1.466x | 1.466x |
| C128 matched mm SR64, u16 uint64 take: i8_mm_mm_S64 / u16_mm_mm_S64 | 126.93 / 78.44 | 1.618x / 1.618x | 1.618x | 1.618x |
| C128 matched mm SR128, u16 take mode clip: i8_mm_mm_S128 / u16_mm_mm_C128 | 141.35 / 96.39 | 1.466x / 1.466x | 1.466x | 1.466x |
| C128 matched mm SR128, u16 take into f32: i8_mm_mm_S128 / u16_mm_mm_F128 | 141.35 / 89.47 | 1.580x / 1.580x | 1.580x | 1.580x |
| C128 matched mm SR64, u16 take into f32: i8_mm_mm_S64 / u16_mm_mm_F64 | 126.93 / 75.05 | 1.691x / 1.691x | 1.691x | 1.691x |
| C128 best-time SR64 (i8d / u16ft into f32): i8_mm_d_S64 / u16_mm_ft_F64 | 126.93 / 75.05 | 1.691x / 1.691x | 1.691x | 1.691x |
| C128 best-time SR128 (i8d / u16ft into f32): i8_mm_d_S128 / u16_mm_ft_F128 | 141.35 / 89.47 | 1.580x / 1.541x | 1.560x | 1.541x |
| C64 matched mm SR64, u16 take into f32: i8_mm_mm_S64_C64 / u16_mm_mm_F64_C64 | 109.76 / 57.88 | 1.896x / 1.879x | 1.888x | 1.879x |
| C64 matched mm SR64, u16 uint64 take: i8_mm_mm_S64_C64 / u16_mm_mm_S64_C64 | 109.76 / 61.26 | 1.792x / 1.776x | 1.784x | 1.776x |
| C64 best-time SR64 (i8d / u16ft into f32): i8_mm_d_S64_C64 / u16_mm_ft_F64_C64 | 109.76 / 57.88 | 1.896x / 1.896x | 1.896x | 1.896x |
| C64 matched mm SR128, u16 take into f32: i8_mm_mm_S128_C64 / u16_mm_mm_F128_C64 | 124.05 / 72.17 | 1.719x / 1.719x | 1.719x | 1.719x |

### Time per request (median of 3 rounds per run; run 1 / run 2, ms)

| config | prefill | decode (256 steps) | decode step median | request total |
|---|---|---|---|---|
| i8_mm_mm_S128 | 315 / 295 | 4516 / 4658 | 17.30 / 18.17 | 4831 / 4941 |
| u16_mm_mm_S128 | 329 / 328 | 6021 / 6036 | 23.18 / 23.29 | 6361 / 6364 |
| i8_mm_mm_S64 | 280 / 300 | 4105 / 4158 | 15.80 / 15.85 | 4385 / 4458 |
| u16_mm_mm_S64 | 334 / 373 | 6359 / 6052 | 24.79 / 22.98 | 6693 / 6425 |
| u16_mm_mm_F64 | 315 / 334 | 4915 / 4530 | 18.90 / 17.33 | 5230 / 4869 |
| u16_mm_ft_F64 | 300 / 315 | 3435 / 3417 | 13.18 / 13.18 | 3735 / 3732 |
| i8_mm_d_S64 | 298 / 300 | 2502 / 2568 | 9.59 / 9.83 | 2831 / 2843 |
| i8_mm_mm_S64_C64 | 346 / 392 | 4005 / 4218 | 15.47 / 16.18 | 4351 / 4572 |
| u16_mm_mm_F64_C64 | 402 / 422 | 4739 / 4725 | 18.20 / 18.04 | 5140 / 5146 |
| u16_mm_ft_F64_C64 | 398 / 410 | 3367 / 3574 | 12.97 / 13.58 | 3805 / 3983 |
| i8_mm_d_S64_C64 | 346 / 364 | 2467 / 2603 | 9.54 / 10.10 | 2806 / 2966 |

### Time ratios (per run, from medians; > 1 = first is slower)

| ratio | run 1 / run 2 | median |
|---|---|---|
| prefill, i8dmm SR64 / SR128 (C128) | 0.890x / 1.017x | 0.954x |
| prefill, u16dmm SR64 / SR128 (C128, uint64 take) | 1.015x / 1.136x | 1.076x |
| prefill, u16dmm into-f32 SR64 / uint64 SR128 (C128) | 0.958x / 1.019x | 0.989x |
| decode step, i8dmm SR64 / SR128 | 0.913x / 0.872x | 0.893x |
| decode step, u16dmm SR64 / SR128 (uint64 take) | 1.069x / 0.987x | 1.028x |
| decode step, u16dmm into-f32 SR64 / uint64 SR128 | 0.815x / 0.744x | 0.780x |
| prefill, C64 / C128 (i8dmm SR64) | 1.234x / 1.306x | 1.270x |
| prefill, C64 / C128 (u16dmm into-f32 SR64) | 1.274x / 1.262x | 1.268x |
| request u16 / int8, matched mm SR128 C128 (05:55 repeat) | 1.317x / 1.288x | 1.302x |
| request u16 / int8, matched mm SR64 into-f32 C128 | 1.193x / 1.092x | 1.143x |
| request u16 / int8, matched mm SR64 into-f32 C64 | 1.181x / 1.126x | 1.154x |
| request u16 / int8, best-time SR64 C128 | 1.319x / 1.313x | 1.316x |
| request u16 / int8, best-time SR64 C64 | 1.356x / 1.343x | 1.349x |
| decode step u16 / int8, best-time SR64 C128 | 1.374x / 1.341x | 1.357x |
| decode step u16 / int8, best-time SR64 C64 | 1.359x / 1.344x | 1.352x |
| decode step u16 / int8, matched mm SR64 into-f32 C128 | 1.196x / 1.094x | 1.145x |

Error vs float64 causal reference over all 1280 rows (every config incl. mem-only, every run): u16 max abs 1.02e-06, int8 max abs 4.44e-06, min cos 1.000000000000, repeat-identical True. Max abs diff of any config's output vs its format's C128 SR128 output: 0.
## Verdict

**viable on memory (median 1.691x at C 128, 1.888x at C 64; worst 1.691x / 1.879x, so both clear 1.5x). Not viable on speed: u16 is still 1.14–1.35x slower per request.** The 05:55 estimate (~1.6x at SR 64) was right for the uint64-take kernel: u16_mm_mm_S64 gives 1.618x (126.93 vs 78.44 MB). Taking straight into the f32 arena removes the uint64 buffer. The LUT grows from 52 KB to 210 KB, and the per-worker arena is then the same size for both formats (14.42 MB total at SR 64). That brings u16 to 75.05 MB and int8 / u16 to **1.691x**, for both the matched mm pair and the best-time pair (i8_mm_d_S64 / u16_mm_ft_F64). Take-into-f32 alone, at SR 128, already gives 1.580x (89.47 MB). numpy's raise-mode output buffer turned out not to sit at the peak: mode clip at SR 128 leaves peak total at 96.39 MB and only lowers the decode-phase peak (56.17 -> 49.54 MB). C 64 chunks shrink the shared prefill activations (prefill peak 57.4 -> 40.2 MB for both formats). The peak is then u16 17.67 + 40.21 = **57.88 MB** vs int8 69.56 + 40.20 = 109.76 MB, which is **1.888x** (1.896x / 1.879x; run 2's int8 prefill peak was 1 MB lower). The weight saving (51.9 MB) is now 47% of the int8 peak at C 64 (41% at C 128). The u16 decode peak stays ~3.5 MB above int8 (24.9 vs 21.4 MB at SR 64), from numpy's intp copy of each index block. That does not set the peak, which comes from prefill. Prior framings (weights 3.97x, weights + KV 3.16x) are not counted.

Time (2 runs × 3 rounds; medians of per-run medians):
- SR 64 costs nothing for int8: prefill 0.95x, decode step 0.89x of SR 128.
- With the uint64 take, SR 64 costs u16 a little: prefill 1.08x, decode 1.03x.
- Take-into-f32 is faster than the uint64 take + int8->f32 cast. u16dmm decode step is 0.78x of the 05:55 kernel (17.3–18.9 vs 23.2 ms), and prefill 0.99x.
- So the matched mm request is u16 / int8 **1.14x** at C 128 (1.19 / 1.09x) and 1.15x at C 64, down from 1.30x at SR 128.
- The best-time pair is still decode-bound: u16ft-F64 vs i8d-S64 decode step 1.36x (13.2 vs 9.6–9.8 ms), request **1.32x** (C 128) / 1.35x (C 64).
- C 64 makes prefill 1.27x slower than C 128 for both formats (16 chunks instead of 8). That is +85–100 ms on a ~3–5 s request.

Error is unchanged: u16 <= 1.02e-6, int8 <= 4.44e-6 vs float64, cos 1.0, repeats bit-identical, and every config's output is bit-identical to its format's C 128 SR 128 output (max abs diff 0).

## Pair files this wave

No Trit Pack / Handshake / Quant Chief pair report for the 2026-11-29 10:40 wave reached this lane, and no Chief-named item was found (builders idle, ROADMAP.md / BETA_TO_OS.md exhausted), so this fire took the chained question from the 05:55 note. This note only adds one new file under junior_osai/vault/findings/. HEAD at clone and the 6-hour check are in the push commit message.

## Next question

Memory now clears 1.5x (1.69x at C 128, 1.89x at C 64); what is left is decode speed. The best-time u16 decode step (take 64 rows into f32, then GEMV) is still 1.36x slower than int8 i8d. Next, on the same C 128 SR 64 request: B 1 decode with an activation-side LUT (T-MAC style). Per token, build 81-entry partial sums for every 4-input group of x (in/4 × 81 f32, ~0.2–0.6 MB per site). Weights stay packed as 4-trit uint8 codes (or the uint16 pack split into two 4-trit halves), and each row is a gather-sum over its codes, with no f32 weight tile. Does the u16 / int8 decode step drop to <= 1.0x (and request <= 1.0x) while peak total stays >= 1.5x?

## Script (v16v.py)

```python
#!/usr/bin/env python3
"""V16V: 64-ROW sub-ranges, u16 take straight into f32, and C 64 chunks on the 05:55 chunked request (1024-token prefill as causal chunks
against the growing f32 KV cache + 256 B 1 decode steps, W 8 pool, full bitnetd layer, D 2560, F 6912, 20 q / 5 kv heads x 128), 10:4x MT 11/29.
Base: /workspace/bench1040_1129/v16u.py (byte copy of the 05:55 script) exec'd without main() -> v16t -> v16s -> v16r ...: same weights, P16
8-trit uint16 pack with exact trit round-trip asserts, gd2 schedule (kind "8d"), layer_kv(), the 05:55 shrunk kernels and request_m().
New kernels (same math, same chunk lists):
  u16dmmF / u16ftF : no uint64 take buffer: np.take(LUT16F, rows, axis=0, mode="clip", out=f32 arena) with LUT16F = LUT16U bytes as f32
                     (6561 x 8 f32 = 209,952 B, counted with the weights), then x @ s.T (dmm) or per-b np.dot (ft)
  05:55 S kernels at SR 64 (arena 64 rows; u16 keeps the uint64 take buffer, numpy default mode="raise")
  u16dmmC          : 05:55 u16dmmS but np.take(..., mode="clip") (mem-only: isolates numpy's raise-mode out buffer)
Per-config chunk size C (128 or 64); At tmp keyed by C.  Usage: OPENBLAS_NUM_THREADS=1 XSEED=s python3 v16v.py out.json"""
import json, os, sys, gc, tracemalloc
import numpy as np
_S = open("/workspace/bench1040_1129/v16u.py").read(); _S = _S[:_S.rstrip().rfind("main()")]
_argv = sys.argv; exec(compile(_S, "v16u.py", "exec")); sys.argv = _argv
LUT16F = np.ascontiguousarray(LUT16U.view(np.int8).reshape(-1, 8).astype(np.float32))
assert LUT16F.shape == (6561, 8) and np.array_equal(LUT16F.astype(np.int8).view(np.uint64).ravel(), LUT16U)
CC = dict(C=128)
def ascr(key, n, dt):
    if key not in _s: _s[key] = np.empty(n, dt)
    return _s[key]
def mk_udF(SR):
    def r(PR, x, y, r0, r1, T, w, i):
        q = PR.shape[1]; n = r1 - r0; B = x.shape[0]; R_ = AR["rows"]; assert q * 8 == i
        sb = ascr(("Af", w, R_), R_ * F, np.float32); tmp = ascr(("At", w, CC["C"], R_), CC["C"] * R_, np.float32)
        for a in range(0, n, SR):
            m = min(SR, n - a); s = sb[:m * i].reshape(m, i)
            np.take(LUT16F, PR[r0 + a:r0 + a + m], axis=0, out=s.reshape(m, q, 8), mode="clip")
            t = tmp[:B * m].reshape(B, m); np.matmul(x, s.T, out=t); y[:, r0 + a:r0 + a + m] = t
    return r
def mk_ftF(SR):
    def r(PR, x, y, r0, r1, T, w, i):
        q = PR.shape[1]; n = r1 - r0; R_ = AR["rows"]; assert q * 8 == i
        sb = ascr(("Af", w, R_), R_ * F, np.float32)
        for a in range(0, n, SR):
            m = min(SR, n - a); s = sb[:m * i].reshape(m, i)
            np.take(LUT16F, PR[r0 + a:r0 + a + m], axis=0, out=s.reshape(m, q, 8), mode="clip")
            for b in range(x.shape[0]): np.dot(s, x[b], out=y[b, r0 + a:r0 + a + m])
    return r
def mk_udS2(SR, mode):   # 05:55 u16dmmS with C-keyed tmp and selectable take mode
    def r(PR, x, y, r0, r1, T, w, i):
        q = PR.shape[1]; n = r1 - r0; B = x.shape[0]; R_ = AR["rows"]
        su = ascr(("Ak", w, R_), R_ * Q8, np.uint64); sb = ascr(("Af", w, R_), R_ * F, np.float32); tmp = ascr(("At", w, CC["C"], R_), CC["C"] * R_, np.float32)
        for a in range(0, n, SR):
            m = min(SR, n - a); u = su[:m * q].reshape(m, q); s = sb[:m * i].reshape(m, i)
            np.take(LUT16U, PR[r0 + a:r0 + a + m], out=u, mode=mode); np.copyto(s, u.view(np.int8).reshape(m, i), casting="unsafe")
            t = tmp[:B * m].reshape(B, m); np.matmul(x, s.T, out=t); y[:, r0 + a:r0 + a + m] = t
    return r
def mk_8mmS2(SR):
    def r(Q, x, y, r0, r1, T, w, i):
        B = x.shape[0]; R_ = AR["rows"]; sb = ascr(("Af", w, R_), R_ * F, np.float32); tmp = ascr(("At", w, CC["C"], R_), CC["C"] * R_, np.float32)
        for o0 in range(r0, r1, SR):
            m = min(SR, r1 - o0); s = sb[:m * i].reshape(m, i); np.copyto(s, Q[o0:o0 + m], casting="unsafe")
            t = tmp[:B * m].reshape(B, m); np.matmul(x, s.T, out=t); y[:, o0:o0 + m] = t
    return r
def mk_8dS2(SR):
    def r(Q, x, y, r0, r1, T, w, i):
        R_ = AR["rows"]; sb = ascr(("Af", w, R_), R_ * F, np.float32)
        for o0 in range(r0, r1, SR):
            m = min(SR, r1 - o0); s = sb[:m * i].reshape(m, i); np.copyto(s, Q[o0:o0 + m], casting="unsafe")
            for b in range(x.shape[0]): np.dot(s, x[b], out=y[b, o0:o0 + m])
    return r
for sr in (128, 64):
    KU[f"u16dmmS{sr}"] = (mk_udS2(sr, "raise"), "8d"); KU[f"u16dmmC{sr}"] = (mk_udS2(sr, "clip"), "8d"); KU[f"u16dmmF{sr}"] = (mk_udF(sr), "8d")
    KD[f"u16ftF{sr}"] = mk_ftF(sr); K8[f"8dmmS{sr}"] = mk_8mmS2(sr); K8[f"8dS{sr}"] = mk_8dS2(sr)
G = lambda k: (k, 128, "gd2"); FT = lambda k: (k, 8, "st")
CF = {}   # name -> (prefill cfg, decode cfg, C, arena rows, timed)
for C in (128, 64):
    c = "" if C == 128 else "_C64"
    for sr in (128, 64):
        CF[f"i8_mm_mm_S{sr}{c}"] = (G(f"8dmmS{sr}"), G(f"8dmmS{sr}"), C, sr, True)
        CF[f"i8_mm_d_S{sr}{c}"] = (G(f"8dmmS{sr}"), G(f"8dS{sr}"), C, sr, True)
        CF[f"u16_mm_mm_S{sr}{c}"] = (G(f"u16dmmS{sr}"), G(f"u16dmmS{sr}"), C, sr, True)
        CF[f"u16_mm_mm_C{sr}{c}"] = (G(f"u16dmmC{sr}"), G(f"u16dmmC{sr}"), C, sr, False)
        CF[f"u16_mm_mm_F{sr}{c}"] = (G(f"u16dmmF{sr}"), G(f"u16dmmF{sr}"), C, sr, True)
        CF[f"u16_mm_ft_F{sr}{c}"] = (G(f"u16dmmF{sr}"), FT(f"u16ftF{sr}"), C, sr, True)
TIMED = ["i8_mm_mm_S128", "u16_mm_mm_S128", "i8_mm_mm_S64", "u16_mm_mm_S64", "u16_mm_mm_F64", "u16_mm_ft_F64", "i8_mm_d_S64",
         "i8_mm_mm_S64_C64", "u16_mm_mm_F64_C64", "u16_mm_ft_F64_C64", "i8_mm_d_S64_C64"]
MEMONLY = ["u16_mm_mm_C128", "u16_mm_mm_C64", "u16_mm_mm_F128", "u16_mm_ft_F128", "i8_mm_d_S128", "u16_mm_mm_S64_C64", "i8_mm_mm_S128_C64", "u16_mm_mm_F128_C64"]
CFG = TIMED + MEMONLY
for k, v in CF.items(): RQ[k] = (v[0], v[1])
def setcfg(rq): pf, dc, C, rows, _ = CF[rq]; CC["C"] = C; AR["rows"] = rows; return C
def request_v(xs, rq, keep=False, mem=False):
    C = setcfg(rq); pf, dc = RQ[rq]; Kc = np.zeros((NT, KVH, HD), np.float32); Vc = np.zeros((NT, KVH, HD), np.float32)
    tp = dict(lin=0.0, att=0.0); td = dict(lin=0.0, att=0.0); ys = [] if keep else None; steps = []
    t0 = pc()
    for p0 in range(0, P_LEN, C):
        yp = layer_kv(xs[p0:p0 + C], pf, Kc, Vc, p0, tp)
        if keep: ys.append(yp)
        del yp
    t_pf = pc() - t0
    if mem: pk_pf = tracemalloc.get_traced_memory()[1]; tracemalloc.reset_peak()
    t1 = pc()
    for j in range(N_DEC):
        ts = pc(); yd = layer_kv(xs[P_LEN + j:P_LEN + j + 1], dc, Kc, Vc, P_LEN + j, td); steps.append(pc() - ts)
        if keep: ys.append(yd)
    t_dc = pc() - t1
    r = dict(pf=t_pf * 1e3, dc=t_dc * 1e3, tot=(t_pf + t_dc) * 1e3, step_med=float(np.median(steps)) * 1e3, pf_lin=tp["lin"] * 1e3, pf_att=tp["att"] * 1e3)
    if mem: r["pk_pf"] = pk_pf; r["pk_dc"] = tracemalloc.get_traced_memory()[1]
    return (r, np.concatenate(ys, 0)) if keep else r
def main():
    seed = int(os.environ.get("XSEED", "1")); res = dict(xseed=seed, numpy=np.__version__, cpus=os.cpu_count(), W=W, RMAX=RMAX, load=os.getloadavg(), err={}, mem={}, time={})
    W8 = sum(par.F8[k]["Q"].nbytes + par.F8[k]["g"].nbytes for k in SITES); W16 = sum(P16[k]["PR"].nbytes + P16[k]["g"].nbytes for k in SITES)
    xs = np.random.default_rng(seed * 100 + 7).standard_normal((NT, D)).astype(np.float32)
    REFS = {b: ref_kv(xs, b) for b in (2, 8)}; Y = {}
    for p in CFG:
        clear_scr(); r0, y0 = request_v(xs, p, keep=True); r1, y1 = request_v(xs, p, keep=True); rf = REFS[8 if p.startswith("i8") else 2]; Y[p] = y0
        res["err"][p] = dict(mab=float(np.abs(y0 - rf).max()), cos=cos(y0, rf), identical=bool(np.array_equal(y0, y1)))
        print("err", p, res["err"][p], flush=True)
    for fam, base in (("u16", "u16_mm_mm_S128"), ("i8", "i8_mm_mm_S128")):
        for p in CFG:
            if p.startswith(fam): res["err"][p]["vs_S128_mab"] = float(np.abs(Y[p] - Y[base]).max())
    del Y
    for p in CFG:
        clear_scr(); tracemalloc.start(); r = request_v(xs, p, mem=True); tracemalloc.stop()
        scrb = sum(a.nbytes for a in _s.values()) + par.live_scratch_bytes(); u = p.startswith("u16")
        wb = W16 + (LUT16F.nbytes if "_F" in p else LUT16U.nbytes) if u else W8; pk = max(r["pk_pf"], r["pk_dc"])
        res["mem"][p] = dict(weights=wb, kv=2 * NT * KVD * 4, scratch=scrb, pk_pf=r["pk_pf"], pk_dc=r["pk_dc"], peak_transient=pk, peak_total=wb + pk,
                             phase="prefill" if r["pk_pf"] >= r["pk_dc"] else "decode")
        print("mem", p, res["mem"][p], flush=True)
    clear_scr()
    for p in TIMED: request_v(xs, p)
    rm = {p: [] for p in TIMED}
    for rd in range(ROUNDS):
        for p in TIMED[rd % len(TIMED):] + TIMED[:rd % len(TIMED)]: rm[p].append(request_v(xs, p))
    o = {k: {f: dict(med=float(np.median([r[f] for r in v])), lo=min(r[f] for r in v), hi=max(r[f] for r in v)) for f in v[0]} for k, v in rm.items()}
    for k in TIMED: print(k, " ".join(f"{f} {v['med']:.2f}[{v['lo']:.2f}-{v['hi']:.2f}]" for f, v in o[k].items()), flush=True)
    res["time"] = dict(cfg=o, rounds=rm); res["bytes"] = dict(u16=W16, int8=W8, lut=LUT16U.nbytes, lutf=LUT16F.nbytes)
    json.dump(res, open(sys.argv[1], "w"), indent=1)
main()
```

close: ce5b4f713346d09a
