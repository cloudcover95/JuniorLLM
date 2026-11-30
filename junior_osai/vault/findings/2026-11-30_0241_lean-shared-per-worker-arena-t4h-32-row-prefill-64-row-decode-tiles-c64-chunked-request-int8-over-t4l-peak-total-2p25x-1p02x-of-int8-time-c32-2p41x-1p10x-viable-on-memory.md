---
local: true
date: 2026-11-30
wave: "2026-11-30 02:41 fire (fired 02:41 MT, ran ~02:42–03:25 MT; no Trit Pack / Handshake / Quant Chief pair report for this wave reached this lane; Quant Chief has named no eligible item: builders idle, ROADMAP.md / BETA_TO_OS.md exhausted)"
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: "viable on memory, at about int8 speed at C 64 (full chunked request: 1024-token prefill in C-token causal chunks + 256 B 1 decode steps, full bitnetd layer with GQA attention, W 8 pool). t4l keeps the 18:48 t4h weights (ONE uint8 4-trit code copy, 17.46 MB incl. LUT) and math, but replaces every per-tile temporary with ONE preallocated per-worker byte arena reused by both phases (intp index view + f32 view, np.copyto/np.add/np.take/np.sum with out=), 32-row prefill tiles and 64-row decode tiles. t4l_p32d64 at C 64: peak total int8 / t4l 2.248x (100.13 vs 44.55 MB, range 2.237–2.258x; t4h as-is 1.870x) at 1.015x of int8 request time (range 0.971–1.234x; t4h 0.923x). At C 32: 2.408x (95.28 vs 39.57 MB) but 1.097x of int8 time, because 32-row prefill tiles make prefill 1.85x of int8. The 64-row prefill variant with 16-row intp sub-blocks (t4l_p64s16d64) reaches 1.988x at C 64 at 1.000x time and 2.120x at C 32 at 1.187x. Decode transient falls from 32.16 MB (t4h) to 18.90 MB (below int8's 20.98 MB). No config gets both ≥2.0x and strictly ≤1.0x: the closest is t4l_p32d64_C64 (2.25x, +1.5% time). Error is the same as int8 (max abs 2.75e-6 vs float64, bit-identical repeats). Speed is not ≥1.5x better, so this is a memory-only verdict."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, end-to-end, request, chunked-prefill, prefill, decode, kv-cache, attention, gqa, t-mac, activation-lut, lut, four-trit-pack, base-3, uint8, scratch, arena, preallocated-buffers, out-param, tile-size, thread-pool, gil, tracemalloc, peak-memory, int8-control, int8, numpy, viable]
---

# A lean per-worker arena for t4h (32-row prefill / 64-row decode tiles, all out= buffers) takes the C 64 chunked request to 2.25x lower peak total than int8 at 1.02x of int8 time. C 32 reaches 2.41x but costs 1.10x time. Viable on memory

Previous note: [[2026-11-29_1848_tm4-decode-plus-4-trit-lut-expand-prefill-one-uint8-code-copy-c64-chunked-request-int8-over-t4h-peak-total-1p86x-request-0p94x-of-int8-time-c128-1p77x-0p96x-viable-on-memory]]. It found that one uint8 4-trit code copy (t4h: LUT-expand prefill + tm4 decode) gives the C 64 request 1.86x lower peak total than int8 at 0.94x of int8 time. The cost was t4h's decode transient (32.2 vs 21.0 MB) and prefill transient (36.07 MB). Its next question: cut the t4h decode and prefill scratch to reach ≥2.0x peak total while keeping request time ≤1.0x of int8, and test C 32 chunks. No earlier note ran reduced-scratch tm4/t4h or C 32 chunks, so this is not a repeat.

## Question

On the same request (1024-token prefill in C-token causal chunks + 256 B 1 decode steps, full bitnetd layer: q/k/v fused 3840x2560, o 2560x2560, gate/up fused 13824x2560, down 2560x6912, GQA attention 20 q / 5 kv heads x 128 over an f32 KV cache of 1280 positions), can the one-uint8-copy t4h path get to ≥2.0x lower peak total than int8 at ≤1.0x of int8 request time? The approach: remove its hidden per-tile allocations (intp cast of the uint8 codes inside np.take, the offset-added int64 index array, and the gathered f32 block) and shrink the per-worker scratch. Is C 32 better than C 64?

## Method

- Box: 8 CPUs, numpy 2.5.4, OPENBLAS_NUM_THREADS=1, ThreadPoolExecutor(8). Nothing is bound, there's no network, and it's python3 + numpy only with no installs or downloads. The box is shared (load 2.7–4.0 during runs), so ratios are taken within a run.
- Harness: rq5.py (below) is the 18:48 rq4.py with the same weights (seeded synthetic ternary, rng 1234, per-row f32 scales, packs asserted to round-trip), the same layer, attention, error, tracemalloc and timing code, plus one new weight path:
  - **t4l_pP[sS]dD**: the same uint8 4-trit codes and 81x4 f32 LUT as t4h. Each request preallocates ONE uint8 arena per worker of max(P·F·4 + S·F·2, D·F·3) bytes (inside the measured request). Each linear builds typed views of that arena once per call, and the tile function gets its worker index.
    - Prefill (P-row tiles): for each S-row sub-block, `np.copyto(intp_view, codes)` then `np.take(LUT4F, intp_view, axis=0, out=f32_view, mode="clip")`, then `X @ s.T`. Indices are already intp, so take allocates nothing.
    - Decode (D-row tiles): `np.add(codes, 81·g offsets, out=intp_view)`, `np.take(T, intp_view, out=f32_view, mode="clip")`, `np.sum(f32_view, axis=1, out=y)`, `y *= g`.
  - Variants: **t4l_p32d64** (32-row prefill tiles, 64-row decode tiles, 1.33 MB/worker, 10.62 MB total) and **t4l_p64s16d64** (64-row prefill tiles with 16-row intp sub-blocks, 1.99 MB/worker, 15.93 MB total).
  - Controls at the same C: int8 (i8) and the 18:48 t4h as-is.
- Exploration before the timed runs (one seed, 1 round, not in the tables): Smaller tiles cut scratch further (t4l_p16d32 at C 32: 34.0 MB peak total, 2.8x lower than int8), but decode ran 1.8x slower than t4h and prefill 2x slower. Per-tile Python dispatch under the GIL dominates at that tile count: about 700 tiles per decode step at 32 rows. A first version that looked up the thread-local arena inside each tile was about 12% slower in decode than t4h, which is why views are now built per call. In a single-thread microbench the out= decode kernel is about 1.2x faster per row than t4h's at 64 rows.
- Configs: i8_C32, t4h_C32, t4l_p32d64_C32, t4l_p64s16d64_C32, i8_C64, t4h_C64, t4l_p32d64_C64, t4l_p64s16d64_C64.
- Error: each config runs twice against a float64 one-shot causal pass over all 1280 rows, checking max abs / rel, cos, and bit-identity of the repeat. Memory: tracemalloc over a whole request, with the peak reset between prefill and decode; peak_total = weights (codes + scales + LUT) + max phase peak. Time: one warm request per config, then 3 rounds in rotated order, over 3 seeds (XSEED 1–3). The table gives the median of the 3 per-run medians, with range.
- Command: `cd /workspace/bench0241_1130; for s in 1 2 3; do OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s python3 rq5.py run$s.json > run$s.txt 2> run$s.err; done; python3 agg.py`

## Results (3 seeds × 3 rounds)

### Time (3 seeds × 3 rotated rounds, after one warm request each)

| config | request ms, median of 3 run medians (range) | all 9 requests lo–hi | prefill ms | decode ms (256 steps) | decode step ms | request time / int8 same C (median, range) | prefill / int8 | decode / int8 |
|---|---|---|---|---|---|---|---|---|
| i8_C32 | 4106.1 (4080.9–4184.7) | 3979.1–5473.8 | 540.2 (512.7–556.7) | 3536.2 (3524.2–3648.0) | 13.7 (13.5–14.0) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) |
| t4h_C32 | 3981.1 (3844.0–4165.4) | 3801.2–4264.9 | 667.2 (650.4–679.4) | 3225.8 (3193.6–3486.0) | 12.5 (12.2–13.3) | 0.970x (0.919–1.021) | 1.220x (1.204–1.301) | 0.912x (0.875–0.989) |
| t4l_p32d64_C32 | 4504.7 (4343.6–4726.3) | 4260.4–5884.8 | 1022.7 (906.8–1032.3) | 3584.5 (3460.7–3693.9) | 13.9 (13.2–14.2) | 1.097x (1.038–1.158) | 1.854x (1.679–1.995) | 1.014x (0.949–1.048) |
| t4l_p64s16d64_C32 | 4843.8 (4476.5–4895.4) | 4257.1–5167.2 | 1100.0 (1094.2–1114.7) | 3661.4 (3382.3–3749.7) | 13.9 (13.0–14.4) | 1.187x (1.070–1.192) | 2.026x (2.002–2.145) | 1.039x (0.927–1.060) |
| i8_C64 | 4140.2 (3792.3–4193.5) | 3589.4–4480.8 | 385.9 (373.9–414.3) | 3712.1 (3418.4–3779.3) | 14.3 (13.1–14.6) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) |
| t4h_C64 | 3811.7 (3642.9–3870.7) | 3342.4–4282.6 | 430.1 (416.2–454.4) | 3395.0 (3225.2–3440.6) | 13.0 (12.4–13.3) | 0.923x (0.880–1.005) | 1.113x (1.038–1.177) | 0.910x (0.869–0.993) |
| t4l_p32d64_C64 | 4256.3 (4021.6–4677.9) | 3846.3–36378.4 | 584.3 (568.9–588.6) | 3672.1 (3452.7–4029.1) | 14.1 (13.1–15.6) | 1.015x (0.971–1.234) | 1.474x (1.410–1.574) | 0.972x (0.930–1.179) |
| t4l_p64s16d64_C64 | 4192.9 (3965.8–4598.8) | 3957.2–5497.6 | 613.0 (597.2–712.3) | 3606.0 (3380.4–3886.5) | 13.4 (13.0–14.9) | 1.000x (0.958–1.213) | 1.547x (1.480–1.905) | 0.954x (0.911–1.137) |

### Memory and error (tracemalloc over the whole request, peak reset between prefill and decode; peak total = weights + max phase peak)

| config | weights (+LUT) MB | lean arenas (8 workers) MB | prefill peak transient MB | decode peak transient MB | peak total MB | peak phase | int8 / config peak total, same C | max abs / rel err vs f64 | min cos | bit-identical repeat |
|---|---|---|---|---|---|---|---|---|---|---|
| i8_C32 | 69.56 | — | 25.72 | 20.98 | 95.28 | prefill | 1.000x (1.000–1.000) | 2.75e-06 / 4.09e-07 | 0.9999999999999 | True |
| t4h_C32 | 17.46 | — | 31.95 | 32.16 | 49.62 | decode | 1.920x (1.919–1.926) | 2.75e-06 / 4.09e-07 | 0.9999999999999 | True |
| t4l_p32d64_C32 | 17.46 | 10.62 | 22.11 | 18.90 | 39.57 | prefill | 2.408x (2.406–2.410) | 2.75e-06 / 4.09e-07 | 0.9999999999999 | True |
| t4l_p64s16d64_C32 | 17.46 | 15.93 | 27.45 | 24.21 | 44.91 | prefill | 2.120x (2.115–2.122) | 2.75e-06 / 4.09e-07 | 0.9999999999999 | True |
| i8_C64 | 69.56 | — | 30.57 | 20.98 | 100.13 | prefill | 1.000x (1.000–1.000) | 2.64e-06 / 3.93e-07 | 0.9999999999999 | True |
| t4h_C64 | 17.46 | — | 36.07 | 32.16 | 53.53 | prefill | 1.870x (1.867–1.871) | 2.64e-06 / 3.93e-07 | 0.9999999999999 | True |
| t4l_p32d64_C64 | 17.46 | 10.62 | 27.09 | 18.90 | 44.55 | prefill | 2.248x (2.237–2.258) | 2.64e-06 / 3.93e-07 | 0.9999999999999 | True |
| t4l_p64s16d64_C64 | 17.46 | 15.93 | 32.92 | 24.21 | 50.38 | prefill | 1.988x (1.969–1.995) | 2.64e-06 / 3.93e-07 | 0.9999999999999 | True |

Load: run1 load 2.68->4.03 ; run2 load 3.56->3.80 ; run3 load 3.58->3.07

Notes: The lo–hi column includes one single-request stall on the shared box: t4l_p32d64_C64 took 36.4 s in run 1, while every other request of that config ran in 3.8–4.7 s. It came from box contention and leaves the medians unaffected. Its run-1 median (1.234x) is also the top of that config's time range; runs 2 and 3 gave 0.971x and 1.015x. Max abs error is the same for every config because it's dominated by the shared f32 rms/attention/residual path. The ternary kernels are exact on the trits, and t4l's outputs match t4h's (same cos to 13 digits).

## Verdict

**Viable on memory (int8 / t4l_p32d64 peak total 2.25x at C 64, 2.41x at C 32), with request time at 1.015x of int8 at C 64 and 1.097x at C 32, and int8-level error.** The 18:48 question is answered almost entirely, though not strictly: the ≥2.0x memory target is clearly met (t4h as-is: 1.87x / 1.92x), but the ≤1.0x time target is missed by 1.5% at the median at C 64 (range 0.97–1.23x). The scratch cut works in both phases:
- Decode transient: 32.16 -> 18.90 MB, now below int8's 20.98 MB. The out= tm4 decode runs at 0.97x of int8 (t4h: 0.91x).
- Prefill transient: 36.07 -> 27.09 MB at C 64.
- The price is prefill time. 32-row tiles double the number of X @ s.T calls and Python dispatches, so prefill is 1.47x of int8 at C 64 and 1.85x at C 32, against 1.11x / 1.22x for t4h.

C 32 lowers the shared prefill peak (attention scores and chunk activations), so it gives the best memory ratio (2.41x). But it doubles the chunk count, which makes it the worse time point; C 64 is the better trade. For t4h as-is, C 32 moves the binding peak to decode (32.16 MB). With t4l, prefill is binding in every config. The 64-row / 16-row-sub-block prefill keeps tile count at t4h's level but adds four take calls per tile and 5.3 MB of arena, which lands at 1.99x and 1.00x at C 64: no better a trade. Speed is not ≥1.5x better, so the verdict is memory-only. Caveats: one layer, synthetic weights, no RoPE / LM head, numpy kernels on a shared 8-CPU box (load 2.7–4.0).

## Pair files this wave

No Trit Pack / Handshake / Quant Chief pair report for this wave reached this lane (builders idle, ROADMAP.md / BETA_TO_OS.md exhausted), so there are no pair files to link.

## Next question

Can the prefill expand avoid the intp index buffer entirely, so that 64-row prefill tiles (t4h's tile count and time) keep t4l's small arena? One way: decode the four base-3 digits arithmetically from the uint8 codes with in-place uint8 ufuncs (floor_divide / remainder / subtract with out=) straight into the f32 tile, which needs only a 64·F/4-byte uint8 temp. Does that get C 64 to ≥2.1x peak total at ≤1.0x of int8 time? Separately, can the shared prefill transient (chunk activations, silu temporaries, attention scores, about 11.5 MB at C 32) be cut with in-place ops?

## Script (rq5.py)

```python
#!/usr/bin/env python3
"""RQ5 (bench0241_1130, derived from bench1848_1129 rq4.py): lean-scratch t4h ("t4l") vs t4h as-is vs int8 at C 32 / C 64.
RQ4 base: chunked request = 1024-token prefill in C-token causal chunks against a growing f32 KV cache + 256 B 1
decode steps, full bitnetd layer (D 2560, F 6912, 20 q / 5 kv heads x 128, no RoPE): rms -> qkv -> KV append -> causal GQA softmax
attention -> o -> rms -> gate/up -> silu*u -> down, W 8 thread pool, 64-row tiles round-robin, per-worker 64-row f32 arena.
Configs (only the weight kernels differ; attention/rms/silu/KV code is shared):
  i8   : int8 Q, prefill int8 tile -> f32 arena -> X @ s.T ; decode int8 tile -> f32 -> dot           (int8 control)
  u16  : P16 8-trit uint16 codes, prefill take(6561x8 f32 LUT) into arena -> X @ s.T ; decode same take -> dot (u16ft; 10:40 path)
  t4h  : ONE uint8 4-trit code copy, prefill take(81x4 f32 LUT) into arena -> X @ s.T ;
         decode T-MAC tm4: per-token 81-entry f32 table per 4-activation group, gather(codes + 81 g) . sum(1)     (new)
  t4l_pP[sS]dD : same uint8 code copy and math as t4h, but ONE preallocated per-worker byte arena (max(P*F*4 + S*F*2, D*F*3) B, S=P if absent)
         reused by both phases, P-row prefill tiles, D-row decode tiles, per-site typed views built once per call, worker index passed in:
         prefill: per S-row sub-block copyto(uint8 codes -> intp view) + take(LUT4F, mode=clip, out=f32 view), then X @ s.T (no hidden intp cast);
         decode add(codes, off, out=intp view) + take(T, out=f32 view) + sum(1, out=y) (no per-tile temporaries)
python3 + numpy only, no network, nothing bound.  Usage: OPENBLAS_NUM_THREADS=1 XSEED=s python3 rq5.py out.json"""
import os, sys, json, time, tracemalloc, threading
import numpy as np
from concurrent.futures import ThreadPoolExecutor
pc = time.perf_counter
D, F, QH, KVH, HD = 2560, 6912, 20, 5, 128; KVD = KVH * HD; G_ = QH // KVH; SC = np.float32(1.0 / np.sqrt(HD))
P_LEN, N_DEC = 1024, 256; NT = P_LEN + N_DEC
W = 8; RT = 64; ROUNDS = int(os.environ.get("ROUNDS", "3")); seed = int(os.environ.get("XSEED", "1"))
SITES = dict(qkv=(D + 2 * KVD, D), o=(D, D), gu=(2 * F, D), down=(D, F))
P3 = 3 ** np.arange(8, dtype=np.int64)
LUT8F = np.ascontiguousarray(((np.arange(6561)[:, None] // P3[None, :]) % 3 - 1).astype(np.float32))   # 6561x8 f32 209,952 B
LUT4F = np.ascontiguousarray(((np.arange(81)[:, None] // P3[None, :4]) % 3 - 1).astype(np.float32))    # 81x4 f32 1,296 B
rng = np.random.default_rng(1234); M = {}
for k, (o, i) in SITES.items():
    t = rng.integers(-1, 2, size=(o, i), dtype=np.int8); g = (rng.random(o).astype(np.float32) * 0.02 + 0.01)
    c8 = ((t.reshape(o, i // 8, 8).astype(np.int64) + 1) * P3).sum(-1).astype(np.uint16)
    c4 = ((t.reshape(o, i // 4, 4).astype(np.int64) + 1) * P3[:4]).sum(-1).astype(np.uint8)
    assert np.array_equal(LUT8F[c8].reshape(o, i).astype(np.int8), t) and np.array_equal(LUT4F[c4].reshape(o, i).astype(np.int8), t)
    M[k] = dict(Q=t, g=g, c8=c8, c4=c4, o=o, i=i)
OFF4 = {i: (np.arange(i // 4, dtype=np.int64) * 81) for i in (D, F)}
pool = ThreadPoolExecutor(W); _s = {}; _tl = threading.local()
def arena(i):
    a = getattr(_tl, "a", None)
    if a is None or id(a) not in _s: a = np.empty(RT * F, np.float32); _s[id(a)] = a; _tl.a = a
    return a[:RT * i]
def run(fn, o, rt=RT):
    tl = [(r, min(r + rt, o)) for r in range(0, o, rt)]; parts = [tl[w::W] for w in range(W)]
    list(pool.map(lambda p: [fn(a, b) for a, b in p], parts))
def expand(fmt, m, a, b, s):  # write rows a:b of the weight as f32 into s (b-a, i)
    if fmt == "i8": np.copyto(s, m["Q"][a:b], casting="unsafe")
    elif fmt == "u16": np.take(LUT8F, m["c8"][a:b], axis=0, out=s.reshape(b - a, -1, 8), mode="clip")
    else: np.take(LUT4F, m["c4"][a:b], axis=0, out=s.reshape(b - a, -1, 4), mode="clip")
def lin_pf(fmt, m, X):        # X (n, i) -> (n, o)
    n = X.shape[0]; Y = np.empty((n, m["o"]), np.float32); i = m["i"]
    def f(a, b):
        s = arena(i)[:(b - a) * i].reshape(b - a, i); expand(fmt, m, a, b, s); Y[:, a:b] = (X @ s.T) * m["g"][a:b]
    run(f, m["o"]); return Y
def lin_dc(fmt, m, X):        # X (1, i) -> (1, o)
    x = X[0]; y = np.empty(m["o"], np.float32); i = m["i"]
    if fmt == "t4h":
        T = (x.reshape(-1, 4) @ LUT4F.T).astype(np.float32).ravel(); off = OFF4[i]
        def f(a, b): y[a:b] = np.take(T, m["c4"][a:b] + off[None, :]).sum(1) * m["g"][a:b]
    else:
        def f(a, b):
            s = arena(i)[:(b - a) * i].reshape(b - a, i); expand(fmt, m, a, b, s); y[a:b] = (s @ x) * m["g"][a:b]
    run(f, m["o"]); return y[None, :]
LEAN = {}   # lean config: p/d tile rows, nb per-worker arena bytes, A = list of W per-worker uint8 arenas (allocated inside the request)
def lbytes(rtp, rtd, S): return max(rtp * F * 4 + S * (F // 4) * 8, rtd * (F // 4) * 12)
def run_w(fn, o, rt):   # worker w gets tiles w, w+W, ... and its own arena index
    tl = [(r, r + rt) for r in range(0, o, rt)]; parts = [tl[w::W] for w in range(W)]
    list(pool.map(lambda w: [fn(a, b, w) for a, b in parts[w]], range(W)))
def lin_pf_l(fmt, m, X):
    n = X.shape[0]; Y = np.empty((n, m["o"]), np.float32); i = m["i"]; r = LEAN["p"]; S = LEAN["S"]; ng = i // 4; c4 = m["c4"]; g = m["g"]
    V = [(A[:r * i * 4].view(np.float32).reshape(r, ng, 4), A[r * i * 4:r * i * 4 + S * ng * 8].view(np.intp).reshape(S, ng)) for A in LEAN["A"]]
    def f(a, b, w):
        s3, ib = V[w]
        for k in range(0, r, S): np.copyto(ib, c4[a + k:a + k + S]); np.take(LUT4F, ib, axis=0, out=s3[k:k + S], mode="clip")
        Y[:, a:b] = (X @ s3.reshape(r, i).T) * g[a:b]
    run_w(f, m["o"], r); return Y
def lin_dc_l(fmt, m, X):
    x = X[0]; y = np.empty(m["o"], np.float32); i = m["i"]; r = LEAN["d"]; ng = i // 4; c4 = m["c4"]; g = m["g"]
    T = (x.reshape(-1, 4) @ LUT4F.T).ravel(); off = OFF4[i][None, :]
    V = [(A[:r * ng * 8].view(np.intp).reshape(r, ng), A[r * ng * 8:r * ng * 12].view(np.float32).reshape(r, ng)) for A in LEAN["A"]]
    def f(a, b, w):
        ib, gb = V[w]; np.add(c4[a:b], off, out=ib); np.take(T, ib, out=gb, mode="clip"); yv = y[a:b]; np.sum(gb, axis=1, out=yv); yv *= g[a:b]
    run_w(f, m["o"], r); return y[None, :]
def rms(a): return (a / np.sqrt(np.mean(a * a, axis=-1, keepdims=True) + 1e-6)).astype(np.float32)
def silu(a): return a / (1 + np.exp(-a))
def att_head(q, Kc, Vc, h, p0, n):
    L = p0 + n; qh = np.ascontiguousarray(q[:, h * G_:(h + 1) * G_, :].transpose(1, 0, 2)); s = np.matmul(qh, Kc[:L, h, :].T) * SC
    s += np.where(np.arange(L)[None, :] > (p0 + np.arange(n))[:, None], -np.inf, 0.0).astype(np.float32)
    s -= s.max(-1, keepdims=True); np.exp(s, out=s); s /= s.sum(-1, keepdims=True); return np.matmul(s, Vc[:L, h, :]).transpose(1, 0, 2)
def layer(x, fmt, lin, Kc, Vc, p0, tm):
    n = x.shape[0]; t0 = pc(); qkv = lin(fmt, M["qkv"], rms(x)); tm["lin"] += pc() - t0; t0 = pc()
    Kc[p0:p0 + n] = qkv[:, D:D + KVD].reshape(n, KVH, HD); Vc[p0:p0 + n] = qkv[:, D + KVD:].reshape(n, KVH, HD); q = qkv[:, :D].reshape(n, QH, HD)
    if n > 1: att = np.concatenate([fu.result() for fu in [pool.submit(att_head, q, Kc, Vc, h, p0, n) for h in range(KVH)]], axis=1).reshape(n, D)
    else:
        L = p0 + 1; s = np.einsum("hgd,lhd->hgl", q.reshape(KVH, G_, HD), Kc[:L]) * SC
        s -= s.max(-1, keepdims=True); np.exp(s, out=s); s /= s.sum(-1, keepdims=True); att = np.einsum("hgl,lhd->hgd", s, Vc[:L]).reshape(1, D)
    att = att.astype(np.float32); tm["att"] += pc() - t0; t0 = pc()
    x2 = x + lin(fmt, M["o"], att); gu = lin(fmt, M["gu"], rms(x2)); z = (silu(gu[:, :F]) * gu[:, F:]).astype(np.float32)
    y = x2 + lin(fmt, M["down"], z); tm["lin"] += pc() - t0; return y
import ast
CF = ast.literal_eval(os.environ.get("CFG", "None")) or {"i8_C32": ("i8", 32, 0, 0), "t4h_C32": ("t4h", 32, 0, 0), "t4l_p32d64_C32": ("t4l", 32, 32, 64), "t4l_p64s16d64_C32": ("t4l", 32, 64, 64, 16),
      "i8_C64": ("i8", 64, 0, 0), "t4h_C64": ("t4h", 64, 0, 0), "t4l_p32d64_C64": ("t4l", 64, 32, 64), "t4l_p64s16d64_C64": ("t4l", 64, 64, 64, 16)}
WK = dict(i8=["Q"], u16=["c8"], t4h=["c4"], t4l=["c4"]); LB = dict(i8=0, u16=LUT8F.nbytes, t4h=LUT4F.nbytes, t4l=LUT4F.nbytes)
def request(xs, cfg, keep=False, mem=False):
    fmt, C, rtp, rtd = CF[cfg][:4]; lp, ld = (lin_pf_l, lin_dc_l) if fmt == "t4l" else (lin_pf, lin_dc)
    if fmt == "t4l": S = CF[cfg][4] if len(CF[cfg]) > 4 else rtp; nb = lbytes(rtp, rtd, S); LEAN.update(p=rtp, d=rtd, S=S, nb=nb, A=[np.empty(nb, np.uint8) for _ in range(W)])
    Kc = np.zeros((NT, KVH, HD), np.float32); Vc = np.zeros((NT, KVH, HD), np.float32)
    tp = dict(lin=0.0, att=0.0); td = dict(lin=0.0, att=0.0); ys = [] if keep else None; steps = []
    t0 = pc()
    for p0 in range(0, P_LEN, C):
        yp = layer(xs[p0:p0 + C], fmt, lp, Kc, Vc, p0, tp)
        if keep: ys.append(yp)
        del yp
    t_pf = pc() - t0
    if mem: pk_pf = tracemalloc.get_traced_memory()[1]; tracemalloc.reset_peak()
    t1 = pc()
    for j in range(N_DEC):
        ts = pc(); yd = layer(xs[P_LEN + j:P_LEN + j + 1], fmt, ld, Kc, Vc, P_LEN + j, td); steps.append(pc() - ts)
        if keep: ys.append(yd)
    t_dc = pc() - t1
    r = dict(pf=t_pf * 1e3, dc=t_dc * 1e3, tot=(t_pf + t_dc) * 1e3, step_med=float(np.median(steps)) * 1e3, dc_lin=td["lin"] * 1e3, dc_att=td["att"] * 1e3)
    if mem: r["pk_pf"] = pk_pf; r["pk_dc"] = tracemalloc.get_traced_memory()[1]
    LEAN.pop("A", None)
    return (r, np.concatenate(ys, 0)) if keep else r
def ref(x):   # float64 one-shot causal pass over all 1280 rows, same trits and scales
    x = x.astype(np.float64); r = lambda a: a / np.sqrt(np.mean(a ** 2, axis=-1, keepdims=True) + 1e-6)
    m_ = lambda a, k: (a @ M[k]["Q"].T.astype(np.float64)) * M[k]["g"]; n = x.shape[0]
    qkv = m_(r(x), "qkv"); q = qkv[:, :D].reshape(n, KVH, G_, HD); k = qkv[:, D:D + KVD].reshape(n, KVH, HD); v = qkv[:, D + KVD:].reshape(n, KVH, HD)
    att = np.empty((n, KVH, G_, HD)); mask = np.where(np.arange(n)[None, :] > np.arange(n)[:, None], -np.inf, 0.0)
    for h in range(KVH):
        for gg in range(G_):
            s = q[:, h, gg] @ k[:, h].T / np.sqrt(HD) + mask; s -= s.max(-1, keepdims=True); s = np.exp(s); s /= s.sum(-1, keepdims=True); att[:, h, gg] = s @ v[:, h]
    x2 = x + m_(att.reshape(n, D), "o"); gu = m_(r(x2), "gu"); z = gu[:, :F] / (1 + np.exp(-gu[:, :F])) * gu[:, F:]
    return x2 + m_(z, "down")
def cos(a, b): a = a.ravel().astype(np.float64); b = b.ravel().astype(np.float64); return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
def main():
    res = dict(cfg={k: list(v) for k, v in CF.items()}, lean_bytes={k: lbytes(v[2], v[3], v[4] if len(v) > 4 else v[2]) for k, v in CF.items() if v[0] == "t4l"}, xseed=seed, numpy=np.__version__, cpus=os.cpu_count(), W=W, RT=RT, ROUNDS=ROUNDS, load0=os.getloadavg(), err={}, mem={}, time={})
    xs = np.random.default_rng(seed * 100 + 7).standard_normal((NT, D)).astype(np.float32); R = ref(xs)
    for c in CF:
        _s.clear(); r0, y0 = request(xs, c, keep=True); r1, y1 = request(xs, c, keep=True)
        res["err"][c] = dict(mab=float(np.abs(y0 - R).max()), rel=float(np.abs(y0 - R).max() / np.abs(R).max()), cos=cos(y0, R), identical=bool(np.array_equal(y0, y1)))
        print("err", c, res["err"][c], flush=True)
    del R
    for c in CF:
        _s.clear(); fmt = CF[c][0]; tracemalloc.start(); r = request(xs, c, mem=True); tracemalloc.stop()
        wb = sum(M[s][f].nbytes + M[s]["g"].nbytes for s in M for f in WK[fmt]) + LB[fmt]; pk = max(r["pk_pf"], r["pk_dc"])
        res["mem"][c] = dict(weights=wb, kv=2 * NT * KVD * 4, pk_pf=r["pk_pf"], pk_dc=r["pk_dc"], peak_transient=pk, peak_total=wb + pk, phase="prefill" if r["pk_pf"] >= r["pk_dc"] else "decode")
        print("mem", c, res["mem"][c], flush=True)
    ks = list(CF)
    for c in ks: request(xs, c)
    rm = {c: [] for c in ks}
    for rd in range(ROUNDS):
        for c in ks[rd % len(ks):] + ks[:rd % len(ks)]: rm[c].append(request(xs, c))
    res["time"] = {c: {f: dict(med=float(np.median([r[f] for r in v])), lo=min(r[f] for r in v), hi=max(r[f] for r in v), all=[r[f] for r in v]) for f in v[0]} for c, v in rm.items()}
    for c in ks: print("time", c, " ".join(f"{f} {v['med']:.1f}[{v['lo']:.1f}-{v['hi']:.1f}]" for f, v in res["time"][c].items()), flush=True)
    res["load1"] = os.getloadavg(); json.dump(res, open(sys.argv[1], "w"), indent=1)
main()
```

close: 99daa358f15b9d8f
