---
local: true
date: 2026-11-30
wave: "2026-11-30 05:47 fire (fired 05:47 MT, ran ~05:48–06:08 MT; no Trit Pack / Handshake / Quant Chief pair report for this wave reached this lane; Quant Chief has named no eligible item: builders idle, ROADMAP.md / BETA_TO_OS.md exhausted)"
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: "not-viable (as an improvement). Arithmetic base-3 unpack of a digit-major uint8 4-trit pack (t4a: np.remainder / np.floor_divide with out= straight into the f32 tile, no intp index buffer) does not beat the 02:41 take-expand t4l. At C 64, t4a with 64-row prefill tiles gets int8 / t4a peak total 2.055x (100.35 vs 48.76 MB) at 1.027x of int8 request time, missing both targets (>=2.1x, <=1.0x). Same-run t4l_p32d64 is 2.236x at 1.035x. Per row, the uint8 remainder/floor_divide unpack is about 1.6x slower than np.take on the 81x4 f32 LUT (32-row tiles: prefill 925 vs 598 ms). t4a's decode (digit-major tm4 table) runs at 0.956x of int8 vs 0.987x for t4l. Error is the same as int8 (max abs 2.64e-6 vs float64, bit-identical repeats). Ternary itself stays viable on memory per c4791fa; this note adds no new gain."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, end-to-end, request, chunked-prefill, prefill, decode, kv-cache, attention, gqa, t-mac, activation-lut, four-trit-pack, base-3, digit-major, arithmetic-unpack, uint8, remainder, floor-divide, arena, out-param, tile-size, thread-pool, tracemalloc, peak-memory, int8-control, int8, numpy, not-viable]
---

# Arithmetic base-3 unpack (digit-major uint8 pack, no intp buffer) does not beat take-expand: C 64 t4a_p64 reaches 2.06x lower peak total than int8 at 1.03x of int8 time, against 2.24x at 1.04x for t4l. Not viable as an improvement

Previous note: [[2026-11-30_0241_lean-shared-per-worker-arena-t4h-32-row-prefill-64-row-decode-tiles-c64-chunked-request-int8-over-t4l-peak-total-2p25x-1p02x-of-int8-time-c32-2p41x-1p10x-viable-on-memory]]. It found that a lean per-worker arena (t4l: one uint8 4-trit copy, 32-row take-expand prefill tiles, 64-row out= tm4 decode tiles) brings the C 64 request to 2.25x lower peak total than int8 at 1.015x of int8 time. Its prefill was 1.47x of int8 because 32-row tiles double the tile count, and 64-row tiles needed a bigger intp index buffer. Its next question: decode the four base-3 digits arithmetically with in-place uint8 ufuncs straight into the f32 tile, so 64-row prefill tiles need only a 64·F/4-byte uint8 temp. Does that reach >=2.1x at <=1.0x of int8 time? No earlier note ran an arithmetic (non-LUT) trit unpack in the chunked request, so this is not a repeat.

## Question

On the same chunked request as 02:41 (1024-token prefill in C-token causal chunks + 256 B 1 decode steps, full bitnetd layer: q/k/v fused 3840x2560, o 2560x2560, gate/up fused 13824x2560, down 2560x6912, GQA attention 20 q / 5 kv heads x 128 over an f32 KV cache of 1280 positions, W 8 pool), can an arithmetic base-3 unpack replace np.take on the 81x4 LUT in prefill, so 64-row prefill tiles keep a small arena and reach >=2.1x lower peak total than int8 at <=1.0x of int8 time?

## Method

- Box: 8 CPUs, numpy 2.5.4, OPENBLAS_NUM_THREADS=1, ThreadPoolExecutor(8). Nothing is bound, there's no network, and it's python3 + numpy only with no installs or downloads. The box is shared (load 2.2–3.8 during runs), so ratios are taken within a run.
- Harness: rq6.py (below) is the 02:41 rq5.py with the same weights (seeded synthetic ternary, rng 1234, per-row f32 scales), layer, attention, error, tracemalloc and timing code, plus one new weight path:
  - **Digit-major pack c4p**: c4p[o, g] = sum_j (t[o, j·ng + g] + 1)·3^j with ng = in/4. Columns g, g+ng, g+2ng, g+3ng share one byte, so digit j of a tile is the contiguous column block j·ng:(j+1)·ng and the unpacked tile is already in the original column order (no permutation of X). The pack is asserted to round-trip against the trits at load. It is the same 17.46 MB as t4l's c4 (one uint8 copy + scales + 1,296 B LUT).
  - **t4a_pPdD prefill** (P-row tiles): `remainder(codes, 3, out=f32 block 0)`, `floor_divide(codes, 3, out=u8 tmp)`, `remainder(tmp, 3, out=block 1)`, `floor_divide(tmp, 3, out=tmp)`, `remainder(tmp, 3, out=block 2)`, `floor_divide(tmp, 3, out=block 3)`, then `s -= 1` and `X @ s.T`. The per-worker arena is max(P·F·4 + P·F/4, D·F/4·12) bytes.
  - **t4a decode**: tm4 as t4l, with the 81-entry table built for digit-major groups: T = x.reshape(4, ng).T @ LUT4F.T, then add/take/sum with out=.
  - Configs at C 32 and C 64: int8 (i8), t4l_p32d64 (02:41 best), t4a_p32d64, t4a_p64d64.
- Smoke run (seed 1, 1 round, not in the tables) agreed with the timed runs: t4a_p64d64_C64 had prefill 606 ms vs 536 ms for t4l_p32d64.
- Error: each config runs twice against a float64 one-shot causal pass over all 1280 rows, checking max abs / rel, cos, and bit-identity. Memory: tracemalloc over a whole request, with the peak reset between prefill and decode; peak total = weights (codes + scales + LUT) + max phase peak. Time: one warm request per config, then 3 rounds in rotated order, over 3 seeds (XSEED 1–3); the tables give the median of the 3 per-run medians, with range.
- Command: `cd /workspace/bench0547_1130; for s in 1 2 3; do OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s python3 rq6.py run$s.json > run$s.txt 2> run$s.err; done; python3 agg.py`

## Results (3 seeds × 3 rounds)

### Time (3 seeds × 3 rotated rounds, after one warm request each)

| config | request ms, median of 3 run medians (range) | all 9 requests lo–hi | prefill ms | decode ms (256 steps) | decode step ms | request time / int8 same C (median, range) | prefill / int8 | decode / int8 |
|---|---|---|---|---|---|---|---|---|
| i8_C32 | 4128.8 (4006.7–4351.9) | 3896.2–4625.4 | 563.5 (556.9–580.1) | 3565.4 (3466.1–3695.9) | 13.5 (13.3–14.1) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) |
| t4l_p32d64_C32 | 4413.5 (4340.0–4527.9) | 4074.5–5209.6 | 972.4 (962.9–1002.7) | 3507.9 (3377.1–3525.2) | 13.6 (12.9–13.8) | 1.083x (1.014–1.097) | 1.746x (1.660–1.779) | 0.974x (0.949–0.989) |
| t4a_p32d64_C32 | 5093.6 (4977.5–5156.8) | 4849.8–5709.2 | 1757.3 (1661.9–1765.3) | 3405.7 (3315.6–3434.5) | 13.2 (12.8–13.2) | 1.234x (1.185–1.242) | 3.119x (2.865–3.170) | 0.955x (0.929–0.957) |
| t4a_p64d64_C32 | 4852.9 (4362.0–4948.3) | 4262.2–5163.6 | 1090.6 (1002.4–1183.4) | 3701.7 (3368.9–3764.9) | 14.1 (13.0–14.6) | 1.137x (1.089–1.175) | 1.935x (1.728–2.125) | 1.019x (0.972–1.038) |
| i8_C64 | 4019.5 (3900.5–4242.2) | 3849.8–4484.0 | 383.2 (367.9–445.7) | 3636.3 (3564.3–3758.7) | 14.0 (13.5–14.4) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) |
| t4l_p32d64_C64 | 4088.1 (4038.8–4294.7) | 3940.9–4315.5 | 598.5 (550.5–609.3) | 3516.8 (3478.8–3696.3) | 13.5 (13.4–14.3) | 1.035x (0.964–1.068) | 1.496x (1.367–1.562) | 0.987x (0.926–1.016) |
| t4a_p32d64_C64 | 4421.4 (4235.3–4477.4) | 4125.2–4939.3 | 925.0 (898.8–927.7) | 3496.4 (3353.4–3549.7) | 13.3 (12.9–13.5) | 1.114x (0.998–1.134) | 2.421x (2.016–2.514) | 0.976x (0.892–0.981) |
| t4a_p64d64_C64 | 4126.8 (4080.4–4183.5) | 3919.1–4717.7 | 649.5 (623.4–671.1) | 3477.3 (3457.0–3512.9) | 13.4 (13.4–13.6) | 1.027x (0.986–1.046) | 1.695x (1.506–1.695) | 0.956x (0.935–0.970) |

### Memory and error (tracemalloc over the whole request, peak reset between prefill and decode; peak total = weights + max phase peak)

| config | weights (+LUT) MB | lean arenas (8 workers) MB | prefill peak transient MB | decode peak transient MB | peak total MB | peak phase | int8 / config peak total, same C | max abs / rel err vs f64 | min cos | bit-identical repeat |
|---|---|---|---|---|---|---|---|---|---|---|
| i8_C32 | 69.56 | — | 25.56 | 20.98 | 95.12 | prefill | 1.000x (1.000–1.000) | 2.75e-06 / 4.09e-07 | 0.9999999999999 | True |
| t4l_p32d64_C32 | 17.46 | 10.62 | 22.14 | 18.90 | 39.60 | prefill | 2.402x (2.390–2.414) | 2.75e-06 / 4.09e-07 | 0.9999999999999 | True |
| t4a_p32d64_C32 | 17.46 | 10.62 | 22.05 | 18.90 | 39.51 | prefill | 2.404x (2.399–2.412) | 2.75e-06 / 4.09e-07 | 0.9999999999999 | True |
| t4a_p64d64_C32 | 17.46 | 15.04 | 26.48 | 23.32 | 43.94 | prefill | 2.165x (2.156–2.172) | 2.75e-06 / 4.09e-07 | 0.9999999999999 | True |
| i8_C64 | 69.56 | — | 30.79 | 20.98 | 100.35 | prefill | 1.000x (1.000–1.000) | 2.64e-06 / 3.93e-07 | 0.9999999999999 | True |
| t4l_p32d64_C64 | 17.46 | 10.62 | 27.41 | 18.90 | 44.87 | prefill | 2.236x (2.235–2.276) | 2.64e-06 / 3.93e-07 | 0.9999999999999 | True |
| t4a_p32d64_C64 | 17.46 | 10.62 | 27.42 | 18.90 | 44.88 | prefill | 2.236x (2.213–2.254) | 2.64e-06 / 3.93e-07 | 0.9999999999999 | True |
| t4a_p64d64_C64 | 17.46 | 15.04 | 31.30 | 23.32 | 48.76 | prefill | 2.055x (2.036–2.068) | 2.64e-06 / 3.93e-07 | 0.9999999999999 | True |

Load: run1 load 2.18->3.52 ; run2 load 3.44->3.83 ; run3 load 3.68->3.48

## Verdict

**Not viable as an improvement.** The arithmetic unpack works and is exact (bit-identical to t4l to 13 digits of cos, same error as int8), but it is slower per row than the LUT take it was meant to replace:
- With 32-row tiles (same arena as t4l), prefill is 925 ms vs 598 ms at C 64 (about 1.55x slower), and 1757 vs 972 ms at C 32. Six uint8 ufunc passes plus a separate `s -= 1` pass over the f32 tile cost more than one np.take with a precomputed intp index.
- With 64-row tiles (the point of the question), prefill falls back to 650 ms (1.70x of int8), close to t4l's 598 ms, but the 64-row f32 tile pushes the arena to 15.04 MB, so peak total is 48.76 MB: 2.055x vs int8, below t4l_p32d64's 2.236x and below the 2.1x target, at 1.027x of int8 time (target <=1.0x).
- One small positive: the digit-major tm4 decode table runs decode at 0.956x of int8 (t4l 0.987x) at the same 18.90 / 23.32 MB decode transient.

No config reaches both >=2.1x and <=1.0x. The best memory-time trade is still t4l_p32d64 at C 64 (2.24x, 1.035x in this run; 2.25x, 1.015x at 02:41). Ternary remains viable on memory vs int8 (2.06–2.40x here), but this note adds no gain over c4791fa, so it is recorded as not worth it. Caveats: one layer, synthetic weights, no RoPE / LM head, numpy kernels on a shared 8-CPU box.

## Pair files this wave

No Trit Pack / Handshake / Quant Chief pair report for this wave reached this lane (builders idle, ROADMAP.md / BETA_TO_OS.md exhausted), so there are no pair files to link.

## Next question

The tile weight path is now within a few percent of int8; the binding peak at C 64 is the shared prefill transient (about 27 MB for t4l, of which roughly 10.6 MB is arena and the rest is chunk activations, rms / silu temporaries, the fused gate/up output and attention scores). Can in-place rms / silu·u and a reused per-chunk activation buffer cut that shared transient enough to take t4l_p32d64 at C 64 to >=2.5x lower peak total than int8 (with int8 getting the same in-place layer) at <=1.0x of int8 time?

## Script (rq6.py)

```python
#!/usr/bin/env python3
"""RQ6 (bench0547_1130, derived from bench0241_1130 rq5.py): arithmetic base-3 unpack prefill ("t4a", digit-major 4-trit uint8 pack, no intp index buffer) vs t4l vs int8 at C 32 / C 64.
t4a_pPdD: codes c4p[o,g] = sum_j (t[o, j*ng+g]+1)*3^j (columns g, g+ng, g+2ng, g+3ng share a byte), so digit j of a tile is the contiguous column block j*ng:(j+1)*ng.
  prefill: remainder(codes,3,out=f32 block0); floor_divide(codes,3,out=u8 tmp); remainder(tmp,3,out=block1); ... ; s -= 1; X @ s.T  (only a P*F/4-byte uint8 temp besides the f32 tile)
  decode: tm4 with T = x.reshape(4, ng).T @ LUT4F.T, add/take/sum with out= (same as t4l)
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
    c4p = ((t.reshape(o, 4, i // 4).astype(np.int64) + 1) * P3[:4][None, :, None]).sum(1).astype(np.uint8)
    _u = np.empty((o, i), np.float32); _q = c4p.copy(); n4 = i // 4
    for j in range(4):
        np.remainder(_q, 3, out=_u[:, j * n4:(j + 1) * n4])
        if j < 3: np.floor_divide(_q, 3, out=_q)
    _u -= 1; assert np.array_equal(_u.astype(np.int8), t); del _u, _q
    M[k] = dict(Q=t, g=g, c8=c8, c4=c4, c4p=c4p, o=o, i=i)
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
def abytes(rtp, rtd): return max(rtp * F * 4 + rtp * (F // 4), rtd * (F // 4) * 12)
def lin_pf_a(fmt, m, X):
    n = X.shape[0]; Y = np.empty((n, m["o"]), np.float32); i = m["i"]; r = LEAN["p"]; ng = i // 4; c = m["c4p"]; g = m["g"]
    V = [(A[:r * i * 4].view(np.float32).reshape(r, i), A[r * i * 4:r * i * 4 + r * ng].reshape(r, ng)) for A in LEAN["A"]]
    def f(a, b, w):
        s2, q = V[w]; cb = c[a:b]
        np.remainder(cb, 3, out=s2[:, :ng]); np.floor_divide(cb, 3, out=q)
        np.remainder(q, 3, out=s2[:, ng:2 * ng]); np.floor_divide(q, 3, out=q)
        np.remainder(q, 3, out=s2[:, 2 * ng:3 * ng]); np.floor_divide(q, 3, out=s2[:, 3 * ng:])
        s2 -= 1; Y[:, a:b] = (X @ s2.T) * g[a:b]
    run_w(f, m["o"], r); return Y
def lin_dc_a(fmt, m, X):
    x = X[0]; y = np.empty(m["o"], np.float32); i = m["i"]; r = LEAN["d"]; ng = i // 4; c = m["c4p"]; g = m["g"]
    T = (x.reshape(4, ng).T @ LUT4F.T).ravel(); off = OFF4[i][None, :]
    V = [(A[:r * ng * 8].view(np.intp).reshape(r, ng), A[r * ng * 8:r * ng * 12].view(np.float32).reshape(r, ng)) for A in LEAN["A"]]
    def f(a, b, w):
        ib, gb = V[w]; np.add(c[a:b], off, out=ib); np.take(T, ib, out=gb, mode="clip"); yv = y[a:b]; np.sum(gb, axis=1, out=yv); yv *= g[a:b]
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
CF = ast.literal_eval(os.environ.get("CFG", "None")) or {"i8_C32": ("i8", 32, 0, 0), "t4l_p32d64_C32": ("t4l", 32, 32, 64), "t4a_p32d64_C32": ("t4a", 32, 32, 64), "t4a_p64d64_C32": ("t4a", 32, 64, 64),
      "i8_C64": ("i8", 64, 0, 0), "t4l_p32d64_C64": ("t4l", 64, 32, 64), "t4a_p32d64_C64": ("t4a", 64, 32, 64), "t4a_p64d64_C64": ("t4a", 64, 64, 64)}
WK = dict(i8=["Q"], u16=["c8"], t4h=["c4"], t4l=["c4"], t4a=["c4p"]); LB = dict(i8=0, u16=LUT8F.nbytes, t4h=LUT4F.nbytes, t4l=LUT4F.nbytes, t4a=LUT4F.nbytes)
def request(xs, cfg, keep=False, mem=False):
    fmt, C, rtp, rtd = CF[cfg][:4]; lp, ld = dict(t4l=(lin_pf_l, lin_dc_l), t4a=(lin_pf_a, lin_dc_a)).get(fmt, (lin_pf, lin_dc))
    if fmt == "t4a": nb = abytes(rtp, rtd); LEAN.update(p=rtp, d=rtd, nb=nb, A=[np.empty(nb, np.uint8) for _ in range(W)])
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
    res = dict(cfg={k: list(v) for k, v in CF.items()}, lean_bytes={**{k: lbytes(v[2], v[3], v[4] if len(v) > 4 else v[2]) for k, v in CF.items() if v[0] == "t4l"}, **{k: abytes(v[2], v[3]) for k, v in CF.items() if v[0] == "t4a"}}, xseed=seed, numpy=np.__version__, cpus=os.cpu_count(), W=W, RT=RT, ROUNDS=ROUNDS, load0=os.getloadavg(), err={}, mem={}, time={})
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

close: e128429fc26943b8
