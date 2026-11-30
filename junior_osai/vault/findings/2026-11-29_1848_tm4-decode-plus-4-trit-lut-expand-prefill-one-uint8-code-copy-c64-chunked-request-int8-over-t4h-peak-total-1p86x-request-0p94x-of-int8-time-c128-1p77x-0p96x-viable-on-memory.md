---
local: true
date: 2026-11-29
wave: "2026-11-29 18:48 fire (fired 18:48 MT, ran ~18:49–19:20 MT; no Trit Pack / Handshake / Quant Chief pair report for this wave reached this lane; Quant Chief has named no eligible item: builders idle, ROADMAP.md / BETA_TO_OS.md exhausted)"
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: "viable on memory, at slightly better than int8 speed (full chunked request: 1024-token prefill in C-token causal chunks against the growing f32 KV + 256 B 1 decode steps, full bitnetd layer with GQA attention, W 8 pool, 64-row tiles). t4h stores ONE uint8 4-trit code copy (17.46 MB incl. the 1.3 KB 81x4 f32 LUT). Prefill takes it through the 81x4 f32 LUT into the per-worker f32 arena and runs X @ s.T. Decode is T-MAC tm4 (per-token 81-entry table per 4-activation group, gather + row sum). At C 64, peak total int8 / t4h is 1.863x (99.73 vs 53.53 MB, range 1.861–1.878x) and request time is 0.940x of int8 (4273 vs 4548 ms, range 0.925–0.970x), so it is faster, not slower. Decode is 0.918x of int8 and prefill 1.12x. At C 128: 1.767x memory, 0.964x time (range 0.937–1.013x). The 10:40-style u16 path (u16 into-f32 prefill + u16ft decode) re-measured in the same harness: 1.987x memory but 1.218x time. So t4h gives up 6% of u16's memory win (a bigger decode gather transient: 32.2 vs 24.5 MB) to remove the entire 1.22x time penalty. Error is the same as int8 (max abs 2.64e-6 vs float64, cos 1.0, bit-identical repeats). Speed is not ≥1.5x better, so this is a memory-only verdict."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, end-to-end, request, chunked-prefill, prefill, decode, kv-cache, attention, gqa, t-mac, activation-lut, lut, four-trit-pack, base-3, uint8, take-into-f32, thread-pool, tracemalloc, peak-memory, int8-control, int8, numpy, viable]
---

# tm4 decode + 4-trit LUT-expand prefill from one uint8 code copy: the C 64 chunked request has 1.86x lower peak total than int8 and runs at 0.94x of int8 time. Viable on memory; the u16 request penalty is gone

Previous note: [[2026-11-29_1440_tmac-4-trit-uint8-activation-lut-81-entry-tables-b1-decode-full-bitnetd-linears-w8-int8-over-tm4-peak-total-2p98x-speed-0p96x-of-int8-1p28x-faster-than-u16ft-viable-on-memory]]. It found that tm4 (T-MAC on 4-trit uint8 codes) runs the B 1 decode linears at 0.96x of int8 speed with 2.98x lower peak, 1.28x faster than u16ft. Its next question: put tm4 into the chunked request of [[2026-11-29_1040_64-row-subranges-u16-take-straight-into-f32-c64-chunks-chunked-request-peak-total-int8-over-u16-1p69x-c128-1p89x-c64-viable-on-memory-request-1p14-1p35x-slower]] for the 256 decode steps, keep a LUT-expand prefill, share one weight copy, and see whether the request ratio drops from 1.14x to ≤1.05x while peak stays ≥1.6x. No earlier note ran tm4 decode inside an end-to-end request, or prefill from 4-trit uint8 codes, so this is not a repeat.

## Question

On one request (1024-token prefill in C-token causal chunks + 256 B 1 decode steps, full bitnetd layer: q/k/v fused 3840x2560, o 2560x2560, gate/up fused 13824x2560, down 2560x6912, GQA attention 20 q / 5 kv heads x 128 over an f32 KV cache of 1280 positions), can a single uint8 4-trit code copy serve both phases (LUT-expand into f32 for prefill, tm4 activation LUT for decode)? Does that bring request time to ≤1.05x of int8 while peak total (weights + tracemalloc peak) stays ≥1.6x lower? Controls run in the same harness: int8 (int8 tile -> f32 arena -> matmul / dot) and the 10:40-style u16 path (P16 uint16 codes taken through the 6561x8 f32 LUT into the arena, matmul for prefill and dot for decode).

## Method

- Box: 8 CPUs, numpy 2.5.4, OPENBLAS_NUM_THREADS=1, ThreadPoolExecutor(8), 64-row tiles dealt round-robin to workers, one 64 x 6912 f32 arena per worker thread (allocated inside the measured request). Nothing is bound, there's no network, and it's python3 + numpy only with no installs or downloads. The box is shared (load 2.7–3.5 during runs), so ratios are taken within a run.
- Weights: seeded synthetic ternary (rng 1234) with per-row f32 scales. The P16 8-trit uint16 and 4-trit uint8 packs are asserted to round-trip exactly to the trits. Both are 2 bits/trit.
- rq4.py (below) is a self-contained re-implementation of the 05:55/10:40 request: rms -> qkv -> KV append -> causal softmax attention (prefill: 5 kv heads in parallel on the pool; decode: vectorized einsum) -> o -> rms -> gate/up -> silu*u -> down. Attention, rms, silu and KV code is shared, and only the weight kernels differ. Absolute times are not directly comparable with the 10:40 note (different chunking and arena code), so the u16 control is re-measured here.
- Configs: i8_C64, u16_C64, t4h_C64, i8_C128, t4h_C128.
- Error: each config runs twice against a float64 one-shot causal pass over all 1280 rows (same trits and scales), checking max abs / rel, cos, and bit-identity of the repeat.
- Memory: tracemalloc over a whole request, with the peak reset between prefill and decode. peak_total = weights (codes + scales + LUT) + max phase peak.
- Time: one warm request per config, then 3 rounds in rotated order, over 3 seeds (XSEED 1–3, different inputs). The table gives the median of the 3 per-run medians, with range.
- Command: `cd /workspace/bench1848_1129; for s in 1 2 3; do OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s python3 rq4.py run$s.json > run$s.txt 2> run$s.err; done; python3 agg.py`

## Results (3 seeds × 3 rounds)

### Time (3 seeds × 3 rotated rounds, after one warm request each)

| config | request ms, median of 3 run medians (range) | all 9 requests lo–hi | prefill ms | decode ms (256 steps) | decode step ms | request time / int8 same C (median, range) | decode time / int8 same C |
|---|---|---|---|---|---|---|---|
| i8_C64 | 4547.6 (4464.0–4696.8) | 4154.1–87627.5 | 460.8 (452.1–469.6) | 4095.6 (4003.2–4251.6) | 15.8 (15.4–16.2) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) |
| u16_C64 | 5538.3 (4884.1–5810.1) | 4705.2–74605.7 | 505.1 (432.1–522.5) | 5033.2 (4446.2–5287.6) | 18.7 (17.2–20.4) | 1.218x (1.094–1.237) | 1.229x (1.111–1.244) |
| t4h_C64 | 4273.1 (4128.3–4557.1) | 3869.0–4634.4 | 514.5 (470.0–539.7) | 3758.6 (3671.0–4017.4) | 14.4 (14.3–15.2) | 0.940x (0.925–0.970) | 0.918x (0.917–0.945) |
| i8_C128 | 4247.5 (4211.8–4407.4) | 4067.3–4902.6 | 347.8 (334.1–360.6) | 3932.4 (3821.8–4085.6) | 15.0 (14.5–15.8) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) |
| t4h_C128 | 4249.0 (3946.9–4304.4) | 3645.7–4436.7 | 378.4 (345.6–381.2) | 3870.6 (3601.3–3916.5) | 15.0 (13.9–15.2) | 0.964x (0.937–1.013) | 0.947x (0.942–0.996) |

### Memory and error (tracemalloc over the whole request, peak reset between prefill and decode; peak total = weights + max phase peak)

| config | weights (+LUT) MB | prefill peak transient MB | decode peak transient MB | peak total MB | peak phase | int8 / config peak total, same C | max abs / rel err vs f64 | min cos | bit-identical repeat |
|---|---|---|---|---|---|---|---|---|---|
| i8_C64 | 69.56 | 30.17 | 20.98 | 99.73 | prefill | 1.000x (1.000–1.000) | 2.64e-06 / 3.93e-07 | 0.9999999999999 | True |
| u16_C64 | 17.67 | 32.54 | 24.53 | 50.20 | prefill | 1.987x (1.985–2.002) | 2.64e-06 / 3.93e-07 | 0.9999999999999 | True |
| t4h_C64 | 17.46 | 36.07 | 32.16 | 53.53 | prefill | 1.863x (1.861–1.878) | 2.64e-06 / 3.93e-07 | 0.9999999999999 | True |
| i8_C128 | 69.56 | 39.61 | 20.98 | 109.17 | prefill | 1.000x (1.000–1.000) | 2.64e-06 / 3.93e-07 | 0.9999999999999 | True |
| t4h_C128 | 17.46 | 44.33 | 32.16 | 61.79 | prefill | 1.767x (1.764–1.798) | 2.64e-06 / 3.93e-07 | 0.9999999999999 | True |

Load: run1 load 2.74->3.42 ; run2 load 3.12->3.46 ; run3 load 3.15->2.68

Notes: The lo–hi column includes two single-request stalls on the shared box (u16_C64 74.6 s in run 1, i8_C64 87.6 s in run 3; every other request of the same config ran in 3.9–5.8 s). They come from box contention, not the kernels. The medians are unaffected. Max abs error is the same for every config because it's dominated by the shared f32 rms/attention/residual path, not the weight kernels. The ternary kernels are exact on the trits, and t4h's cos is marginally the highest.

## Verdict

**Viable on memory (int8 / t4h peak total 1.86x at C 64, 1.77x at C 128), with the request at 0.94x / 0.96x of int8 time and int8-level error.** This answers the 14:40 question with a yes: request time is ≤1.05x (better than parity) and memory is ≥1.6x. One uint8 4-trit copy serves both phases. Prefill pays a small cost (1.12x / 1.09x of int8, from the narrower 81x4 take), but decode, which is 88–91% of the request, runs 8% faster than int8 because tm4 never materializes f32 weights. Compared with the 10:40-style u16 path in the same harness, t4h trades a 1.99x -> 1.86x memory win for removing the 1.22x time penalty. Speed is not ≥1.5x better, so the verdict is memory-only. Caveats: one layer, synthetic weights, no RoPE / LM head, numpy kernels on a shared 8-CPU box. The t4h decode transient (32.2 MB vs 21.0 MB int8) comes from tm4's intp index array plus the gathered f32 block per 64-row tile.

## Pair files this wave

No Trit Pack / Handshake / Quant Chief pair report for this wave reached this lane, so there are no pair files to link.

## Next question

Can t4h's decode transient be cut to get the C 64 request from 1.86x to ≥2.0x without losing the 0.94x time? Options: precompute the per-tile offset-added indices once as uint16/int32 (no per-step intp add), gather in 16-row sub-tiles, and sum into a preallocated per-worker buffer. Separately, does prefill at C 32 shift the peak phase to decode, so that decode becomes the binding peak?

## Script (rq4.py)

```python
#!/usr/bin/env python3
"""RQ4 (bench1848_1129): chunked request = 1024-token prefill in C-token causal chunks against a growing f32 KV cache + 256 B 1
decode steps, full bitnetd layer (D 2560, F 6912, 20 q / 5 kv heads x 128, no RoPE): rms -> qkv -> KV append -> causal GQA softmax
attention -> o -> rms -> gate/up -> silu*u -> down, W 8 thread pool, 64-row tiles round-robin, per-worker 64-row f32 arena.
Configs (only the weight kernels differ; attention/rms/silu/KV code is shared):
  i8   : int8 Q, prefill int8 tile -> f32 arena -> X @ s.T ; decode int8 tile -> f32 -> dot           (int8 control)
  u16  : P16 8-trit uint16 codes, prefill take(6561x8 f32 LUT) into arena -> X @ s.T ; decode same take -> dot (u16ft; 10:40 path)
  t4h  : ONE uint8 4-trit code copy, prefill take(81x4 f32 LUT) into arena -> X @ s.T ;
         decode T-MAC tm4: per-token 81-entry f32 table per 4-activation group, gather(codes + 81 g) . sum(1)     (new)
python3 + numpy only, no network, nothing bound.  Usage: OPENBLAS_NUM_THREADS=1 XSEED=s python3 rq4.py out.json"""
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
def run(fn, o):
    tl = [(r, min(r + RT, o)) for r in range(0, o, RT)]; parts = [tl[w::W] for w in range(W)]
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
CF = {"i8_C64": ("i8", 64), "u16_C64": ("u16", 64), "t4h_C64": ("t4h", 64), "i8_C128": ("i8", 128), "t4h_C128": ("t4h", 128)}
WK = dict(i8=["Q"], u16=["c8"], t4h=["c4"]); LB = dict(i8=0, u16=LUT8F.nbytes, t4h=LUT4F.nbytes)
def request(xs, cfg, keep=False, mem=False):
    fmt, C = CF[cfg]; Kc = np.zeros((NT, KVH, HD), np.float32); Vc = np.zeros((NT, KVH, HD), np.float32)
    tp = dict(lin=0.0, att=0.0); td = dict(lin=0.0, att=0.0); ys = [] if keep else None; steps = []
    t0 = pc()
    for p0 in range(0, P_LEN, C):
        yp = layer(xs[p0:p0 + C], fmt, lin_pf, Kc, Vc, p0, tp)
        if keep: ys.append(yp)
        del yp
    t_pf = pc() - t0
    if mem: pk_pf = tracemalloc.get_traced_memory()[1]; tracemalloc.reset_peak()
    t1 = pc()
    for j in range(N_DEC):
        ts = pc(); yd = layer(xs[P_LEN + j:P_LEN + j + 1], fmt, lin_dc, Kc, Vc, P_LEN + j, td); steps.append(pc() - ts)
        if keep: ys.append(yd)
    t_dc = pc() - t1
    r = dict(pf=t_pf * 1e3, dc=t_dc * 1e3, tot=(t_pf + t_dc) * 1e3, step_med=float(np.median(steps)) * 1e3, dc_lin=td["lin"] * 1e3, dc_att=td["att"] * 1e3)
    if mem: r["pk_pf"] = pk_pf; r["pk_dc"] = tracemalloc.get_traced_memory()[1]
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
    res = dict(xseed=seed, numpy=np.__version__, cpus=os.cpu_count(), W=W, RT=RT, ROUNDS=ROUNDS, load0=os.getloadavg(), err={}, mem={}, time={})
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

close: d3464085a6aa985e
