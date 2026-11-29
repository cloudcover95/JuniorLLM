---
local: true
date: 2026-11-29
wave: "2026-11-29 14:40 fire (fired 14:43 MT, ran ~14:44–14:55 MT; no Trit Pack / Handshake / Quant Chief pair report for this wave reached this lane; Quant Chief has named no eligible item: builders idle, ROADMAP.md / BETA_TO_OS.md exhausted)"
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: "viable on memory, near parity on speed (B 1 decode through all seven full-bitnetd-layer linears, W 8 pool, 64-row tiles). A T-MAC-style activation LUT on 4-trit uint8 codes (tm4: per token, an 81-entry f32 table per 4-activation group, then gather + row sum) has peak total int8 / tm4 of 2.98x (83.83 vs 28.09 MB, range 2.95–3.02x over 3 seeds) and runs at 0.962x of int8 speed (14.27 vs 13.74 ms, range 0.951–0.972x). That is 1.28x faster than the earlier u16ft kernel (P16 8-trit codes -> 6561 x 8 f32 LUT take -> dot, 18.27 ms), with less error (max abs 8.97e-7 vs 2.26e-6 vs float64). The ≤1.0x speed target is missed by about 4%. 8-trit tables indexed by the P16 uint16 codes (6561 entries per group, 8.4 MB per token) are 2.5–2.6x slower than int8 and use more memory than tm4 (1.84x), so they're not worth it."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, decode, b1, t-mac, activation-lut, lut, four-trit-pack, eight-trit-pack, base-3, uint8, uint16, gather, thread-pool, tracemalloc, peak-memory, int8-control, int8, numpy, viable]
---

# T-MAC 4-trit activation LUT (81-entry tables) for B 1 decode: peak total int8 / tm4 is 2.98x at 0.96x of int8 speed, 1.28x faster than u16ft. Viable on memory; speed misses ≤1.0x by ~4%

Previous note: [[2026-11-29_1040_64-row-subranges-u16-take-straight-into-f32-c64-chunks-chunked-request-peak-total-int8-over-u16-1p69x-c128-1p89x-c64-viable-on-memory-request-1p14-1p35x-slower]]. It got the chunked request to 1.69x (C 128) / 1.89x (C 64) peak memory, but the request was still 1.14–1.35x slower than int8 because the u16 weight kernel expands codes to f32 before the dot. Its next question was an activation LUT for single-token decode (81 sums per 4-trit group), targeting ≤1.0x time while keeping ≥1.5x memory. The 11-25 05:45 note benchmarked a base-3 T5 243-entry B-table kernel against LUT expand at B 1–32, but it didn't use 4-trit uint8 codes, it didn't try 8-trit tables indexed directly by the P16 codes, and it didn't compare against u16ft. So this is not a repeat.

## Question

For one B 1 decode token through all seven linears of the full bitnetd layer (q 2560x2560, k/v 640x2560, o 2560x2560, gate/up 6912x2560, down 2560x6912; 69.5 M trits), can an activation-side LUT avoid expanding weights to f32 and match int8 speed while keeping ≥1.5x peak-memory? Compared: i8d (int8 64-row tile -> f32 -> dot, the int8 control), u16ft (the existing P16 6561x8 f32 LUT take -> dot), tm4 (uint8 4-trit codes plus a per-token 81-entry table per group), and tm8r / tm8c (P16 uint16 codes indexing a per-token 6561-entry table per 8-trit group built from two 4-trit tables, with row-major and group-major code layouts).

## Method

- Box: 8 CPUs, numpy 2.5.4, OPENBLAS_NUM_THREADS=1, ThreadPoolExecutor(8). 64-row tiles are dealt round-robin to the 8 workers. Nothing is bound, there's no network, and it's python3 + numpy only with no installs. The box is shared, so ratios are taken within a run.
- Weights: seeded synthetic ternary (rng 1234) with per-row f32 scales. Codes are packed and asserted to round-trip exactly to the trits: 8-trit base-3 uint16 (P16) and 4-trit base-3 uint8. Both are 2 bits/trit.
- tm4: T = x.reshape(-1,4) @ TRIT4.T (G x 81 f32) per token. Then per tile, y = take(T.ravel(), codes + g*81).sum(1) * scale. tm8: T8[g, lo + 81*hi] = T4[2g, lo] + T4[2g+1, hi].
- Error is measured against a float64 reference of the same trits and scales. Each kernel is run twice and checked for bit-identical output. Memory is weights (codes + scales, plus the LUT for u16ft) plus the tracemalloc peak of one layer call. Time is 21 rounds per seed with the kernel order rotated each round, over 3 seeds (XSEED 1–3), after warmup.
- Command: `cd /workspace/bench1440_1129; for s in 1 2 3; do OPENBLAS_NUM_THREADS=1 REPS=21 XSEED=$s python3 tlut.py run$s.json > run$s.txt 2> run$s.err; done; python3 agg.py`

## Results (3 seeds × 21 rounds)

| kernel | layer ms, median of 3 run medians (range) | all 63 reps lo–hi | speed vs i8d (int8/kernel), median (range) | speed vs u16ft | weights+LUT MB | peak transient MB | peak total MB | int8 / kernel peak total | max abs / rel err vs f64 | bit-identical repeat |
|---|---|---|---|---|---|---|---|---|---|---|
| i8d | 13.74 (13.56–13.83) | 12.35–21.23 | 1.000x (1.000–1.000) | 1.330x | 69.56 | 14.27 | 83.83 | 1.000x (1.000–1.000) | 2.26e-06 / 3.87e-07 | True |
| u16ft | 18.27 (18.24–18.39) | 16.68–20.65 | 0.752x (0.737–0.758) | 1.000x | 17.67 | 17.81 | 35.48 | 2.363x (2.363–2.487) | 2.26e-06 / 3.87e-07 | True |
| tm4 | 14.27 (14.22–14.29) | 13.16–27.50 | 0.962x (0.951–0.972) | 1.283x | 17.46 | 10.63 | 28.09 | 2.984x (2.950–3.020) | 8.97e-07 / 1.56e-07 | True |
| tm8r | 34.26 (34.21–34.71) | 32.27–40.78 | 0.398x (0.396–0.401) | 0.533x | 17.46 | 28.00 | 45.46 | 1.844x (1.840–1.844) | 8.09e-07 / 1.71e-07 | True |
| tm8c | 35.45 (35.34–36.05) | 33.56–45.36 | 0.384x (0.384–0.388) | 0.515x | 17.46 | 28.10 | 45.56 | 1.840x (1.840–1.844) | 5.98e-06 / 9.99e-07 | True |

Load: run1 load 0.78->0.96 ; run2 load 0.96->0.96 ; run3 load 1.21->1.83

## Verdict

**Viable on memory (2.98x lower peak total than int8, at 0.96x of int8 speed and lower error).** tm4 is the first ternary kernel in this lane to get B 1 decode within 4% of the int8 control while keeping the 2-bit weight footprint. It is also 1.28x faster than u16ft, the kernel the chunked-request notes have been using. The speed bar (≥1.5x) is not met, and neither is the ≤1.0x target. 8-trit tables (tm8r/tm8c) are not worth it: building an 8.4 MB table per token and gathering from it costs 2.5–2.6x. Caveats: this measures the linears only, with no attention or KV, at B 1, on synthetic weights. The T-MAC gather cost grows with B, while int8's dot amortizes across rows, so tm4 is a decode-only kernel.

## Pair files this wave

No Trit Pack / Handshake / Quant Chief pair report for this wave reached this lane, so there are no pair files to link.

## Next question

Put tm4 into the chunked request from [[2026-11-29_1040_64-row-subranges-u16-take-straight-into-f32-c64-chunks-chunked-request-peak-total-int8-over-u16-1p69x-c128-1p89x-c64-viable-on-memory-request-1p14-1p35x-slower]], using tm4 for the 256 B 1 decode steps and the 64-row-SR into-f32 u16 kernel for prefill, sharing one uint8 4-trit weight copy. Does the request time ratio drop from 1.14x to ≤1.05x while peak total stays ≥1.6x? Also, does a uint16 intp-free gather (precomputed int32 offsets per tile) cut tm4's 10.6 MB transient further?

## Script (tlut.py)

```python
# bench1440_1129/tlut.py — B1 decode, full bitnetd layer linears (q,k,v,o,gate,up,down), W8 pool.
# Kernels: i8d (int8 tile->f32->dot), u16ft (P16 8-trit codes -> 6561x8 f32 LUT take -> dot),
# tm4 (T-MAC: 4-trit uint8 codes, per-token 81-entry activation table per group, gather+sum),
# tm8c (T-MAC: P16 uint16 codes, per-token 6561-entry table per 8-trit group, group-major codes),
# tm8r (same, row-major codes). python3 + numpy only, no network.
import os, sys, json, time, tracemalloc
import numpy as np
from concurrent.futures import ThreadPoolExecutor
pc = time.perf_counter
D, F, HQ, HKV, HD = 2560, 6912, 20, 5, 128
SITES = dict(q=(HQ*HD, D), k=(HKV*HD, D), v=(HKV*HD, D), o=(D, HQ*HD), gate=(F, D), up=(F, D), down=(D, F))
W = 8; RT = 64; REPS = int(os.environ.get("REPS", "15"))
seed = int(os.environ.get("XSEED", "1")); rng = np.random.default_rng(1234)
P3 = 3 ** np.arange(8, dtype=np.int64)
TRIT8 = ((np.arange(6561)[:, None] // P3[None, :]) % 3 - 1).astype(np.int8)        # 6561 x 8
LUT16F = np.ascontiguousarray(TRIT8.astype(np.float32))                               # 209,952 B
TRIT4 = ((np.arange(81)[:, None] // P3[None, :4]) % 3 - 1).astype(np.float32)        # 81 x 4
M = {}
for k, (o, i) in SITES.items():
    t = rng.integers(-1, 2, size=(o, i), dtype=np.int8); g = (rng.random(o).astype(np.float32) * 0.02 + 0.01)
    c8 = ((t.reshape(o, i // 8, 8).astype(np.int64) + 1) * P3).sum(-1).astype(np.uint16)
    c4 = ((t.reshape(o, i // 4, 4).astype(np.int64) + 1) * P3[:4]).sum(-1).astype(np.uint8)
    assert np.array_equal(TRIT8[c8].reshape(o, i), t) and np.array_equal(TRIT4[c4].reshape(o, i).astype(np.int8), t)
    M[k] = dict(t=t, Q=t.copy(), g=g, c8=c8, c8T=np.ascontiguousarray(c8.T), c4=c4, o=o, i=i)
for k in M: del M[k]["t"]
OFF8 = {i: (np.arange(i // 8, dtype=np.int64) * 6561) for i in (D, F)}
OFF4 = {i: (np.arange(i // 4, dtype=np.int64) * 81) for i in (D, F)}
pool = ThreadPoolExecutor(W)
def tiles(o): return [(r, min(r + RT, o)) for r in range(0, o, RT)]
def run(fn, o):
    tl = tiles(o); n = len(tl); parts = [tl[w::W] for w in range(W)]
    list(pool.map(lambda p: [fn(a, b) for a, b in p], parts))
def k_i8d(m, x, y):
    def f(a, b): y[a:b] = (m["Q"][a:b].astype(np.float32) @ x) * m["g"][a:b]
    run(f, m["o"])
def k_u16ft(m, x, y):
    i = m["i"]
    def f(a, b):
        s = np.take(LUT16F, m["c8"][a:b], axis=0, mode="clip").reshape(b - a, i)
        y[a:b] = (s @ x) * m["g"][a:b]
    run(f, m["o"])
def tab4(x):  # (G4, 81)
    return (x.reshape(-1, 4) @ TRIT4.T).astype(np.float32)
def tab8(x):  # (G8, 6561) from two 4-trit tables: code = lo + 81*hi
    t4 = tab4(x).reshape(-1, 2, 81)
    return (t4[:, 0, None, :] + t4[:, 1, :, None]).reshape(-1, 6561)
def k_tm4(m, x, y):
    T = tab4(x).ravel(); off = OFF4[m["i"]]
    def f(a, b):
        y[a:b] = np.take(T, m["c4"][a:b] + off[None, :]).sum(1) * m["g"][a:b]
    run(f, m["o"])
def k_tm8r(m, x, y):
    T = tab8(x).ravel(); off = OFF8[m["i"]]
    def f(a, b):
        y[a:b] = np.take(T, m["c8"][a:b] + off[None, :]).sum(1) * m["g"][a:b]
    run(f, m["o"])
def k_tm8c(m, x, y):
    T = tab8(x).ravel(); off = OFF8[m["i"]]
    def f(a, b):
        y[a:b] = np.take(T, m["c8T"][:, a:b] + off[:, None]).sum(0) * m["g"][a:b]
    run(f, m["o"])
KER = dict(i8d=k_i8d, u16ft=k_u16ft, tm4=k_tm4, tm8r=k_tm8r, tm8c=k_tm8c)
WB = dict(i8d=["Q"], u16ft=["c8"], tm4=["c4"], tm8r=["c8"], tm8c=["c8T"])
LUTB = dict(i8d=0, u16ft=LUT16F.nbytes, tm4=0, tm8r=0, tm8c=0)
xr = np.random.default_rng(seed * 100 + 7)
X = {i: xr.standard_normal(i).astype(np.float32) for i in (D, F)}
def layer(kn):
    out = {}
    for s, m in M.items():
        y = np.empty(m["o"], np.float32); KER[kn](m, X[m["i"]], y); out[s] = y
    return out
REF = {s: (m["Q"].astype(np.float64) @ X[m["i"]].astype(np.float64)) * m["g"] for s, m in M.items()}
res = dict(xseed=seed, numpy=np.__version__, cpus=os.cpu_count(), W=W, RT=RT, REPS=REPS, load0=os.getloadavg(), err={}, mem={}, time={})
for kn in KER:
    o = layer(kn); o2 = layer(kn)
    mab = max(float(np.abs(o[s] - REF[s]).max()) for s in M); rel = max(float(np.abs(o[s] - REF[s]).max() / np.abs(REF[s]).max()) for s in M)
    res["err"][kn] = dict(mab=mab, rel=rel, identical=all(np.array_equal(o[s], o2[s]) for s in M)); print("err", kn, res["err"][kn], flush=True)
for kn in KER:
    tracemalloc.start(); layer(kn); pk = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    wb = sum(M[s][f].nbytes + M[s]["g"].nbytes for s in M for f in WB[kn]) + LUTB[kn]
    res["mem"][kn] = dict(weights=wb, peak_transient=pk, peak_total=wb + pk); print("mem", kn, res["mem"][kn], flush=True)
for kn in KER: layer(kn)
tm = {kn: [] for kn in KER}; ks = list(KER)
for r in range(REPS):
    for kn in ks[r % len(ks):] + ks[:r % len(ks)]:
        t0 = pc(); layer(kn); tm[kn].append((pc() - t0) * 1e3)
for kn in KER:
    v = tm[kn]; res["time"][kn] = dict(med=float(np.median(v)), lo=min(v), hi=max(v), all=v)
    print("time", kn, f"{np.median(v):.2f} [{min(v):.2f}-{max(v):.2f}] ms", flush=True)
res["load1"] = os.getloadavg()
json.dump(res, open(sys.argv[1], "w"), indent=1)
```

close: 9694ea1ccdc685b2
