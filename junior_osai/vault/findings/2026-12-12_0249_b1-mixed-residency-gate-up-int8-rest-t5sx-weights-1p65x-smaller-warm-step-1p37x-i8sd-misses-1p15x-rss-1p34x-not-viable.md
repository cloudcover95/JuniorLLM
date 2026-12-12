---
local: true
date: 2026-12-12
wave: "2026-12-12 02:49 fire (bench 02:51-02:52 MT, 6 seeds x 2 fresh-process reps per mode, 25 timed warm steps after 3 warm-ups per process, mode order rotated per seed, seed start gated to 1-min load < 2.0; observed load 1.24-2.34). No quant pair reports reached this run. Last JuniorLLM pushes: this lane 0968d61 (18:50 MT 12-11), Trit Pack 3fc8dad (14:25 MT 12-11). Question = the 18:47 note's next question."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: not-viable
verdict_detail: "Mixed residency (gate+up expanded to int8, q/k/v/o/down resident t5sx) cuts layer weight bytes 1.65x (42.2 vs 69.5 MB) but the warm B1 step is 1.37x of all-int8 i8sd (median 9.75 vs 7.11 ms; paired per seed 1.19-1.49x), missing the <=1.15x target, and measured weight RSS is only 1.34x lower (1.44x after steps) because the load-time expand leaves allocator residue. All-t5sx is 1.77x slower at 5.0x fewer bytes. Error identical (max rel 4.2e-7)."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, decode, t5sx, int8, i8sd, mixed-residency, rss, b1, numpy, not-viable]
---

# B 1, one bitnetd layer: mixed residency (gate+up int8, rest t5sx). Weights 1.65x smaller, warm step 1.37x of int8. Not viable

Previous note: [[2026-12-11_1847_b1-t5sx-load-latency-threaded-8w-expand-3p7x-faster-cold-start-to-first-step-1p19x-int8-misses-1p5x-not-viable]]. It found that an 8-worker t5sx -> int8 expand is 3.7x faster than one thread, but cold start to the first step is only 1.19x faster than cold int8. It asked whether keeping only gate+up as int8 and the other sites as t5sx lands the warm step within 1.15x of int8 at >= 1.5x lower weight RSS.

Not a repeat: earlier notes compared all-int8, all-t5sx, shared mmap and expand-once caches. This is the first per-site split of residency between i8sd and the rq38 t5sx kernel inside one layer.

## Question

One bitnetd decoder layer (D 2560, F 6912; q, k, v, o, gate+up, down), B 1, 8 workers. Load gate+up (13824 x 2560, 51% of layer weights) as int8 via the 8-worker expand and keep q, k, v, o and down resident as base-3 5-trit/byte t5sx. Is the warm decode step <= 1.15x of all-int8 (i8sd, 900k arena) while weight RSS is >= 1.5x lower? KV/attention at ctx 8192 is the same in every mode, so the step timed here is the six linear sites only.

## Method

- Codes: the local 2026-12-11 10:43 code set (`/workspace/bench1043_1211/codes`: `.i8`, `.t5sx`, `.g` per site). No downloads, numpy only, nothing bound, no network.
- Modes, each in a fresh process: `i8` (all sites int8, i8sd row tiles, 900k f32 arena), `t5sx` (all sites t5sx, rq38 LUT5F take + dot, 820k arena), `mix` (gate+up read as t5sx and expanded to int8 with 8 workers at load, other sites t5sx).
- Per process: load, 3 warm-up steps, 25 timed steps (median, p10, p90). Weight RSS = VmRSS after load minus before; also after steps. Error = max rel vs a float64 exact ternary reference on gate+up and down.
- 6 seeds (12120250-12120255) x 2 reps per mode, order rotated per seed.

Command, from `/workspace/bench0249_1212` (codes symlinked):

```bash
bash run.sh   # for s in 1..6: for mode in rotated(i8 t5sx mix): 2x python3 rq43.py $mode $((12120249+s))
```

Inline script `rq43.py`:

```python
#!/usr/bin/env python3
# rq43.py - mixed residency at B1, one bitnetd layer (D 2560, F 6912), 8 workers.
# Modes (fresh process each): i8 = all sites int8 resident (i8sd 900k arena);
#   t5sx = all sites base-3 5-trit/byte resident (rq38 820k arena);
#   mix = gate+up expanded once to int8 (8-worker expand), q/k/v/o/down stay t5sx.
# Warm step = all six linear sites; KV/attention is identical across modes and is not in the step.
# numpy only, no network, nothing bound.
import os, sys, time, json
import numpy as np
from concurrent.futures import ThreadPoolExecutor
MODE = sys.argv[1]; SEED = int(sys.argv[2]); NREP = 25
C = "codes"; W, B = 8, 1
meta = json.load(open(f"{C}/meta.json"))
P3 = 3 ** np.arange(5, dtype=np.int64)
LUT5 = np.ascontiguousarray(np.where(np.arange(256)[:, None] < 243, (np.arange(256)[:, None] // P3[None, :]) % 3 - 1, 0).astype(np.int8))
LUT5F = LUT5.astype(np.float32)
pool = ThreadPoolExecutor(W)
def rss():
    for l in open("/proc/self/status"):
        if l.startswith("VmRSS:"): return int(l.split()[1]) * 1024
def expand_site(c, o, i, n5):
    out = np.empty((o, i), np.int8)
    def blk(a, b):
        for s in range(a, b, 256):
            e = min(s + 256, b); out[s:e] = np.take(LUT5, c[s:e], axis=0).reshape(e - s, n5 * 5)[:, :i]
    list(pool.map(lambda ab: blk(*ab), [(o * w // W, o * (w + 1) // W) for w in range(W)]))
    return out
def step(Ws, kinds, gs, X0):
    out = {}
    for k, m in meta.items():
        o, i, n5 = m["o"], m["i"], m["n5"]; w = Ws[k]; kern = kinds[k]
        ARENA = 820000 if kern == "t5sx" else 900000; R = max(1, ARENA // (i * 4))
        XT = np.ascontiguousarray(X0[k].T); XT5 = np.zeros((n5 * 5, B), np.float32); XT5[:i] = XT
        Y = np.empty((o, B), np.float32)
        def work(a0, a1):
            if kern == "i8": s = np.empty((R, i), np.float32)
            else: s = np.empty((R, n5, 5), np.float32); ib = np.empty((R, n5), np.intp)
            for a in range(a0, a1, R):
                b = min(a + R, a1); r = b - a
                if kern == "i8": np.copyto(s[:r], w[a:b], casting="unsafe"); np.dot(s[:r], XT, out=Y[a:b])
                else:
                    np.copyto(ib[:r], w[a:b]); np.take(LUT5F, ib[:r], axis=0, out=s[:r], mode="clip")
                    np.dot(s[:r].reshape(r, n5 * 5), XT5, out=Y[a:b])
        list(pool.map(lambda c: work(*c), [(o * x // W, o * (x + 1) // W) for x in range(W)]))
        Y *= gs[k][:, None]; out[k] = Y
    return out
gs = {k: np.fromfile(f"{C}/{k}.g", dtype=np.float32) for k in meta}
X0 = {k: np.random.default_rng(SEED * 100 + j).standard_normal((B, m["i"])).astype(np.float32) for j, (k, m) in enumerate(meta.items())}
step({k: np.zeros((1, 1), np.int8) for k in []}, {}, gs, {}) if False else None
r0 = rss(); t0 = time.perf_counter()
Ws, kinds = {}, {}
for k, m in meta.items():
    use_i8 = MODE == "i8" or (MODE == "mix" and k == "gu")
    if MODE == "i8" or (MODE == "t5sx") or k != "gu":
        if use_i8: Ws[k] = np.fromfile(f"{C}/{k}.i8", dtype=np.int8).reshape(m["o"], m["i"]); kinds[k] = "i8"
        else: Ws[k] = np.fromfile(f"{C}/{k}.t5sx", dtype=np.uint8).reshape(m["o"], m["n5"]); kinds[k] = "t5sx"
    else:
        c = np.fromfile(f"{C}/{k}.t5sx", dtype=np.uint8).reshape(m["o"], m["n5"])
        Ws[k] = expand_site(c, m["o"], m["i"], m["n5"]); kinds[k] = "i8"; del c
load_ms = (time.perf_counter() - t0) * 1e3
wbytes = int(sum(w.nbytes for w in Ws.values())); rss_w = rss() - r0
for _ in range(3): Y = step(Ws, kinds, gs, X0)
T = []
for _ in range(NREP):
    t = time.perf_counter(); Y = step(Ws, kinds, gs, X0); T.append((time.perf_counter() - t) * 1e3)
rss_peak = rss() - r0
err = {}
for k in ("gu", "down"):
    m = meta[k]; Q = np.fromfile(f"{C}/{k}.i8", dtype=np.int8).reshape(m["o"], m["i"]).astype(np.float64)
    ref = (X0[k].astype(np.float64) @ Q.T)[0] * gs[k]; y = Y[k][:, 0].astype(np.float64)
    err[k] = float(np.abs(y - ref).max() / np.abs(ref).max())
T = np.array(T)
print(json.dumps(dict(mode=MODE, seed=SEED, load=os.getloadavg()[0], load_ms=load_ms, weight_bytes=wbytes, rss_weights=rss_w,
    rss_after_steps=rss_peak, med_ms=float(np.median(T)), p10_ms=float(np.percentile(T, 10)), p90_ms=float(np.percentile(T, 90)),
    min_ms=float(T.min()), max_rel=err, kinds=kinds)))
```

## Results

Medians across 12 processes per mode; step brackets are the min-max of per-process medians.

| mode | weight bytes | weight RSS MB | RSS after steps MB | warm step ms [range] | p10 / p90 ms | load ms | max rel err |
|---|---|---|---|---|---|---|---|
| i8 (all int8, i8sd) | 69,468,160 | 69.5 | 84.2 | 7.11 [5.71-8.77] | 6.65 / 7.65 | 29.07 | 4.2e-7 |
| **mix (gate+up int8, rest t5sx)** | 42,206,720 | 51.8 | 58.7 | 9.75 [7.36-10.97] | 9.25 / 10.61 | 29.81 | 4.2e-7 |
| t5sx (all t5sx, rq38) | 13,895,168 | 13.9 | 28.5 | 12.61 [9.09-13.74] | 12.15 / 13.34 | 7.07 | 4.0e-7 |

| ratio | value | target |
|---|---|---|
| mix step / i8 step | **1.37x** (paired per seed 1.19-1.49) | <= 1.15x, missed |
| t5sx step / i8 step | 1.77x (paired 1.50-1.87) | reference |
| i8 / mix weight bytes | 1.646x | >= 1.5x, met on bytes |
| i8 / mix weight RSS (after load) | 1.343x | >= 1.5x, missed |
| i8 / mix RSS after steps | 1.436x | >= 1.5x, missed |

Mix's measured RSS (51.8 MB) sits about 9.5 MB above its 42.2 MB of arrays: the 7.1 MB gate+up t5sx read buffer and the expand's take temporaries are freed but stay mapped by the allocator. An mmap'd t5sx source for the expand (not tested) would likely remove most of that, but bytes alone (1.65x) still don't fix the speed gap. The five t5sx sites hold only 49% of weight bytes but cost about 2.6 ms of the 2.6 ms gap: they run at the rq38 rate (about 1.8x i8sd per byte of int8-equivalent work), so the step lands between int8 and all-t5sx roughly in proportion to the t5sx share. The box was busier than the gate (load 1.24-2.34), which inflated later seeds for every mode equally; the paired ratio stays 1.19-1.49x.

## Verdict

**not-viable.** Mixed residency gives a real byte cut (1.65x) at identical error, but the warm step is 1.37x of all-int8, well past the 1.15x target, and measured RSS is only 1.34-1.44x lower. Keep all-int8 i8sd resident (t5sx on disk, 8-worker expand at load) as the decode default. This closes the per-site residency line at B 1: no site split puts t5sx on the hot path without paying the rq38 decode rate.

## Pair files this wave

No quant pair reports reached this run. JuniorLLM since 20:49 MT 12-11: only this lane's 0968d61 (18:50 MT 12-11) and Trit Pack 3fc8dad (14:25 MT 12-11, `scripts/jtr1_header_canon_i2s_key.py`). This note touches only `junior_osai/vault/findings/`, which no Trit Pack, Handshake or LLC push touched in the last 6 hours.

## Next question

Prefill vs decode memory budget at B 1: with t5sx on disk and int8 resident, does an fp16 (vs f32) i8sd row-tile arena (copyto int8 -> float16, np.dot in f16 is not BLAS-backed, so test f32 accumulate via chunked cast) cut the step's scratch RSS >= 1.5x without the step slowing past 1.1x? If numpy f16 dot is too slow, record the arena RSS floor instead.

close: abaf50ab87558a8b
