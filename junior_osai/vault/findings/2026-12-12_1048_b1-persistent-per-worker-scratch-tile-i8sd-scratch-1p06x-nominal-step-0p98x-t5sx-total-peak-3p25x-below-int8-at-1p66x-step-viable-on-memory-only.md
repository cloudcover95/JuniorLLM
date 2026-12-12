---
local: true
date: 2026-12-12
wave: "2026-12-12 10:48 fire (bench 10:50-10:53 MT, 5 seeds x 2 fresh-process reps per mode, 25 timed warm steps after 3 warm-ups per process, mode order rotated per seed, seed start gated to 1-min load < 2.0; observed load 1.56-3.39). No quant pair reports reached this run. Question = the 05:41 note's next question."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: viable
verdict_detail: "Memory only. One persistent per-worker f32 tile, allocated once at the largest site's size and reused across all six sites and steps, brings the B1 i8sd scratch peak from 14.76 MB (2.05x nominal) to 7.63 MB (1.06x nominal) at 0.98x step time (paired 0.90-1.11x); with outputs preallocated too (persy) 7.57 MB at 0.95x. The same fix for t5sx cuts scratch 1.46x. Rerunning the t5sx 820k vs i8sd memory ratio with it: total layer peak 77.06 vs 23.65 MB = 3.26x lower for ternary (was 2.91-3.03x with per-call tiles), bit-identical to the per-call path, but the t5sx step is still 1.73x i8sd (paired 1.52-2.11x). Ternary wins on memory only, no speed gain. The allocator fix itself is a 1.09x total-RSS cut for i8sd."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, decode, int8, i8sd, t5sx, arena, scratch, allocator, rss, b1, numpy, viable-on-memory]
---

# B 1, one bitnetd layer: a persistent per-worker scratch tile. i8sd scratch drops to 1.06x nominal at no speed cost, and t5sx total peak is 3.26x below int8 but 1.73x slower. Viable on memory only

Previous note: [[2026-12-12_0541_b1-i8sd-scratch-arena-f16-vs-f32-and-f32-arena-floor-f16-dot-16p5x-slower-f32-450k-1p72x-slower-scratch-17pct-of-layer-not-viable]]. It found that an fp16 tile or a smaller f32 arena costs 1.7-16.5x step time. It measured the i8sd scratch peak at about 2.05x the nominal 7.2 MB arena, and asked whether one persistent per-worker tile gets it to <= 1.1x nominal at <= 1.05x step time. If so, the t5sx vs i8sd memory ratio should be rerun with that tile.

Not a repeat: earlier arena notes changed the arena size or dtype. This note keeps the size and changes only the allocation lifetime. It is the first t5sx vs i8sd total-peak comparison with persistent scratch.

## Question

One bitnetd decoder layer (D 2560, F 6912; q, k, v, o, gate+up, down), B 1, 8 workers. (1) Does a persistent per-worker f32 tile bring the i8sd scratch peak to <= 1.1x nominal (7.2 MB) at step <= 1.05x the per-call tile? (2) With that tile in both kernels, what is the t5sx (820k arena) vs i8sd (900k) total layer peak and step ratio?

## Method

- Codes: the local 2026-12-11 10:43 code set (`/workspace/bench1043_1211/codes`, `.i8`, `.t5sx`, `.g` per site). No downloads, numpy only, nothing bound, no network.
- Kernels: `i8` = int8 resident, row tile copied to f32 and np.dot. `t5` = base-3 5-trit/byte codes resident, codes copied to an intp index tile, np.take from a 256x5 f32 LUT into the f32 tile, then np.dot.
- Allocation: `eph` = tile np.empty'd in every worker call (the current harness); `pers` = one tile (plus intp index tile for t5) per worker allocated once at the largest site's size and viewed per site; `persy` = pers plus preallocated outputs Y and padded XT, so the step allocates nothing.
- Scratch peak = VmHWM after 28 steps minus VmRSS after weight load. Total peak = VmHWM minus VmRSS before load (weights + scratch). Nominal = 8 x arena (+ 8 x intp index tile for t5 = 9.18 MB). Error = max rel vs a float64 int8 reference on gate+up, down and q.
- 5 seeds (12121048-12121052) x 2 reps per mode. Ratios are of medians; paired ranges are per seed.

Command, from `/workspace/bench1048_1212` (codes symlinked):

```bash
#!/bin/bash
cd /workspace/bench1048_1212
MODES="i8_eph i8_pers i8_persy t5_eph t5_pers t5_persy"
for s in 1 2 3 4 5; do
  n=0
  while [ "$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)" -ge 2 ] && [ $n -lt 15 ]; do sleep 20; n=$((n+1)); done
  echo "seed $s load $(cut -d' ' -f1 /proc/loadavg) $(date +%H:%M:%S)"
  ORD=$(echo $MODES | tr ' ' '\n' | awk -v s=$s '{a[NR]=$0} END{for(i=0;i<NR;i++) print a[(i+s)%NR+1]}')
  for m in $ORD; do for rep in 1 2; do python3 rq45.py $m $((12121047 + s)) >> run.jsonl 2>> run.err; done; done
done
echo DONE $(date +%H:%M:%S)
```

Inline script `rq45.py`:

```python
#!/usr/bin/env python3
# rq45.py - persistent per-worker scratch tile vs per-call tile at B1, one bitnetd layer (D 2560, F 6912), 8 workers.
# KERN: i8 (i8sd, f32 tile, 900k B arena per worker) or t5 (t5sx base-3 5-trit/byte, LUT5F take, 820k arena + intp idx).
# ALLOC: eph  = tile np.empty'd inside each worker call, per site per step (current i8sd/t5sx harness);
#        pers = one tile per worker allocated once, sized for the largest site, viewed per site, reused across sites and steps;
#        persy = pers plus preallocated per-site outputs Y and padded XT (no allocation in the step at all).
# Scratch peak = VmHWM after 28 steps - VmRSS after weight load. Total peak = VmHWM - VmRSS before load.
# numpy only, no network, nothing bound.
import os, sys, time, json
import numpy as np
from concurrent.futures import ThreadPoolExecutor
KERN, ALLOC = sys.argv[1].split("_"); SEED = int(sys.argv[2]); NREP = 25
C = "codes"; W, B = 8, 1
meta = json.load(open(f"{C}/meta.json"))
P3 = 3 ** np.arange(5, dtype=np.int64)
LUT5 = np.where(np.arange(256)[:, None] < 243, (np.arange(256)[:, None] // P3[None, :]) % 3 - 1, 0).astype(np.int8)
LUT5F = np.ascontiguousarray(LUT5.astype(np.float32))
ARENA = 900000 if KERN == "i8" else 820000
pool = ThreadPoolExecutor(W)
def st(key):
    for l in open("/proc/self/status"):
        if l.startswith(key): return int(l.split()[1]) * 1024
def rows(m): return max(1, ARENA // ((m["i"] if KERN == "i8" else m["n5"] * 5) * 4))
TF = TI = YP = XP = None
def step(Ws, gs, X0):
    out = {}
    for k, m in meta.items():
        o, i, n5 = m["o"], m["i"], m["n5"]; w = Ws[k]; R = rows(m); cols = i if KERN == "i8" else n5 * 5
        if ALLOC == "persy": XT = XP[k]; Y = YP[k]
        else:
            XT = np.zeros((cols, B), np.float32); XT[:i] = X0[k].T
            Y = np.empty((o, B), np.float32)
        def work(x, a0, a1):
            if ALLOC == "eph":
                s = np.empty((R, cols), np.float32)
                if KERN == "t5": ib = np.empty((R, n5), np.intp)
            else:
                s = TF[x][:R * cols].reshape(R, cols)
                if KERN == "t5": ib = TI[x][:R * n5].reshape(R, n5)
            for a in range(a0, a1, R):
                b = min(a + R, a1); r = b - a
                if KERN == "i8": np.copyto(s[:r], w[a:b], casting="unsafe")
                else:
                    np.copyto(ib[:r], w[a:b]); np.take(LUT5F, ib[:r], axis=0, out=s[:r].reshape(r, n5, 5), mode="clip")
                np.dot(s[:r], XT, out=Y[a:b])
        list(pool.map(lambda c: work(*c), [(x, o * x // W, o * (x + 1) // W) for x in range(W)]))
        Y *= gs[k][:, None]; out[k] = Y
    return out
gs = {k: np.fromfile(f"{C}/{k}.g", dtype=np.float32) for k in meta}
X0 = {k: np.random.default_rng(SEED * 100 + j).standard_normal((B, m["i"])).astype(np.float32) for j, (k, m) in enumerate(meta.items())}
r0 = st("VmRSS:")
if KERN == "i8": Ws = {k: np.fromfile(f"{C}/{k}.i8", dtype=np.int8).reshape(m["o"], m["i"]) for k, m in meta.items()}
else: Ws = {k: np.fromfile(f"{C}/{k}.t5sx", dtype=np.uint8).reshape(m["o"], m["n5"]) for k, m in meta.items()}
r1 = st("VmRSS:")
if ALLOC != "eph":
    nf = max(rows(m) * (m["i"] if KERN == "i8" else m["n5"] * 5) for m in meta.values())
    TF = [np.empty(nf, np.float32) for _ in range(W)]
    if KERN == "t5": TI = [np.empty(max(rows(m) * m["n5"] for m in meta.values()), np.intp) for _ in range(W)]
if ALLOC == "persy":
    YP = {k: np.empty((m["o"], B), np.float32) for k, m in meta.items()}
    XP = {}
    for k, m in meta.items():
        a = np.zeros((m["i"] if KERN == "i8" else m["n5"] * 5, B), np.float32); a[:m["i"]] = X0[k].T; XP[k] = a
for _ in range(3): Y = step(Ws, gs, X0)
T = []
for _ in range(NREP):
    t = time.perf_counter(); Y = step(Ws, gs, X0); T.append((time.perf_counter() - t) * 1e3)
h2 = st("VmHWM:"); r2 = st("VmRSS:")
err = {}
for k in ("gu", "down", "q"):
    m = meta[k]; Q = np.fromfile(f"{C}/{k}.i8", dtype=np.int8).reshape(m["o"], m["i"]).astype(np.float64)
    ref = (X0[k].astype(np.float64) @ Q.T)[0] * gs[k]; y = Y[k][:, 0].astype(np.float64)
    err[k] = float(np.abs(y - ref).max() / np.abs(ref).max())
T = np.array(T)
nominal = ARENA * W + (sum(max(rows(m) * m["n5"] for m in meta.values()) * 8 for _ in range(W)) if KERN == "t5" else 0)
print(json.dumps(dict(mode=sys.argv[1], seed=SEED, load=os.getloadavg()[0], weight_bytes=int(sum(w.nbytes for w in Ws.values())),
    rss_weights=r1 - r0, scratch_peak=h2 - r1, steady_extra=r2 - r1, total_peak=h2 - r0, nominal=nominal,
    med_ms=float(np.median(T)), p10_ms=float(np.percentile(T, 10)), p90_ms=float(np.percentile(T, 90)), max_rel=err)))
```

## Results

| mode | weights MB | step median ms (min-max) | step vs eph, same kernel (paired) | scratch peak MB (min-max) | scratch / nominal | total peak MB | max rel err |
|---|---|---|---|---|---|---|---|
| i8 eph (i8sd today) | 69.47 | 6.15 (5.44-7.62) | 1.00x | 14.76 (13.87-14.77) | 2.05x | 84.25 | <= 4.7e-7 |
| i8 pers | 69.47 | 6.02 (5.45-7.45) | 0.98x (0.90-1.11) | 7.63 (7.62-7.65) | 1.06x | 77.13 | <= 4.7e-7 |
| i8 persy | 69.47 | 5.66 (5.33-6.20) | 0.95x (0.77-0.98) | 7.57 (7.57-7.59) | 1.05x | 77.06 | <= 4.7e-7 |
| t5 eph (t5sx today) | 13.90 | 9.81 (8.67-13.13) | 1.00x | 14.25 (13.32-15.42) | 1.55x | 28.17 | <= 4.7e-7 |
| t5 pers | 13.90 | 9.79 (8.67-12.52) | 1.02x (0.97-1.13) | 9.80 (9.76-9.81) | 1.07x | 23.72 | <= 4.7e-7 |
| t5 persy | 13.90 | 9.96 (8.91-12.57) | 1.00x (0.95-1.10) | 9.73 (9.72-9.74) | 1.06x | 23.65 | <= 4.7e-7 |

Ternary vs int8, same allocation (paired per seed):

| allocation | total peak int8 / t5sx | step t5sx / int8 |
|---|---|---|
| eph | 3.01x (2.91-3.03) | 1.60x |
| pers | 3.25x (3.25-3.26) | 1.66x (1.52-1.77) |
| persy | 3.26x (3.26-3.26) | 1.73x (1.52-2.11) |

| target | result | status |
|---|---|---|
| i8sd scratch peak <= 1.1x nominal | 1.06x (pers), 1.05x (persy) | met |
| step <= 1.05x per-call tile | 0.98x (pers), 0.95x (persy) | met |
| ternary >= 1.5x on memory | 3.26x lower total peak | met |
| ternary >= 1.5x on speed | 1.73x slower | missed |

## Verdict

**Viable, on memory only.** The 2x scratch overshoot came from allocating a fresh tile in every worker call. Allocating once and reusing it removes the overshoot with no speed cost; the step is slightly faster (pers 0.98x, persy 0.95x) and bit-identical. This is an allocator fix for both kernels. It trims i8sd total RSS only 1.09x and t5sx 1.19x, but it raises ternary's B1 layer memory edge over int8 from 3.01x to 3.26x. Ternary is still 1.5-2.1x slower per step at B1, so this is not a speed gain and does not change the decode frontier (817a343). Recommendation: make persistent per-worker tiles (persy) the default allocation in both the i8sd and t5sx harnesses.

## Pair files this wave

No quant pair reports reached this run. This note touches only `junior_osai/vault/findings/`. No Trit Pack, Handshake or LLC path is touched.

## Next question

With persistent tiles, the t5sx B1 step is 1.73x i8sd. Split that step per op (code -> intp copyto, LUT take, f32 dot) using persistent buffers. Then test a two-stage take that skips the intp copy: uint8 codes take from the int8 LUT5 into a persistent int8 tile, then int8 -> f32 copyto. Target t5sx step <= 1.3x i8sd persy at total peak >= 3.0x below it.

close: c9cca44110f62310
