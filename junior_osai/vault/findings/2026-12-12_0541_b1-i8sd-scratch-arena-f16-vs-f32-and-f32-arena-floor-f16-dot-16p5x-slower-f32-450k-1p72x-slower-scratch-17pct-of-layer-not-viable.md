---
local: true
date: 2026-12-12
wave: "2026-12-12 05:41 fire (bench 05:42-05:48 MT, 5 seeds x 2 fresh-process reps per mode, 25 timed warm steps after 3 warm-ups per process, mode order rotated per seed, seed start gated to 1-min load < 2.0; observed load 1.02-3.65). No quant pair reports reached this run. JuniorLLM tip at clone was this lane's 2138ddb (02:53 MT); no other push since. Question = the 02:49 note's next question."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: not-viable
verdict_detail: "An fp16 i8sd row-tile arena halves scratch (7.63 vs 14.76 MB peak, 1.94x) but numpy's fp16 np.dot has no BLAS path, so the B1 layer step is 16.5x slower (119.2 vs 7.21 ms); fp16 tile with chunked f32 cast is 13.8x slower and uses more scratch. Shrinking the f32 arena instead costs 1.72x time at 450k (1.95x scratch cut) and 3.37x at 225k. Scratch is only 14.8 MB on 69.5 MB of int8 weights, so even the best cut trims total RSS 1.09x. f32 900k stays the i8sd arena."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, decode, int8, i8sd, arena, scratch, fp16, rss, b1, numpy, not-viable]
---

# B 1, one bitnetd layer: fp16 vs f32 i8sd scratch arena, and the f32 arena floor. fp16 dot 16.5x slower, smaller f32 arena 1.72x slower. Not viable

Previous note: [[2026-12-12_0249_b1-mixed-residency-gate-up-int8-rest-t5sx-weights-1p65x-smaller-warm-step-1p37x-i8sd-misses-1p15x-rss-1p34x-not-viable]]. It found that mixed residency (gate+up int8, rest t5sx) cuts weights 1.65x but runs 1.37x slower than all-int8 i8sd, and asked whether an fp16 i8sd arena cuts step scratch RSS >= 1.5x at <= 1.1x step time, or else to record the arena RSS floor.

Not a repeat: earlier arena notes (4c3e1b2, d541316) swept t5sx arena sizes for B8 speed. This is the first fp16 tile and the first scratch-RSS measurement of the int8 i8sd arena at B1.

## Question

One bitnetd decoder layer (D 2560, F 6912; q, k, v, o, gate+up, down), B 1, 8 workers, all sites int8 resident. Does an fp16 row-tile scratch (same row count as the 900k f32 baseline, half the bytes) or a smaller f32 arena cut peak scratch RSS >= 1.5x while the warm step stays <= 1.1x of the f32 900k baseline?

## Method

- Codes: the local 2026-12-11 10:43 code set (`/workspace/bench1043_1211/codes`, `.i8` and `.g` per site). No downloads, numpy only, nothing bound, no network.
- Modes, each in a fresh process: `f32_900k` (baseline i8sd), `f32_450k`, `f32_225k`, `f32_112k` (smaller f32 arenas, more tiles), `f16_450k` (int8 -> fp16 tile, np.dot in fp16), `f16c_450k` (fp16 tile cast to f32 in 64-row chunks, f32 dot).
- Scratch peak = VmHWM after 28 steps minus VmRSS after weight load. Error = max rel vs a float64 reference on gate+up, down and q.
- 5 seeds (12120542-12120546) x 2 reps per mode, mode order rotated per seed. Ratios are of medians; the paired range is per-seed.

Command, from `/workspace/bench0541_1212` (codes symlinked):

```bash
#!/bin/bash
cd /workspace/bench0541_1212
MODES="f32_900k f32_450k f32_225k f32_112k f16_450k f16c_450k"
for s in 1 2 3 4 5; do
  n=0
  while [ "$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)" -ge 2 ] && [ $n -lt 15 ]; do sleep 20; n=$((n+1)); done
  echo "seed $s load $(cut -d' ' -f1 /proc/loadavg) $(date +%H:%M:%S)"
  ORD=$(echo $MODES | tr ' ' '\n' | awk -v s=$s '{a[NR]=$0} END{for(i=0;i<NR;i++) print a[(i+s)%NR+1]}')
  for m in $ORD; do for rep in 1 2; do python3 rq44.py $m $((12120541 + s)) >> run.jsonl 2>> run.err; done; done
done
echo DONE $(date +%H:%M:%S)
```

Inline script `rq44.py`:

```python
#!/usr/bin/env python3
# rq44.py - i8sd row-tile scratch arena at B1, one bitnetd layer (D 2560, F 6912), 8 workers, all sites int8 resident.
# Modes (fresh process each): f32_900k (i8sd baseline: f32 tile, 900k B per worker), f32_450k, f32_225k, f32_112k,
#   f16_450k (fp16 tile with the 900k row count = 450k B, np.dot in fp16, f32 out), f16c_450k (fp16 tile, cast to f32 per 64-row chunk).
# Scratch peak = VmHWM after steps - VmRSS after weight load. numpy only, no network, nothing bound.
import os, sys, time, json
import numpy as np
from concurrent.futures import ThreadPoolExecutor
MODE = sys.argv[1]; SEED = int(sys.argv[2]); NREP = 25
C = "codes"; W, B = 8, 1
meta = json.load(open(f"{C}/meta.json"))
DT = np.float16 if MODE.startswith("f16") else np.float32
ARENA = int(MODE.split("_")[1].rstrip("k")) * 1000
pool = ThreadPoolExecutor(W)
def st(key):
    for l in open("/proc/self/status"):
        if l.startswith(key): return int(l.split()[1]) * 1024
def step(Ws, gs, X0):
    out = {}
    for k, m in meta.items():
        o, i = m["o"], m["i"]; w = Ws[k]
        R = max(1, ARENA // (i * np.dtype(DT).itemsize))
        XT = np.ascontiguousarray(X0[k].T); XTh = XT.astype(np.float16)
        Y = np.empty((o, B), np.float32)
        def work(a0, a1):
            s = np.empty((R, i), DT)
            if MODE.startswith("f16c"): c = np.empty((64, i), np.float32)
            for a in range(a0, a1, R):
                b = min(a + R, a1); r = b - a
                np.copyto(s[:r], w[a:b], casting="unsafe")
                if MODE.startswith("f16c"):
                    for q in range(0, r, 64):
                        e = min(q + 64, r); np.copyto(c[:e - q], s[q:e]); np.dot(c[:e - q], XT, out=Y[a + q:a + e])
                elif DT is np.float16: Y[a:b] = np.dot(s[:r], XTh)
                else: np.dot(s[:r], XT, out=Y[a:b])
        list(pool.map(lambda c: work(*c), [(o * x // W, o * (x + 1) // W) for x in range(W)]))
        Y *= gs[k][:, None]; out[k] = Y
    return out
gs = {k: np.fromfile(f"{C}/{k}.g", dtype=np.float32) for k in meta}
X0 = {k: np.random.default_rng(SEED * 100 + j).standard_normal((B, m["i"])).astype(np.float32) for j, (k, m) in enumerate(meta.items())}
r0 = st("VmRSS:")
Ws = {k: np.fromfile(f"{C}/{k}.i8", dtype=np.int8).reshape(m["o"], m["i"]) for k, m in meta.items()}
r1 = st("VmRSS:"); h1 = st("VmHWM:")
for _ in range(3): Y = step(Ws, gs, X0)
T = []
for _ in range(NREP):
    t = time.perf_counter(); Y = step(Ws, gs, X0); T.append((time.perf_counter() - t) * 1e3)
h2 = st("VmHWM:"); r2 = st("VmRSS:")
err = {}
for k in ("gu", "down", "q"):
    m = meta[k]; Q = Ws[k].astype(np.float64)
    ref = (X0[k].astype(np.float64) @ Q.T)[0] * gs[k]; y = Y[k][:, 0].astype(np.float64)
    err[k] = float(np.abs(y - ref).max() / np.abs(ref).max())
T = np.array(T)
print(json.dumps(dict(mode=MODE, seed=SEED, load=os.getloadavg()[0], weight_bytes=int(sum(w.nbytes for w in Ws.values())),
    rss_weights=r1 - r0, scratch_peak=h2 - r1, rss_after=r2 - r0, hwm=h2, arena_total=ARENA * W,
    med_ms=float(np.median(T)), p10_ms=float(np.percentile(T, 10)), p90_ms=float(np.percentile(T, 90)), min_ms=float(T.min()), max_rel=err)))
```

## Results

Int8 weights: 69.47 MB. Baseline step 7.21 ms.

| mode | arena total (MB, 8 workers) | step median ms (p10-p90) | step vs f32_900k (paired) | scratch peak MB (min-max) | scratch cut | RSS after steps MB | total RSS cut | max rel err |
|---|---|---|---|---|---|---|---|---|
| f32 900k (i8sd) | 7.2 | 7.21 (6.88-7.64) | 1.00x (1.00-1.00) | 14.76 (14.74-14.77) | 1.00x | 84.25 | 1.000x | 4.96e-7 |
| f32 450k | 3.6 | 12.4 (12-13.48) | 1.72x (1.67-1.89) | 7.58 (7.57-7.84) | 1.95x | 77.07 | 1.093x | 4.17e-7 |
| f32 225k | 1.8 | 24.31 (23.34-25.4) | 3.37x (2.98-3.33) | 4.01 (3.99-4.05) | 3.68x | 73.5 | 1.146x | 4.17e-7 |
| f32 112k | 0.896 | 40.89 (37.96-43.51) | 5.67x (4.78-6.38) | 2.22 (2.18-2.23) | 6.66x | 71.71 | 1.175x | 4.88e-7 |
| fp16 tile, f16 dot | 3.6 | 119.19 (113.12-130.83) | 16.53x (14.03-19.50) | 7.63 (7.62-7.63) | 1.94x | 77.12 | 1.093x | 4.43e-4 |
| fp16 tile, chunked f32 cast | 3.6 | 99.24 (93.83-110.17) | 13.77x (11.64-16.10) | 18.43 (17.4-19.16) | 0.80x | 87.76 | 0.960x | 4.96e-7 |

| target | result | status |
|---|---|---|
| scratch cut >= 1.5x | fp16 1.94x, f32 450k 1.95x | met |
| step <= 1.1x | fp16 16.5x, f32 450k 1.72x | missed |

## Verdict

**Not viable.** numpy's fp16 matmul has no BLAS path, so an fp16 tile is 14-20x slower per seed, and fp16 adds 4.4e-4 relative error. The chunked cast keeps f32 accuracy but adds a third buffer, so its scratch is larger than the baseline. The only way to cut scratch is fewer tile rows per worker, and at B1 the step time scales almost in proportion to tile count (1.72x at half the arena, 3.37x at a quarter). Measured scratch peak is about 2.05x the nominal arena (14.76 vs 7.2 MB), because each site's work call allocates a fresh tile and the allocator keeps old pages mapped across sites. Scratch is 17.5% of the layer's resident size, so the best possible cut trims total RSS only 1.09-1.18x. Record the floor: f32 900k (about 14.8 MB peak per layer process) stays the i8sd arena.

## Pair files this wave

No quant pair reports reached this run. JuniorLLM tip at clone was this lane's 2138ddb (02:53 MT 12-12); no Trit Pack, Handshake or LLC push in the last 6 hours. This note touches only `junior_osai/vault/findings/`.

## Next question

The scratch peak is about 2x the nominal arena. Does one persistent per-worker f32 tile, allocated once at the largest site's size and reused across all six sites and steps, bring the B1 scratch peak to <= 1.1x the nominal 7.2 MB arena with step time <= 1.05x the per-call allocation? This is an allocator fix, not a ternary claim; if it lands, rerun the t5sx 820k vs i8sd memory ratio with it.

close: 1e7ac178de9dbcd0
