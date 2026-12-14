---
local: true
date: 2026-12-14
wave: "2026-12-14 05:46 fire (bench 05:47-06:05 MT, 5 seeds x layer counts 1/2/4/8 x cold/warm x 3 modes = 120 fresh processes, mode order alternated per seed, seed start gated to 1-min load < 2.0; observed load 1.34-5.60). No quant pair reports reached this run. JuniorLLM tip at clone time: 92201ad (this lane, 12-14 02:53 MT); nothing newer, no path overlap. Question = the 02:48 note's next question."
roadmap_item: "JuniorLLM docs/BETA_TO_OS.md Live beta step 2: juniorctl ask (one request: load + prefill + decode) / JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767"
verdict: not-viable
verdict_detail: "Target (whole-process peak >= 1.5x below all-int8 i8sd at request wall <= 1.1x, cold and warm, err <= 1e-6) missed. Scaling layers does dilute the fixed arena, but t5m (gu int8, rest t5sx) adds 49.07 MB peak per layer vs 69.47 MB for i8, so its peak cut climbs 1.114x -> 1.224x -> 1.291x -> 1.343x (1/2/4/8 layers) toward a ceiling of 1.42x and never reaches 1.5x. Its wall is 1.096-1.153x cold and 1.157-1.244x warm. t5f cuts peak 1.79x -> 3.67x but runs 1.28-1.44x i8 wall from the slower B1 decode step."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, juniorctl, end-to-end, multi-layer, shared-arena, cold-start, fadvise, prefill, decode, t5sx, t5f, mixed-residency, int8, i8sd, process-peak, numpy, not-viable]
---

# A juniorctl ask request across 1/2/4/8 bitnetd layers with one shared arena: the t5m peak cut plateaus at 1.34x at 8 layers, heading for a 1.42x ceiling, so it never reaches 1.5x. t5f cuts 3.67x but at 1.30x i8sd wall. Not viable

Previous note: [[2026-12-14_0248_cold-b1-juniorctl-ask-request-load-b512-prefill-64-decode-t5m-mixed-1p11x-lower-peak-at-1p09x-cold-t5f-1p79x-at-1p29x-i8sd-not-viable]]. On one layer it found that about 53 MB of fixed arena per process diluted the weight savings: t5m cut peak only 1.11x, and t5f 1.79x at 1.29x wall. It asked whether scaling to 4 layers with one shared arena and tile set lets t5m cross 1.5x, and at what layer count.

Not a repeat: every earlier request-level note used a single layer. This note measures the layer scaling directly and finds where (or whether) t5m crosses 1.5x.

## Question

With the X/Y arena, the 8 per-worker tiles and the index tiles shared across all layers, does t5m reach a whole-process peak >= 1.5x below all-int8 i8sd at request wall <= 1.1x, cold and warm, err <= 1e-6? At which layer count does it cross? How does t5f compare?

## Method

- Request shape as in rq52: load all layers' weights, then B512 prefill over every site of every layer (q k v o gu down; D 2560, F 6912), then 64 B1 decode steps, each over every site of every layer. Linear sites only; attention and KV are the same in every mode. 8 workers, BLAS 1 thread per call, numpy only, no network, nothing bound.
- Each layer is a separate on-disk copy (layers/L1..L7 are byte copies of the 12-11 codes), so cold runs really read L x the bytes. posix_fadvise DONTNEED on cold runs; full pre-read on warm runs.
- One arena and tile set sized once for the widest site and shared by every layer. Peak = VmHWM - RSS before load. Error checked against an f64 int8 reference on the last layer's gu/down/q decode output and on layer 0's gu prefill.
- Modes: i8 = all-int8 i8sd; t5m = all t5sx read, gu of every layer expanded to resident int8 by 8 workers after the read; t5f = all packed t5sx, LUT-take kernel everywhere.
- 5 seeds, each running every mode in a fresh process per (layers, temp). Mode order alternated per seed.

Command (bench dir /workspace/bench0546_1214; codes -> /workspace/bench1043_1211/codes):

```bash
#!/bin/bash
cd /workspace/bench0546_1214
for s in 1 2 3 4 5; do
  n=0
  while [ "$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)" -ge 2 ] && [ $n -lt 15 ]; do sleep 20; n=$((n+1)); done
  echo "seed $s load $(cut -d' ' -f1 /proc/loadavg) $(date +%H:%M:%S)"
  if [ $((s % 2)) -eq 1 ]; then ORD="i8 t5m t5f"; else ORD="t5f t5m i8"; fi
  for L in 1 2 4 8; do for t in cold warm; do for m in $ORD; do python3 rq53.py $m $t $((12140546 + s)) $L >> run.jsonl 2>> run.err; done; done; done
done
echo DONE $(date +%H:%M:%S)
```

Script rq53.py (rq52.py with a layer loop, inline for repeatability):

```python
#!/usr/bin/env python3
# rq53.py - rq52 scaled to NL bitnetd layers (distinct on-disk copies per layer), one shared X/Y arena + tile set across layers;
# one cold/warm juniorctl-ask-shaped request per bitnetd layer stack (D 2560, F 6912; q k v o gu down), 8 workers,
# persistent per-worker tiles, BLAS 1 thread/call. Request = load weights + B512 prefill (1x512 flat shared X/Y arena)
# + 64 B1 decode steps. Linear sites only (no attention/KV; identical for every mode).
# argv: MODE(i8|t5m|t5f) TEMP(cold|warm) SEED NL
#   i8 : all-int8 i8sd (read .i8, 900k-float arena tiles, int8->f32 copyto + dot)
#   t5m: 12-11 mixed residency: read all .t5sx, 8-worker expand gu -> resident int8 at load; gu on i8 kernel, rest t5f (LUT take)
#   t5f: all packed-resident t5sx, t5f kernel everywhere (820k arena)
import os, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import time, json
import numpy as np
from concurrent.futures import ThreadPoolExecutor
def st(key):
    for l in open("/proc/self/status"):
        if l.startswith(key): return int(l.split()[1]) * 1024
def rbytes():
    for l in open("/proc/self/io"):
        if l.startswith("read_bytes:"): return int(l.split()[1])
MODE, TEMP, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3]); NL = int(sys.argv[4]); B = 512; NDEC = 64; W = 8; C = "codes"
meta = json.load(open(f"{C}/meta.json"))
LD = [C] + [f"layers/L{l}" for l in range(1, NL)]
P3 = 3 ** np.arange(5, dtype=np.int64)
LUT5 = np.ascontiguousarray(np.where(np.arange(256)[:, None] < 243, (np.arange(256)[:, None] // P3[None, :]) % 3 - 1, 0).astype(np.int8))
LUT5F = LUT5.astype(np.float32)
pool = ThreadPoolExecutor(W)
KIND = {k: ("i8" if MODE == "i8" or (MODE == "t5m" and k == "gu") else "t5") for k in meta}
EXT = ".i8" if MODE == "i8" else ".t5sx"
def cols(k): m = meta[k]; return m["i"] if KIND[k] == "i8" else m["n5"] * 5
def rows(k): return max(1, (900000 if KIND[k] == "i8" else 820000) // (cols(k) * 4))
gsL = [{k: np.fromfile(f"{d}/{k}.g", dtype=np.float32) for k in meta} for d in LD]; gs = gsL[0]
widths = sorted({m["i"] for m in meta.values()})
rng = np.random.default_rng(SEED)
XIN = {i: rng.standard_normal((B, i)).astype(np.float32) for i in widths}
XD = {i: rng.standard_normal((NDEC, i)).astype(np.float32) for i in widths}
list(pool.map(lambda x: x, range(W)))
for d, k in [(d, k) for d in LD for k in meta]:
    fd = os.open(f"{d}/{k}{EXT}", os.O_RDONLY)
    if TEMP == "cold": os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    else:
        while os.read(fd, 1 << 20): pass
    os.close(fd)
time.sleep(0.2)
r0 = st("VmRSS:"); io0 = rbytes(); t0 = time.perf_counter()
# ---- load
WsL = [{k: np.fromfile(f"{d}/{k}{EXT}", dtype=(np.int8 if MODE == "i8" else np.uint8)).reshape(m["o"], m["i"] if MODE == "i8" else m["n5"]) for k, m in meta.items()} for d in LD]
for Ws in (WsL if MODE == "t5m" else []):
    m = meta["gu"]; c = Ws["gu"]; out = np.empty((m["o"], m["i"]), np.int8)
    def blk(a, b):
        for s in range(a, b, 256):
            e = min(s + 256, b); out[s:e] = np.take(LUT5, c[s:e], axis=0).reshape(e - s, m["n5"] * 5)[:, :m["i"]]
    list(pool.map(lambda ab: blk(*ab), [(m["o"] * w // W, m["o"] * (w + 1) // W) for w in range(W)]))
    Ws["gu"] = out; del c
t1 = time.perf_counter()
XA = np.zeros(max(cols(k) for k in meta) * B, np.float32)
YA = np.zeros(max(m["o"] for m in meta.values()) * B, np.float32)
TF = [np.empty(max(rows(k) * cols(k) for k in meta), np.float32) for _ in range(W)]
TI = [np.empty(max((rows(k) * meta[k]["n5"]) if KIND[k] == "t5" else 1 for k in meta), np.intp) for _ in range(W)]
def expand(x, k, a, b, l):
    m = meta[k]; R = rows(k); c = cols(k); n5 = m["n5"]; w = WsL[l][k]; r = b - a
    s = TF[x][:R * c].reshape(R, c)
    if KIND[k] == "i8": np.copyto(s[:r], w[a:b], casting="unsafe")
    else:
        ib = TI[x][:R * n5].reshape(R, n5); np.copyto(ib[:r], w[a:b])
        np.take(LUT5F, ib[:r], axis=0, out=s[:r].reshape(r, n5, 5), mode="clip")
    return s[:r]
def site(k, Xsrc, l):
    m = meta[k]; o, i = m["o"], m["i"]; c = cols(k); nb = Xsrc.shape[0]; R = rows(k)
    X = XA[:c * nb].reshape(c, nb); X[:i] = Xsrc.T
    if c > i: X[i:] = 0.0
    Y = YA[:o * nb].reshape(o, nb)
    def work(x, a0, a1):
        for a in range(a0, a1, R):
            b = min(a + R, a1); np.dot(expand(x, k, a, b, l), X, out=Y[a:b])
    list(pool.map(lambda cc: work(*cc), [(x, o * x // W, o * (x + 1) // W) for x in range(W)]))
    Y *= gsL[l][k][:, None]
    return Y
# ---- prefill B512 (each site on its own fixed input; sites in layer order)
pre_ref = {}
for l, k in [(l, k) for l in range(NL) for k in meta]:
    Y = site(k, XIN[meta[k]["i"]], l)
    if k == "gu" and l == 0: pre_ref["gu"] = Y[:, :4].T.astype(np.float64).copy()
t2 = time.perf_counter()
dec_ref = {}; DT = []
for s in range(NDEC):
    ts = time.perf_counter()
    for l, k in [(l, k) for l in range(NL) for k in meta]:
        Y = site(k, XD[meta[k]["i"]][s:s + 1], l)
        if s == NDEC - 1 and l == NL - 1: dec_ref[k] = Y[:, 0].astype(np.float64).copy()
    DT.append((time.perf_counter() - ts) * 1e3)
t3 = time.perf_counter()
hwm = st("VmHWM:"); rb = rbytes() - io0
err = {}
for k in ("gu", "down", "q"):
    m = meta[k]; Q = np.fromfile(f"{C}/{k}.i8", dtype=np.int8).reshape(m["o"], m["i"]).astype(np.float64)
    ref = (XD[m["i"]][NDEC - 1].astype(np.float64) @ Q.T) * gs[k]
    err[k] = float(np.abs(dec_ref[k] - ref).max() / np.abs(ref).max())
    if k == "gu":
        refp = (XIN[m["i"]][:4].astype(np.float64) @ Q.T) * gs[k][None, :]
        err["gu_prefill"] = float(np.abs(pre_ref["gu"] - refp).max() / np.abs(refp).max())
DT = np.array(DT)
print(json.dumps(dict(mode=MODE, temp=TEMP, seed=SEED, nl=NL, load=os.getloadavg()[0], weight_bytes=int(sum(w.nbytes for Ws in WsL for w in Ws.values())),
    read_bytes=rb, proc_peak=hwm - r0, wall_ms=(t3 - t0) * 1e3, load_ms=(t1 - t0) * 1e3, prefill_ms=(t2 - t1) * 1e3,
    decode_ms=(t3 - t2) * 1e3, dec_step_med=float(np.median(DT)), dec_step_min=float(DT.min()), dec_step_max=float(DT.max()), max_rel=err)))
```

## Results

Medians [min-max] of 5 seeds. Times in ms; MB = 1e6 bytes.

| layers | mode | temp | wall | load | prefill | decode (64) | step | proc peak MB | resident weights MB | read MB | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | i8 | cold | 1077.7 [872.4-1274.7] | 126.0 [76.1-166.1] | 209.0 [181.0-281.5] | 718.0 [615.3-827.1] | 10.9 [9.8-12.9] | 122.36 | 69.47 | 69.47 | 5 |
| 1 | t5m | cold | 1200.4 [1059.3-1441.4] | 38.1 [28.7-130.2] | 191.3 [166.7-202.2] | 1004.6 [852.6-1109.0] | 15.4 [13.2-17.2] | 109.80 | 42.21 | 13.90 | 5 |
| 1 | t5f | cold | 1494.5 [1344.7-1721.6] | 20.0 [18.4-29.4] | 178.4 [167.2-301.0] | 1285.0 [1143.4-1401.6] | 19.6 [18.1-21.9] | 68.19 | 13.90 | 13.90 | 5 |
| 1 | i8 | warm | 892.7 [821.6-1230.6] | 37.3 [32.9-138.1] | 190.0 [173.9-239.6] | 681.5 [611.4-853.0] | 10.5 [8.7-13.2] | 122.36 | 69.47 | 0.00 | 5 |
| 1 | t5m | warm | 1153.2 [1032.0-1349.0] | 18.4 [16.5-24.5] | 202.5 [163.0-253.1] | 932.3 [809.2-1071.4] | 14.6 [12.5-16.5] | 109.80 | 42.21 | 0.00 | 5 |
| 1 | t5f | warm | 1337.6 [1186.2-1540.1] | 8.3 [7.8-9.3] | 188.5 [152.1-246.0] | 1139.8 [1016.3-1286.2] | 16.8 [15.8-20.1] | 68.19 | 13.90 | 0.00 | 5 |
| 2 | i8 | cold | 1873.0 [1759.6-2300.3] | 240.6 [170.4-373.5] | 360.1 [335.0-382.1] | 1297.3 [1195.6-1544.7] | 20.2 [18.6-24.0] | 191.84 | 138.94 | 138.94 | 5 |
| 2 | t5m | cold | 2159.1 [2015.8-2653.6] | 70.0 [56.3-119.4] | 351.3 [310.0-433.3] | 1715.2 [1586.4-2143.0] | 26.7 [24.3-32.0] | 156.77 | 84.41 | 27.80 | 5 |
| 2 | t5f | cold | 2650.7 [2538.6-3490.9] | 42.5 [33.4-57.9] | 327.3 [317.2-513.7] | 2292.4 [2178.9-2919.3] | 35.5 [32.2-44.4] | 82.26 | 27.79 | 27.80 | 5 |
| 2 | i8 | warm | 1820.3 [1602.7-2085.9] | 163.4 [79.9-177.8] | 342.1 [313.7-417.5] | 1369.5 [1172.1-1583.0] | 21.2 [18.1-24.2] | 191.83 | 138.94 | 0.00 | 5 |
| 2 | t5m | warm | 2106.8 [1984.2-2408.0] | 37.1 [32.4-73.4] | 337.3 [316.0-406.7] | 1710.4 [1609.0-1970.5] | 25.8 [25.2-30.7] | 156.38 | 84.41 | 0.00 | 5 |
| 2 | t5f | warm | 2580.7 [2276.4-3034.2] | 16.8 [16.0-19.1] | 329.0 [280.4-378.5] | 2233.3 [1979.2-2666.6] | 34.4 [31.5-41.3] | 82.26 | 27.79 | 0.00 | 5 |
| 4 | i8 | cold | 4020.3 [3801.6-4386.9] | 680.6 [483.9-743.7] | 657.8 [645.1-693.2] | 2767.1 [2403.3-3017.4] | 42.8 [37.4-46.9] | 330.79 | 277.87 | 277.87 | 5 |
| 4 | t5m | cold | 4725.1 [3972.6-5132.7] | 151.3 [118.6-169.4] | 671.3 [632.7-718.6] | 3869.6 [3182.6-4244.8] | 60.6 [50.0-64.9] | 256.14 | 168.83 | 55.59 | 5 |
| 4 | t5f | cold | 5463.5 [4596.8-6103.1] | 92.2 [76.7-110.3] | 684.9 [579.1-700.8] | 4699.0 [3899.8-5307.9] | 73.5 [61.3-83.7] | 110.06 | 55.58 | 55.59 | 5 |
| 4 | i8 | warm | 3703.0 [3513.1-4250.4] | 399.6 [275.2-435.9] | 680.1 [627.8-688.7] | 2675.6 [2549.3-3153.7] | 41.7 [40.4-49.2] | 330.78 | 277.87 | 0.00 | 5 |
| 4 | t5m | warm | 4370.8 [4202.5-4921.8] | 114.3 [66.0-132.2] | 707.4 [694.2-742.5] | 3531.1 [3369.5-4104.1] | 55.4 [51.7-64.2] | 255.75 | 168.83 | 0.00 | 5 |
| 4 | t5f | warm | 5011.2 [4566.2-6412.7] | 36.0 [33.9-41.2] | 667.2 [563.4-838.4] | 4412.8 [3949.8-5540.4] | 68.9 [61.5-86.3] | 110.07 | 55.58 | 0.00 | 5 |
| 8 | i8 | cold | 8983.8 [7622.8-10814.8] | 1440.8 [1245.2-1879.3] | 1357.3 [1242.9-1489.4] | 6215.0 [4967.9-7446.1] | 95.1 [77.7-113.1] | 608.68 | 555.75 | 555.75 | 5 |
| 8 | t5m | cold | 9846.7 [8664.7-10751.5] | 408.7 [296.0-676.9] | 1365.5 [1275.6-1448.4] | 7785.2 [6852.2-9015.0] | 121.4 [105.6-137.5] | 453.31 | 337.65 | 111.18 | 5 |
| 8 | t5f | cold | 11547.3 [10721.2-12082.9] | 174.0 [158.7-210.1] | 1339.8 [1243.1-1680.3] | 10108.2 [9288.6-10533.0] | 155.6 [139.0-161.1] | 165.66 | 111.16 | 111.18 | 5 |
| 8 | i8 | warm | 8220.4 [7023.0-9996.6] | 874.6 [839.0-1022.1] | 1312.5 [1280.9-1472.2] | 5917.4 [4859.8-7635.1] | 94.0 [75.9-122.3] | 608.69 | 555.75 | 0.00 | 5 |
| 8 | t5m | warm | 9748.3 [8691.5-11755.3] | 241.1 [188.5-338.1] | 1357.7 [1316.7-1558.9] | 8145.3 [7101.7-9858.4] | 125.3 [109.2-151.9] | 453.30 | 337.65 | 0.00 | 5 |
| 8 | t5f | warm | 11171.2 [10027.3-14901.0] | 73.1 [69.4-74.4] | 1411.8 [1279.3-1490.2] | 9685.4 [8678.6-13336.5] | 149.0 [135.9-207.5] | 165.67 | 111.16 | 0.00 | 5 |

Paired per seed vs i8 (peak cut is the ratio of medians; peaks are deterministic to within 0.4 MB):

| layers | mode | temp | wall vs i8 (target <= 1.1x) | peak cut vs i8 (target >= 1.5x) |
|---|---|---|---|---|
| 1 | t5m | cold | 1.131x [1.058-1.236] | 1.114x |
| 1 | t5f | cold | 1.391x [1.281-1.541] | 1.794x |
| 1 | t5m | warm | 1.244x [1.096-1.503] | 1.114x |
| 1 | t5f | warm | 1.443x [1.251-1.556] | 1.794x |
| 2 | t5m | cold | 1.153x [1.130-1.214] | 1.224x |
| 2 | t5f | cold | 1.443x [1.400-1.535] | 2.332x |
| 2 | t5m | warm | 1.164x [1.010-1.275] | 1.227x |
| 2 | t5f | warm | 1.377x [1.248-1.667] | 2.332x |
| 4 | t5m | cold | 1.100x [1.045-1.277] | 1.291x |
| 4 | t5f | cold | 1.303x [1.209-1.517] | 3.005x |
| 4 | t5m | warm | 1.157x [1.028-1.317] | 1.293x |
| 4 | t5f | warm | 1.281x [1.257-1.825] | 3.005x |
| 8 | t5m | cold | 1.096x [0.994-1.164] | 1.343x |
| 8 | t5f | cold | 1.296x [1.117-1.422] | 3.674x |
| 8 | t5m | warm | 1.176x [1.147-1.241] | 1.343x |
| 8 | t5f | warm | 1.428x [1.359-1.499] | 3.674x |

Linear fit of the peak from 1 to 8 layers (cold medians): i8 = 52.9 + 69.47 x L MB; t5m = 60.7 + 49.07 x L MB; t5f = 54.3 + 13.92 x L MB. As L grows, t5m's cut tends to 69.47 / 49.07 = **1.416x**, so it never crosses 1.5x at any layer count. t5f's cut tends to 4.99x.

Max rel err across all 120 runs, sites and phases: 4.67e-7 (<= 1e-6).

## Verdict

**Not viable. Not pinged.**

- Sharing the arena works: the fixed part stays at about 53-61 MB whatever the layer count. But t5m's marginal cost per layer is 49.07 MB, not the 42.21 MB of resident weights. In this load order every layer's packed t5sx is read before any gu is expanded, so all L packed gu copies (7.08 MB each) are live at the high-water mark. The ratio caps at 1.42x, under the bar.
- Projection, not measured: expanding each layer's gu right after its read and freeing the packed copy would make the slope about 42.2 MB per layer, putting the 1.5x crossing near L ~ 8. Even so, t5m's warm wall is 1.157-1.244x at every layer count, above 1.1x, so it would still miss.
- t5f clears memory by a wide margin (2.33x at 2 layers, 3.67x at 8) but costs 1.28-1.44x wall. Its B1 decode step is 1.6x i8 at every depth (155.6 vs 95.1 ms per step at 8 layers, cold).
- Cold load is the one real win, and it grows with depth: at 8 layers t5f loads in 174 ms vs 1441 ms for i8 (8.3x), and t5m in 409 ms (3.5x). Decode still dominates the request (67-88% of wall).

## Pair files this wave

No quant pair reports reached this run, so there are no pair files to link. JuniorLLM's tip at clone time was 92201ad (this lane's 12-14 02:48 note), so nothing overlaps.

## Next question

Interleave per-layer read -> expand (free each packed gu immediately), and hold gu resident as int4 nibbles (2 per byte) instead of int8, expanding through a 256-entry byte -> 2 x f32 LUT. At 8 layers, does this t5n mode reach a whole-process peak >= 1.5x below i8sd at request wall <= 1.1x, cold and warm, err <= 1e-6?

close: da46408baed2b829
