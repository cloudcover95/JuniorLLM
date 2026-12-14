---
local: true
date: 2026-12-14
wave: "2026-12-14 10:40 fire (bench 10:42-11:04 MT, 5 seeds x layer counts 4/8 x cold/warm x 4 modes = 80 fresh processes, mode order alternated per seed, seed start gated to 1-min load < 2.0; observed load 0.76-5.56). No quant pair reports reached this run. JuniorLLM tip at clone time: 002c399 (this lane, 12-14 06:06 MT); nothing newer, no path overlap. Question = the 05:46 note's next question."
roadmap_item: "JuniorLLM docs/BETA_TO_OS.md Live beta step 2: juniorctl ask (one request: load + prefill + decode) / JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767"
verdict: not-viable
verdict_detail: "Target (whole-process peak >= 1.5x below all-int8 i8sd at request wall <= 1.1x, cold and warm, err <= 1e-6) missed on wall. t5n (per-layer read -> expand gu to resident int4 nibbles, packed gu freed before the next layer, gu on a 256-entry byte -> 2 x f32 LUT take) clears memory: 2.191x lower peak at 8 layers (277.8 vs 608.7 MB), 1.85x at 4, slope 24.84 MB/layer (asymptote 2.80x), and is exact (max rel err 4.45e-7). But its request wall is 1.560x i8 cold and 1.558x warm at 8 layers (1.37x / 1.36x at 4), slower than t5f (1.46x / 1.54x): the nibble LUT take emits only 2 floats per index vs 5 for t5f, so the gu B1 decode step is the slowest in the set (128.8 vs 66.5 ms per step for i8 at 8 layers, cold)."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, juniorctl, end-to-end, multi-layer, shared-arena, cold-start, fadvise, prefill, decode, t5sx, t5f, t5n, int4, nibble, lut, mixed-residency, int8, i8sd, process-peak, numpy, not-viable]
---

# Interleaved int4-nibble gu residency (t5n) over an 8-layer juniorctl ask request: 2.19x lower whole-process peak than i8sd, exact, but 1.56x i8sd wall because the 2-wide nibble LUT take is the slowest B1 decode kernel in the set. Not viable

Previous note: [[2026-12-14_0546_multi-layer-1-2-4-8-juniorctl-ask-request-shared-arena-t5m-peak-cut-plateaus-1p34x-at-8l-never-1p5x-t5f-3p67x-at-1p30x-i8sd-not-viable]]. It found t5m (gu resident as int8) caps at a 1.42x peak cut because every layer's packed gu was live at the high-water mark and int8 gu costs 35 MB per layer. Its warm wall was 1.16-1.24x anyway. It asked whether interleaving read -> expand per layer and holding gu as int4 nibbles gets past 1.5x at <= 1.1x wall.

Not a repeat: no earlier findings note holds bitnetd weights as int4 nibbles. (The 11-18/11-19 nibble notes were about a4 KV cache, not weight residency.) This note measures the t5n mode directly.

## Question

At 8 layers, with the X/Y arena and tiles shared across layers, does t5n (per-layer read .t5sx -> 8-worker expand gu to resident int4 nibbles, 2 per byte, code = trit + 1; free the packed gu before the next layer's read; gu decoded through a 256-entry byte -> 2 x f32 LUT) reach a whole-process peak >= 1.5x below all-int8 i8sd at request wall <= 1.1x, cold and warm, err <= 1e-6? Compare it against i8, t5m and t5f as in rq53.

## Method

- Request shape as in rq53: load all layers' weights, then a B512 prefill over every site of every layer (q k v o gu down; D 2560, F 6912), then 64 B1 decode steps, each over every site of every layer. Linear sites only. 8 workers, BLAS 1 thread per call, numpy only, no network, nothing bound.
- Same on-disk layer copies as 05:46 (layers -> /workspace/bench0546_1214/layers, L1..L7; layer 0 = codes). posix_fadvise DONTNEED on cold runs; full pre-read on warm runs.
- rq54.py = rq53.py plus mode t5n. i8, t5m and t5f are unchanged from rq53; t5m is still the non-interleaved version, kept as the 05:46 baseline. t5n's gu tile is 80 rows x 2560 f32 (820k arena). Its index tile is 80 x 1280 intp, versus 80 x 512 for t5 sites.
- Peak = VmHWM - RSS before load. Error is checked against an f64 int8 reference on the last layer's gu/down/q decode output and on layer 0's gu prefill. Ternary fits in a nibble, so t5n is exact up to f32 rounding.
- 5 seeds at 4 and 8 layers, each seed running every mode in a fresh process per (layers, temp). Mode order alternated per seed. Seed start was gated on 1-min load < 2.

Command (bench dir /workspace/bench1040_1214; codes -> /workspace/bench1043_1211/codes, layers -> /workspace/bench0546_1214/layers):

```bash
#!/bin/bash
cd /workspace/bench1040_1214
for s in 1 2 3 4 5; do
  n=0
  while [ "$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)" -ge 2 ] && [ $n -lt 15 ]; do sleep 20; n=$((n+1)); done
  echo "seed $s load $(cut -d' ' -f1 /proc/loadavg) $(date +%H:%M:%S)"
  if [ $((s % 2)) -eq 1 ]; then ORD="i8 t5m t5f t5n"; else ORD="t5n t5f t5m i8"; fi
  for L in 4 8; do for t in cold warm; do for m in $ORD; do python3 rq54.py $m $t $((12141040 + s)) $L >> run.jsonl 2>> run.err; done; done; done
done
echo DONE $(date +%H:%M:%S)
```

Script rq54.py (rq53.py plus t5n, inline for repeatability):

```python
#!/usr/bin/env python3
# rq54.py - rq53 + t5n mode (12-14 10:40 fire). rq53 = rq52 scaled to NL bitnetd layers (distinct on-disk copies per layer), one shared X/Y arena + tile set across layers;
# one cold/warm juniorctl-ask-shaped request per bitnetd layer stack (D 2560, F 6912; q k v o gu down), 8 workers,
# persistent per-worker tiles, BLAS 1 thread/call. Request = load weights + B512 prefill (1x512 flat shared X/Y arena)
# + 64 B1 decode steps. Linear sites only (no attention/KV; identical for every mode).
# argv: MODE(i8|t5m|t5f|t5n) TEMP(cold|warm) SEED NL
#   i8 : all-int8 i8sd (read .i8, 900k-float arena tiles, int8->f32 copyto + dot)
#   t5m: 12-11 mixed residency: read all .t5sx, 8-worker expand gu -> resident int8 at load; gu on i8 kernel, rest t5f (LUT take)
#   t5f: all packed-resident t5sx, t5f kernel everywhere (820k arena)
#   t5n: per layer read .t5sx then immediately 8-worker expand gu -> resident int4 nibbles (2/byte, code = trit+1), free packed gu
#        before the next layer's read; gu on a 256-entry byte->2xf32 LUT take kernel (820k arena), rest t5f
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
KIND = {k: ("i8" if MODE == "i8" or (MODE == "t5m" and k == "gu") else ("t4" if (MODE == "t5n" and k == "gu") else "t5")) for k in meta}
LUTN = np.ascontiguousarray(np.stack([(np.arange(256) & 15) - 1, (np.arange(256) >> 4) - 1], 1).astype(np.float32))
EXT = ".i8" if MODE == "i8" else ".t5sx"
def cols(k): m = meta[k]; return m["i"] if KIND[k] in ("i8", "t4") else m["n5"] * 5
def nidx(k): return meta[k]["i"] // 2 if KIND[k] == "t4" else meta[k]["n5"]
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
def rd(d): return {k: np.fromfile(f"{d}/{k}{EXT}", dtype=(np.int8 if MODE == "i8" else np.uint8)).reshape(m["o"], m["i"] if MODE == "i8" else m["n5"]) for k, m in meta.items()}
def to_nib(c):
    m = meta["gu"]; out = np.empty((m["o"], m["i"] // 2), np.uint8)
    def blk(a, b):
        for s in range(a, b, 256):
            e = min(s + 256, b); t = np.take(LUT5, c[s:e], axis=0).reshape(e - s, m["n5"] * 5)[:, :m["i"]]
            np.left_shift(t[:, 1::2] + 1, 4, out=out[s:e], casting="unsafe"); out[s:e] |= (t[:, 0::2] + 1).astype(np.uint8)
    list(pool.map(lambda ab: blk(*ab), [(m["o"] * w // W, m["o"] * (w + 1) // W) for w in range(W)]))
    return out
if MODE == "t5n":
    WsL = []
    for d in LD:
        Ws = rd(d); Ws["gu"] = to_nib(Ws["gu"]); WsL.append(Ws)
else:
    WsL = [rd(d) for d in LD]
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
TI = [np.empty(max((rows(k) * nidx(k)) if KIND[k] in ("t5", "t4") else 1 for k in meta), np.intp) for _ in range(W)]
def expand(x, k, a, b, l):
    m = meta[k]; R = rows(k); c = cols(k); n5 = m["n5"]; w = WsL[l][k]; r = b - a
    s = TF[x][:R * c].reshape(R, c)
    if KIND[k] == "i8": np.copyto(s[:r], w[a:b], casting="unsafe")
    elif KIND[k] == "t4":
        h = c // 2; ib = TI[x][:R * h].reshape(R, h); np.copyto(ib[:r], w[a:b])
        np.take(LUTN, ib[:r], axis=0, out=s[:r].reshape(r, h, 2), mode="clip")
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
| 4 | i8 | cold | 3274.3 [3130.5-4018.1] | 436.2 [333.5-484.5] | 617.6 [552.5-682.0] | 2258.8 [2062.6-2971.3] | 35.4 [32.2-45.9] | 330.79 | 277.87 | 277.87 | 5 |
| 4 | t5m | cold | 3842.9 [3685.5-4545.2] | 134.1 [116.0-158.4] | 575.8 [535.7-664.6] | 3080.7 [3033.1-3811.0] | 47.8 [47.4-59.2] | 256.54 | 168.83 | 55.59 | 5 |
| 4 | t5f | cold | 4476.9 [3809.8-5376.1] | 81.1 [74.2-98.5] | 627.8 [522.2-657.0] | 3765.5 [3190.8-4638.0] | 60.0 [49.2-74.3] | 110.08 | 55.58 | 55.59 | 5 |
| 4 | t5n | cold | 4552.8 [4250.1-4841.2] | 120.0 [115.3-159.9] | 592.4 [514.0-640.4] | 3920.5 [3581.3-4089.0] | 59.4 [55.2-63.7] | 178.41 | 98.05 | 55.59 | 5 |
| 4 | i8 | warm | 3189.9 [2801.8-4487.0] | 125.8 [111.0-311.2] | 618.6 [516.7-1001.4] | 2407.3 [2159.3-3443.6] | 37.0 [33.5-51.3] | 330.79 | 277.87 | 0.00 | 5 |
| 4 | t5m | warm | 3989.6 [3527.7-4485.9] | 73.0 [61.1-96.1] | 629.8 [551.0-696.4] | 3286.8 [2770.2-3838.9] | 51.1 [43.0-57.9] | 255.75 | 168.83 | 0.00 | 5 |
| 4 | t5f | warm | 4468.8 [4106.3-5023.2] | 36.8 [30.2-72.5] | 543.7 [500.6-631.0] | 3890.4 [3525.7-4319.8] | 60.3 [54.5-65.4] | 110.08 | 55.58 | 0.00 | 5 |
| 4 | t5n | warm | 4418.9 [4335.3-5591.5] | 76.7 [62.5-91.1] | 620.8 [494.8-689.0] | 3814.0 [3658.6-4827.0] | 60.2 [58.9-72.2] | 178.67 | 98.05 | 0.00 | 5 |
| 8 | i8 | cold | 6101.1 [5784.0-6769.6] | 664.7 [643.5-1179.7] | 1131.8 [1017.5-1138.9] | 4325.7 [3998.9-4452.6] | 66.5 [60.5-70.4] | 608.69 | 555.75 | 555.75 | 5 |
| 8 | t5m | cold | 7281.0 [6961.2-7853.8] | 229.2 [203.1-331.6] | 1223.4 [1035.6-1304.8] | 5747.0 [5722.4-6337.0] | 90.9 [86.3-99.6] | 453.31 | 337.65 | 111.18 | 5 |
| 8 | t5f | cold | 8965.4 [8478.7-9040.8] | 162.8 [144.6-298.0] | 1146.2 [1047.2-1309.2] | 7512.4 [7268.7-7715.0] | 115.6 [111.7-121.6] | 165.67 | 111.16 | 111.18 | 5 |
| 8 | t5n | cold | 9661.9 [8479.1-10592.7] | 250.2 [212.2-275.0] | 1264.4 [1115.9-1343.2] | 8095.1 [7088.2-9020.2] | 128.8 [108.2-142.1] | 277.77 | 196.10 | 111.18 | 5 |
| 8 | i8 | warm | 5630.7 [5194.7-6060.4] | 240.0 [222.4-292.6] | 1101.5 [1009.3-1231.8] | 4199.0 [3959.4-4666.2] | 65.3 [60.9-71.5] | 608.69 | 555.75 | 0.00 | 5 |
| 8 | t5m | warm | 7415.1 [6719.9-86940.3] | 115.8 [113.9-138.1] | 1196.6 [1081.3-1415.7] | 6065.2 [5407.4-85408.7] | 93.6 [82.7-108.5] | 453.31 | 337.65 | 0.00 | 5 |
| 8 | t5f | warm | 8593.8 [7438.7-9491.1] | 63.6 [61.5-70.1] | 1211.3 [1120.1-1252.4] | 7388.1 [6255.0-8170.7] | 115.2 [96.3-127.2] | 165.67 | 111.16 | 0.00 | 5 |
| 8 | t5n | warm | 9078.1 [7929.8-9694.7] | 136.1 [123.9-142.4] | 1171.9 [1023.7-1201.1] | 7765.4 [6782.2-8351.2] | 120.8 [104.7-128.3] | 277.77 | 196.10 | 0.00 | 5 |

Paired per seed vs i8 (peak cut is the ratio of medians; peaks are deterministic to within 1.2 MB):

| layers | mode | temp | wall vs i8 (target <= 1.1x) | decode vs i8 | peak cut vs i8 (target >= 1.5x) | peak spread MB |
|---|---|---|---|---|---|---|
| 4 | t5m | cold | 1.171x [1.131-1.241] | 1.391x | 1.289x | 0.78 |
| 4 | t5f | cold | 1.355x [1.217-1.387] | 1.660x | 3.005x | 0.00 |
| 4 | t5n | cold | 1.366x [1.191-1.465] | 1.711x | 1.854x | 0.79 |
| 4 | t5m | warm | 1.251x [0.986-1.308] | 1.283x | 1.293x | 1.18 |
| 4 | t5f | warm | 1.401x [1.057-1.514] | 1.616x | 3.005x | 0.01 |
| 4 | t5n | warm | 1.359x [1.212-1.577] | 1.562x | 1.851x | 0.65 |
| 8 | t5m | cold | 1.194x [1.160-1.274] | 1.415x | 1.343x | 1.18 |
| 8 | t5f | cold | 1.463x [1.324-1.552] | 1.737x | 3.674x | 0.02 |
| 8 | t5n | cold | 1.560x [1.422-1.831] | 1.850x | 2.191x | 0.53 |
| 8 | t5m | warm | 1.307x [1.224-15.331] | 1.431x | 1.343x | 0.84 |
| 8 | t5f | warm | 1.539x [1.404-1.674] | 1.748x | 3.674x | 0.01 |
| 8 | t5n | warm | 1.558x [1.527-1.714] | 1.771x | 2.191x | 0.27 |

Linear fit of the peak from 4 to 8 layers (cold medians): i8 = 52.9 + 69.47 x L MB; t5m = 59.8 + 49.19 x L; t5f = 54.5 + 13.90 x L; **t5n = 79.1 + 24.84 x L**. t5n's slope matches its 24.51 MB of resident weights per layer (6.98 MB packed non-gu + 17.69 MB gu nibbles), so interleaving removed the transient packed-gu term that limited t5m. As L grows, t5n's cut tends to 69.47 / 24.84 = 2.80x.

Max rel err across all 80 runs, sites and phases: 4.45e-7 (<= 1e-6). t5n is as exact as the other modes.

Outlier: seed 5, 8 layers, t5m warm had one 78.4 s decode step (wall 86.9 s, load avg 5.4). It looks like a host stall; the same window also stretched seed 3 to about 10 min of clock time. It sits at the max of that row and barely moves the median: without it, t5m warm at 8 layers is 1.300x [1.224-1.332]. No t5n or i8 row was affected.

## Verdict

**Not viable. Not pinged.**

- Memory: met. At 8 layers t5n peaks at 277.8 MB vs 608.7 MB for i8, a 2.191x cut (1.85x at 4 layers), far past t5m's 1.343x. The fixed part is about 26 MB larger than i8's (79 vs 53 MB). 6.5 MB of that is the wider intp index tiles; the rest is probably glibc per-thread arena retention of the 8-worker unpack temporaries (not investigated).
- Wall: missed badly. t5n runs 1.560x i8 cold and 1.558x warm at 8 layers (1.366x / 1.359x at 4), worse than t5f (1.463x / 1.539x) and t5m (1.194x / 1.307x). The B1 decode step is 128.8 ms vs 66.5 for i8 and 115.6 for t5f (8 layers, cold). np.take with a 2-float LUT row does 2.5x more index work per weight than the 5-float t5 LUT, and the uint8 -> intp index copy is 2.5x larger, so the nibble kernel costs more than packed t5sx while also holding 2.5x the gu bytes.
- Load: t5n loads 8 layers in 250 ms cold vs 665 ms for i8 (2.66x), but loading is under 3% of the request. Decode is 80-85% of the wall in every mode.
- Conclusion: in numpy, int4 nibbles plus a LUT take buy memory but no speed. The take-based expansion is the bottleneck, whatever the storage width.

## Pair files this wave

No quant pair reports reached this run, so there are no pair files to link. JuniorLLM's tip at clone time was 002c399 (this lane's 12-14 05:46 note), so nothing overlaps.

## Next question

Keep t5n's interleaved int4 residency but replace the gu LUT take with arithmetic unpack: np.bitwise_and(w, 15) and np.right_shift(w, 4) written into a persistent per-worker int8 tile (interleaved columns), subtract 1, then the i8 kernel's int8 -> f32 copyto + dot. There is no intp index tile and no take. At 8 layers, does this t5a mode keep a peak >= 1.5x below i8sd (expected ~2.2x) while bringing request wall to <= 1.1x i8sd, cold and warm, err <= 1e-6?

close: 7d0aaede2afa30df
