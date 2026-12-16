---
local: true
date: 2026-12-16
wave: "2026-12-16 05:42 fire (bench 05:44-06:09 MT: 3 specs x NB {1,4,8} x cold/warm x 5 seeds = 90 fresh processes; spec, NB and cold/warm order reversed on even seeds; each seed start gated to 1-min load < 2.0; observed load 1.68-5.69). No Quant Chief item or pair report reached this lane since the 12-14 19:22 note. Question = that note's next question."
roadmap_item: "JuniorLLM docs/BETA_TO_OS.md Live beta step 2: juniorctl ask (one request: load + prefill + decode) / JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767"
verdict: not-viable
verdict_detail: "Target (gu-only t5f per-request wall <= 1.1x i8sd at the same batch, cold and warm, peak >= 1.5x lower, err <= 1e-6) missed narrowly. At B4: 1.602x lower peak at 1.120x cold / 1.104x warm wall. At B8: 1.633x at 1.124x cold / 1.100x warm. Batching mostly dilutes rather than amortizes: the decode phase alone is still 1.26-1.28x i8sd at B4/B8 (1.39x at B1). The wall ratio falls because the format-neutral B512 prefill grows to ~58% of the request at B8. All-t5f: 3.9-4.3x lower peak at 1.24-1.31x wall."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, juniorctl, end-to-end, multi-layer, shared-arena, batched-decode, concurrent-asks, cold-start, prefill, decode, t5sx, t5f, int8, i8sd, process-peak, numpy, near-miss, not-viable]
---

# Batched decode over 1, 4 and 8 concurrent juniorctl asks (8 layers): gu-only t5f reaches 1.60-1.63x lower peak at 1.12x cold / 1.10x warm i8sd wall. Decode alone stays 1.28x. Near miss, not viable

Previous note: [[2026-12-14_1922_per-site-int8-t5f-t5n-residency-greedy-search-8-layer-juniorctl-ask-no-assignment-1p5x-lower-peak-within-1p1x-best-gu-t5f-1p58x-at-1p25x-1p29x-i8sd-wall-not-viable]]. It found no per-site residency meeting 1.5x lower peak within 1.1x wall at B1; the best pick was gu-only t5f (1.58x at 1.25x / 1.29x). Its next question was whether batching decode across concurrent asks amortizes the t5f expand.

Not a repeat. Earlier batch-amortization notes (2026-11-23) measured a bare weight pass. They did not cover the whole juniorctl ask request (cold load + per-ask B512 prefill + 64 decode steps, shared arena) under the per-site gu-only assignment.

## Question

At 8 bitnetd layers, with NB = 4 or 8 concurrent i2sd asks sharing one load, one arena/tile set and one expand per weight tile per decode step (NB rows per step), does gu-only t5f (gu packed t5sx, q k v o down int8) bring per-request wall to <= 1.1x i8sd at the same batch, cold and warm, with whole-process peak >= 1.5x lower and err <= 1e-6?

## Method

- rq57.py = rq56.py plus an NB argument. The kernels are unchanged: i8 does copyto into a 900k-float tile + dot; t5 uses an intp index tile + 243 x 5 f32 LUT take. NB asks share one load. Each ask runs its own B512 prefill through the shared arena; the asks use the same prompt tensor and run sequentially. Then 64 decode steps feed an NB x D input per site, so each expanded tile serves NB requests.
- Per-request wall = batch wall, because all NB asks finish together. The ratio is the same at any NB, so per-ask throughput (wall / NB) is shown for context only.
- Specs: all-i8 (i8sd baseline), gu-only t5f (i8,i8,i8,i8,t5,i8), all-t5f. 5 seeds x cold/warm x NB 1/4/8, fresh processes. Wall ratios are seed-paired medians.
- Peak = VmHWM - RSS before load (inputs already allocated). Error is max rel vs an f64 reference from each site's own int8 codes: the last-layer decode output for all NB rows, plus layer-0 prefill rows 0-3 of the last ask, all 6 sites.
- Bench dir /workspace/bench0555_1216 (codes -> /workspace/bench1043_1211/codes, layers -> /workspace/bench0546_1214/layers). Files: rq57.py, run.sh, analyze.py, p.jsonl, results.md.

Command:

```bash
cd /workspace/bench0555_1216
./run.sh          # python3 rq57.py <spec> <cold|warm> $((12160555+s)) 8 <NB> >> p.jsonl
python3 analyze.py
```

run.sh:

```bash
#!/bin/bash
# 5 seeds x {all-i8, gu-only t5f, all-t5f} x NB {1,4,8} x cold/warm, fresh processes, order reversed and temp swapped on even seeds, load-gated
cd /workspace/bench0555_1216
CF="i8,i8,i8,i8,i8,i8 i8,i8,i8,i8,t5,i8 t5,t5,t5,t5,t5,t5"
for s in 1 2 3 4 5; do
  n=0
  while [ "$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)" -ge 2 ] && [ $n -lt 15 ]; do sleep 20; n=$((n+1)); done
  echo "seed $s load $(cut -d' ' -f1 /proc/loadavg) $(date +%H:%M:%S)"
  if [ $((s % 2)) -eq 1 ]; then ORD="$CF"; TT="cold warm"; NBS="1 4 8"; else ORD=$(echo $CF | tr ' ' '\n' | tac | tr '\n' ' '); TT="warm cold"; NBS="8 4 1"; fi
  for t in $TT; do for nb in $NBS; do for m in $ORD; do python3 rq57.py $m $t $((12160555 + s)) 8 $nb >> p.jsonl 2>> p.err; done; done; done
done
echo DONE $(date +%H:%M:%S)
```

Full rq57.py:

```python
#!/usr/bin/env python3
# rq57.py - batched decode across NB concurrent asks (12-16 05:42 fire). Built from rq56.py (12-14 18:42); kernels unchanged.
# NB asks share one load, one arena/tile set; each ask runs its own B512 prefill (same prompt tensor, sequential through the
# shared arena); then 64 decode steps with NB rows per step, so each expanded weight tile is reused by NB requests.
# argv: SPEC TEMP SEED NL NB
# (rq56 header follows)
#   i8: int8-resident (.i8), int8->f32 copyto into a 900k-float per-worker tile + dot
#   t5: packed-resident t5sx (5 trits/byte), t5f kernel = intp index tile + 243-entry byte->5xf32 LUT take (820k tile)
#   t4: gu only; per layer read .t5sx, 8-worker expand to interleaved int4 nibbles (code = trit+1), packed freed before next
#       layer; 256-entry byte->2xf32 LUT take (820k tile)
# Request = load all NL layers (per layer, each site in its own format) + B512 prefill + 64 B1 decode steps over
# q k v o gu down per layer (D 2560, F 6912), one shared X/Y arena + one tile set sized by the sites actually present.
# argv: SPEC TEMP(cold|warm) SEED NL ; SPEC = 6 comma-separated kinds for q,k,v,o,gu,down e.g. i8,i8,i8,i8,t4,t5
import os, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import time, json, resource
import numpy as np
from concurrent.futures import ThreadPoolExecutor
def st(key):
    for l in open("/proc/self/status"):
        if l.startswith(key): return int(l.split()[1]) * 1024
def rbytes():
    for l in open("/proc/self/io"):
        if l.startswith("read_bytes:"): return int(l.split()[1])
SPEC, TEMP, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3]); NL = int(sys.argv[4]); NB = int(sys.argv[5]); B = 512; NDEC = 64; W = 8; C = "codes"
meta = json.load(open(f"{C}/meta.json"))
SITES = ["q", "k", "v", "o", "gu", "down"]
KIND = dict(zip(SITES, SPEC.split(",")))
assert set(KIND.values()) <= {"i8", "t5", "t4"} and all(KIND[k] != "t4" or k == "gu" for k in SITES)
LD = [C] + [f"layers/L{l}" for l in range(1, NL)]
P3 = 3 ** np.arange(5, dtype=np.int64)
LUT5 = np.ascontiguousarray(np.where(np.arange(256)[:, None] < 243, (np.arange(256)[:, None] // P3[None, :]) % 3 - 1, 0).astype(np.int8))
LUT5F = LUT5.astype(np.float32)
LUTN = np.ascontiguousarray(np.stack([(np.arange(256) & 15) - 1, (np.arange(256) >> 4) - 1], 1).astype(np.float32))
pool = ThreadPoolExecutor(W)
def ext(k): return ".i8" if KIND[k] == "i8" else ".t5sx"
def cols(k): m = meta[k]; return m["i"] if KIND[k] in ("i8", "t4") else m["n5"] * 5
def nidx(k): return meta[k]["i"] // 2 if KIND[k] == "t4" else meta[k]["n5"]
def rows(k): return max(1, (900000 if KIND[k] == "i8" else 820000) // (cols(k) * 4))
gsL = [{k: np.fromfile(f"{d}/{k}.g", dtype=np.float32) for k in meta} for d in LD]
widths = sorted({m["i"] for m in meta.values()})
rng = np.random.default_rng(SEED)
XIN = {i: rng.standard_normal((B, i)).astype(np.float32) for i in widths}
XD = {i: rng.standard_normal((NDEC, NB, i)).astype(np.float32) for i in widths}
list(pool.map(lambda x: x, range(W)))
for d, k in [(d, k) for d in LD for k in SITES]:
    fd = os.open(f"{d}/{k}{ext(k)}", os.O_RDONLY)
    if TEMP == "cold": os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    else:
        while os.read(fd, 1 << 20): pass
    os.close(fd)
time.sleep(0.2)
r0 = st("VmRSS:"); io0 = rbytes(); t0 = time.perf_counter()
# ---- load (per layer; t4 gu expanded and packed freed before the next layer's read)
def to_nib(c):
    m = meta["gu"]; out = np.empty((m["o"], m["i"] // 2), np.uint8)
    def blk(a, b):
        for s in range(a, b, 256):
            e = min(s + 256, b); t = np.take(LUT5, c[s:e], axis=0).reshape(e - s, m["n5"] * 5)[:, :m["i"]]
            np.left_shift(t[:, 1::2] + 1, 4, out=out[s:e], casting="unsafe"); out[s:e] |= (t[:, 0::2] + 1).astype(np.uint8)
    list(pool.map(lambda ab: blk(*ab), [(m["o"] * w // W, m["o"] * (w + 1) // W) for w in range(W)]))
    return out
WsL = []
for d in LD:
    Ws = {}
    for k in SITES:
        m = meta[k]
        if KIND[k] == "i8": Ws[k] = np.fromfile(f"{d}/{k}.i8", dtype=np.int8).reshape(m["o"], m["i"])
        else:
            Ws[k] = np.fromfile(f"{d}/{k}.t5sx", dtype=np.uint8).reshape(m["o"], m["n5"])
            if KIND[k] == "t4": Ws[k] = to_nib(Ws[k])
    WsL.append(Ws)
t1 = time.perf_counter()
XA = np.zeros(max(cols(k) for k in SITES) * B, np.float32)
YA = np.zeros(max(m["o"] for m in meta.values()) * B, np.float32)
TF = [np.empty(max(rows(k) * cols(k) for k in SITES), np.float32) for _ in range(W)]
TI = [np.empty(max([rows(k) * nidx(k) for k in SITES if KIND[k] != "i8"] or [1]), np.intp) for _ in range(W)]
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
pre_ref = {}
for a in range(NB):
    for l, k in [(l, k) for l in range(NL) for k in SITES]:
        Y = site(k, XIN[meta[k]["i"]], l)
        if l == 0 and a == NB - 1: pre_ref[k] = Y[:, :4].T.astype(np.float64).copy()
t2 = time.perf_counter()
dec_ref = {}; DT = []
for s in range(NDEC):
    ts = time.perf_counter()
    for l, k in [(l, k) for l in range(NL) for k in SITES]:
        Y = site(k, XD[meta[k]["i"]][s], l)
        if s == NDEC - 1 and l == NL - 1: dec_ref[k] = Y.T.astype(np.float64).copy()
    DT.append((time.perf_counter() - ts) * 1e3)
t3 = time.perf_counter()
hwm = st("VmHWM:"); maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024; rb = rbytes() - io0
wb = int(sum(w.nbytes for Ws in WsL for w in Ws.values())); del WsL
# error vs f64 reference from each site's own int8 codes: last layer decode (all 6 sites), layer 0 prefill rows 0-3 (all 6)
err = {}
for k in SITES:
    m = meta[k]
    for tag, d, g, got, xin in (("dec", LD[-1], gsL[-1][k], dec_ref[k], XD[m["i"]][NDEC - 1]),
                                ("pre", LD[0], gsL[0][k], pre_ref[k], XIN[m["i"]][:4])):
        Q = np.fromfile(f"{d}/{k}.i8", dtype=np.int8).reshape(m["o"], m["i"]).astype(np.float64)
        ref = (xin.astype(np.float64) @ Q.T) * g[None, :]
        err[f"{k}_{tag}"] = float(np.abs(got - ref).max() / np.abs(ref).max())
DT = np.array(DT)
print(json.dumps(dict(spec=SPEC, temp=TEMP, seed=SEED, nl=NL, nb=NB, load=os.getloadavg()[0], weight_bytes=wb,
    read_bytes=rb, proc_peak=hwm - r0, rss0=r0, vmhwm=hwm, ru_maxrss=maxrss, wall_ms=(t3 - t0) * 1e3, load_ms=(t1 - t0) * 1e3,
    prefill_ms=(t2 - t1) * 1e3, decode_ms=(t3 - t2) * 1e3, dec_step_med=float(np.median(DT)), max_rel=max(err.values()), err=err)))
```

## Results

| spec | temp | NB | wall ms | prefill ms | decode ms | step ms | per-ask wall ms | proc peak MB | weights MB | max rel err | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| i8,i8,i8,i8,i8,i8 | cold | 1 | 6756 [6478-6924] | 1222 [1042-1323] | 4917 [4427-4998] | 77.1 | 6756 | 608.7 | 555.7 | 5.22e-07 | 5 |
| i8,i8,i8,i8,i8,i8 | warm | 1 | 5826 [5725-6755] | 1203 [1022-1230] | 4330 [4282-5335] | 67.5 | 5826 | 608.7 | 555.7 | 5.22e-07 | 5 |
| i8,i8,i8,i8,t5,i8 | cold | 1 | 7780 [7155-7969] | 1123 [1057-1211] | 6437 [5729-6499] | 100.4 | 7780 | 384.5 | 329.3 | 5.22e-07 | 5 |
| i8,i8,i8,i8,t5,i8 | warm | 1 | 7609 [7059-8080] | 1162 [1107-1268] | 6199 [5825-6795] | 96.1 | 7609 | 384.5 | 329.3 | 5.22e-07 | 5 |
| t5,t5,t5,t5,t5,t5 | cold | 1 | 9231 [8737-9973] | 1236 [1144-1336] | 7759 [7467-8617] | 123.9 | 9231 | 165.7 | 111.2 | 5.22e-07 | 5 |
| t5,t5,t5,t5,t5,t5 | warm | 1 | 9597 [7771-10000] | 1227 [1048-1292] | 8301 [6569-8651] | 129.4 | 9597 | 165.7 | 111.2 | 5.22e-07 | 5 |
| i8,i8,i8,i8,i8,i8 | cold | 4 | 10673 [10028-10819] | 4664 [4552-4931] | 5378 [4511-5605] | 82.9 | 2668 | 595.8 | 555.7 | 5.22e-07 | 5 |
| i8,i8,i8,i8,i8,i8 | warm | 4 | 10351 [9108-12110] | 4443 [4039-5433] | 5478 [4625-6187] | 85.4 | 2588 | 595.8 | 555.7 | 5.22e-07 | 5 |
| i8,i8,i8,i8,t5,i8 | cold | 4 | 11873 [10572-12288] | 4745 [4067-4854] | 6826 [6232-7122] | 106.8 | 2968 | 371.9 | 329.3 | 5.22e-07 | 5 |
| i8,i8,i8,i8,t5,i8 | warm | 4 | 11634 [10059-12756] | 4578 [4142-4740] | 6934 [5787-7959] | 107.5 | 2908 | 372.0 | 329.3 | 5.22e-07 | 5 |
| t5,t5,t5,t5,t5,t5 | cold | 4 | 13205 [11661-14505] | 4835 [4600-5095] | 8310 [6712-9277] | 129.4 | 3301 | 152.8 | 111.2 | 7.31e-07 | 5 |
| t5,t5,t5,t5,t5,t5 | warm | 4 | 13535 [12914-14698] | 4891 [4746-5489] | 8583 [7974-9156] | 133.9 | 3384 | 152.8 | 111.2 | 7.31e-07 | 5 |
| i8,i8,i8,i8,i8,i8 | cold | 8 | 15798 [14434-15901] | 9111 [8213-9458] | 5864 [5288-6033] | 92.3 | 1975 | 576.8 | 555.7 | 5.22e-07 | 5 |
| i8,i8,i8,i8,i8,i8 | warm | 8 | 15696 [14433-16523] | 9357 [8111-9742] | 5884 [5730-6556] | 93.2 | 1962 | 576.8 | 555.7 | 5.22e-07 | 5 |
| i8,i8,i8,i8,t5,i8 | cold | 8 | 17400 [16786-18315] | 9167 [8774-9848] | 7866 [7349-8247] | 124.1 | 2175 | 353.2 | 329.3 | 5.22e-07 | 5 |
| i8,i8,i8,i8,t5,i8 | warm | 8 | 17008 [16397-17659] | 8931 [8618-9389] | 7957 [7409-8147] | 124.4 | 2126 | 353.2 | 329.3 | 5.22e-07 | 5 |
| t5,t5,t5,t5,t5,t5 | cold | 8 | 19367 [17317-20313] | 9537 [8703-10009] | 9714 [8510-10262] | 151.2 | 2421 | 134.4 | 111.2 | 8.25e-07 | 5 |
| t5,t5,t5,t5,t5,t5 | warm | 8 | 19355 [18240-21053] | 9376 [8882-10462] | 9796 [8819-10547] | 151.6 | 2419 | 134.4 | 111.2 | 8.25e-07 | 5 |

| spec | NB | peak cut vs i8 | wall vs i8 cold (seed-paired median) | wall vs i8 warm | decode vs i8 warm | hit (>=1.5x, <=1.1x both) |
|---|---|---|---|---|---|---|
| i8,i8,i8,i8,t5,i8 | 1 | 1.583x | 1.157x | 1.244x | 1.394x | no |
| t5,t5,t5,t5,t5,t5 | 1 | 3.674x | 1.390x | 1.480x | 1.789x | no |
| i8,i8,i8,i8,t5,i8 | 4 | 1.602x | 1.120x | 1.104x | 1.262x | no |
| t5,t5,t5,t5,t5,t5 | 4 | 3.898x | 1.307x | 1.299x | 1.567x | no |
| i8,i8,i8,i8,t5,i8 | 8 | 1.633x | 1.124x | 1.100x | 1.278x | no |
| t5,t5,t5,t5,t5,t5 | 8 | 4.291x | 1.243x | 1.260x | 1.604x | no |

loads 1.68408203125 5.689453125 n 90

## Verdict

**Not viable (near miss).** gu-only t5f keeps the >= 1.5x peak cut at every batch (1.58x / 1.60x / 1.63x at NB 1/4/8). Wall goes from 1.16x / 1.24x at B1 to 1.12x / 1.10x at B4 and B8. Warm just meets the 1.1x bar, but cold misses by about 0.02 at both batches, so the target is not met. Error is unchanged (max rel <= 8.3e-7).

- Why: batching barely amortizes the expand. At NB=8 the decode phase alone is still 1.28x i8sd (1.39x at B1). The B1-B8 decode step is weight-stream bound for both formats (i8 77 -> 92 ms, gu-t5f 100 -> 124 ms), so the extra rows ride along almost free on both, and the t5f expand premium per step stays about 25-30 ms. The wall ratio improves only because the format-neutral per-ask B512 prefill grows from ~18% to ~58% of the request. Larger NB would cross 1.1x by dilution alone, which says nothing new about ternary.
- Per-ask throughput gain from batching is real but format-neutral: i8 6.8 s -> 2.0 s per ask cold at NB 8, gu-t5f 7.8 s -> 2.2 s.
- All-t5f: 3.9x (B4) and 4.3x (B8) lower peak at 1.24-1.31x wall. Not close.

## Pair files this wave

- No pair or Quant Chief report reached this lane since the 12-14 19:22 note, so there are no pair files to link. The 05:42 MT push clone shows JuniorLLM main still at 561f028 (the 12-14 19:22 note), so no Trit Pack, Handshake or LLC push has landed in the last 6 hours and there is no path overlap.

## Next question

Decode is the stubborn 1.28x, and per-ask prefill only dilutes it. With continuous batching, each decode step for NB=8 live asks also carries a 64-row prefill chunk from a newly admitted ask, so every expanded gu tile serves 72 rows. Does gu-only t5f then reach a decode-phase ratio of <= 1.1x i8sd (not just request wall), cold and warm, at >= 1.5x lower peak and err <= 1e-6?

close: 7590bb2d5427fa03
