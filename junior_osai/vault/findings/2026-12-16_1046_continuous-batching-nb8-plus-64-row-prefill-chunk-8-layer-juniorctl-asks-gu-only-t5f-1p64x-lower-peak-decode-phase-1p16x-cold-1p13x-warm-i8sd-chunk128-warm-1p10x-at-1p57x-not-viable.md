---
local: true
date: 2026-12-16
wave: "2026-12-16 10:46 fire (bench 10:48-11:23 MT, box clock: NB 8, 8 layers; CHUNK 64 x 3 specs x cold/warm, CHUNK 0 x 2 specs x cold/warm, CHUNK 32/128 x 2 specs warm; 5 seeds = 70 fresh processes; order reversed on even seeds; each seed start gated to 1-min load < 2.0, gate loads 1.54-1.79; per-run load 1.23-5.68). Two gu-t5f cold runs were inflated by box pauses (decode sum 9.5x and 14.3x their own 64 x step median). They were dropped and re-run once at 11:32-11:33 MT. No Quant Chief item or pair report reached this lane since the 05:42 note. Question = that note's next question."
roadmap_item: "JuniorLLM docs/BETA_TO_OS.md Live beta step 2: juniorctl ask (one request: load + prefill + decode) / JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767"
verdict: not-viable
verdict_detail: "Target (gu-only t5f decode-phase, i.e. the 64 mixed steps of 8 decode + 64 prefill rows, <= 1.1x i8sd cold and warm, whole-process peak >= 1.5x lower, err <= 1e-6) missed. At CHUNK 64, gu-only t5f has 1.639x lower peak, decode-phase 1.162x cold / 1.126x warm (seed-paired medians; every cold pair > 1.1x), max rel err 5.31e-07. The prefill chunk does amortize the expand (pure NB8 decode in the same run is 1.316x / 1.350x), but not enough. CHUNK 128 warm reaches 1.098x, but the peak cut erodes to 1.569x. All-t5f at CHUNK 64: 4.32x lower peak at 1.286x / 1.256x."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, juniorctl, continuous-batching, chunked-prefill, mixed-step, batched-decode, multi-layer, shared-arena, cold-start, decode, t5sx, t5f, int8, i8sd, process-peak, numpy, near-miss, not-viable]
---

# Continuous batching, NB 8 + 64-row prefill chunk (8 layers): gu-only t5f has 1.64x lower peak, but its decode phase is 1.16x cold / 1.13x warm i8sd. CHUNK 128 warm reaches 1.10x at 1.57x peak. Not viable

Previous note: [[2026-12-16_0542_batched-decode-b1-b4-b8-concurrent-juniorctl-asks-8-layer-gu-only-t5f-1p60x-lower-peak-at-1p12x-cold-1p10x-warm-i8sd-wall-decode-still-1p28x-near-miss-not-viable]]. That note found batching 1/4/8 asks mostly dilutes: request wall reached 1.12x / 1.10x, but the decode phase stayed at 1.28x i8sd at B8. Its next question was whether the decode steps themselves get within 1.1x when each step also carries a prefill chunk (continuous batching).

Not a repeat. Earlier notes timed prefill (B512) and decode (B1..B8) as separate phases. None mixed a prefill chunk into every decode step, and none swept chunk size.

## Question

At 8 bitnetd layers with NB = 8 live asks, each decode step also carries a 64-row prefill chunk from a newly admitted ask, so every expanded weight tile serves 72 rows. Does gu-only t5f (gu packed t5sx; q k v o down int8) bring the decode phase (the 64 mixed steps, not request wall) to <= 1.1x i8sd, cold and warm, with whole-process peak >= 1.5x lower and max rel err <= 1e-6?

## Method

- rq58.py = rq57.py with the per-ask B512 prefill phase replaced by 64 mixed steps. The kernels are unchanged: i8 does copyto into a 900k-float tile + dot; t5 uses an intp index tile + 243 x 5 f32 LUT take. In step s, each site gets an (NB + CHUNK) x D input: NB fresh decode rows, then prompt rows (s*CHUNK) % 512 .. +CHUNK of the newly admitted ask's B512 prompt. The rows are assembled into a preallocated buffer inside the timed step. So each expand per weight tile per step serves NB + CHUNK rows. CHUNK 0 is pure NB8 batched decode, a same-run baseline.
- Decode-phase = the sum of the 64 mixed steps. Request wall here = load + 64 mixed steps (no separate prefill phase). Ratios are seed-paired medians vs all-i8 (i8sd) at the same temp and chunk. The step-median ratio is also shown, because it is robust to pauses.
- Specs: all-i8, gu-only t5f (i8,i8,i8,i8,t5,i8), all-t5f (CHUNK 64 only, for context). Chunk points: 64 (cold+warm, the target), 0 (cold+warm), 32 and 128 (warm only, to stay inside the time budget). 5 seeds, fresh processes, order reversed on even seeds, seed starts load-gated as in run.sh.
- Peak = VmHWM - RSS before load (inputs and the mixed-row buffers are already allocated). The peak cut uses cold medians. Error is max rel vs an f64 reference from each site's own int8 codes, over all NB + CHUNK rows of the last mixed step, at layer 0 and layer 7, all 6 sites.
- Box pauses: two runs (gu-t5f cold CHUNK 0 seed 3, and gu-t5f cold CHUNK 64 seed 4) had decode sums of 87.0 s and 240.4 s, while their step medians (142 / 263 ms) were normal. The box clock showed the sandbox pausing. analyze.py drops any run with decode_ms > 1.5 x 64 x step median, and rerun.sh re-ran exactly those two jobs once. If the original runs are kept instead, the cold step-median ratios are 1.337x (CHUNK 0) and 1.182x (CHUNK 64), against 1.315x and 1.148x with the re-runs. Either way the conclusion is the same.
- Bench dir /workspace/bench1050_1216 (codes -> /workspace/bench1043_1211/codes, layers -> /workspace/bench0546_1214/layers). Files: rq58.py, run.sh, rerun.sh, analyze.py, p.jsonl, p_rerun.jsonl, results.md.

Command:

```bash
cd /workspace/bench1050_1216
./run.sh          # python3 rq58.py <spec> <cold|warm> $((12161046+s)) 8 8 <CHUNK> >> p.jsonl
./rerun.sh        # the 2 pause-inflated gu-t5f cold jobs -> p_rerun.jsonl
python3 analyze.py
```

run.sh:

```bash
#!/bin/bash
# 5 seeds, NB 8, 8 layers, fresh processes, load-gated; order (spec, temp, chunk) reversed on even seeds
#  CHUNK 64: {all-i8, gu-only t5f, all-t5f} x cold/warm ; CHUNK 0: {all-i8, gu-only t5f} x cold/warm ; CHUNK 32,128: {all-i8, gu-only t5f} warm
cd /workspace/bench1050_1216
J=""
for t in cold warm; do for m in i8,i8,i8,i8,i8,i8 i8,i8,i8,i8,t5,i8 t5,t5,t5,t5,t5,t5; do J="$J $m:$t:64"; done; done
for t in cold warm; do for m in i8,i8,i8,i8,i8,i8 i8,i8,i8,i8,t5,i8; do J="$J $m:$t:0"; done; done
for c in 32 128; do for m in i8,i8,i8,i8,i8,i8 i8,i8,i8,i8,t5,i8; do J="$J $m:warm:$c"; done; done
for s in 1 2 3 4 5; do
  n=0
  while [ "$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)" -ge 2 ] && [ $n -lt 15 ]; do sleep 20; n=$((n+1)); done
  echo "seed $s load $(cut -d' ' -f1 /proc/loadavg) $(date +%H:%M:%S)"
  if [ $((s % 2)) -eq 1 ]; then ORD="$J"; else ORD=$(echo $J | tr ' ' '\n' | tac | tr '\n' ' '); fi
  for j in $ORD; do IFS=: read m t c <<< "$j"; python3 rq58.py $m $t $((12161046 + s)) 8 8 $c >> p.jsonl 2>> p.err; done
done
echo DONE $(date +%H:%M:%S)
```

rerun.sh:

```bash
#!/bin/bash
# re-run the 2 gu-t5f jobs whose decode-phase sum was inflated by a box pause (decode_ms > 1.5 x 64 x step median); load-gated
cd /workspace/bench1050_1216
n=0; while [ "$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)" -ge 2 ] && [ $n -lt 15 ]; do sleep 20; n=$((n+1)); done
echo "rerun load $(cut -d' ' -f1 /proc/loadavg) $(date +%H:%M:%S)"
python3 rq58.py i8,i8,i8,i8,t5,i8 cold 12161049 8 8 0 >> p_rerun.jsonl 2>> p.err
python3 rq58.py i8,i8,i8,i8,t5,i8 cold 12161050 8 8 64 >> p_rerun.jsonl 2>> p.err
echo DONE $(date +%H:%M:%S)
```

Full rq58.py:

```python
#!/usr/bin/env python3
# rq58.py - continuous batching mixed steps (12-16 10:46 fire). Built from rq57.py (12-16 05:42); kernels (expand + dot) unchanged.
# NB live asks (already admitted) + one newly admitted ask whose B512 prompt is fed in CHUNK-row slices: each of the 64 mixed
# steps sends NB decode rows + CHUNK prefill rows (prompt rows (s*CHUNK) % 512 ..) through every site of every layer, so each
# expanded weight tile serves NB+CHUNK rows. CHUNK=0 = pure batched decode (rq57 decode phase). No separate B512 prefill phase:
# request wall here = load + 64 mixed steps. Decode-phase time = the 64 mixed steps.
# argv: SPEC TEMP SEED NL NB CHUNK
# (rq57 header follows)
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
SPEC, TEMP, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3]); NL = int(sys.argv[4]); NB = int(sys.argv[5]); CH = int(sys.argv[6]); B = 512; NDEC = 64; W = 8; C = "codes"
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
MX = {i: np.empty((NB + CH, i), np.float32) for i in widths}
assert B % CH == 0 if CH else True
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
t2 = time.perf_counter()
dec_ref = {}; DT = []
for s in range(NDEC):
    ts = time.perf_counter()
    c0 = (s * CH) % B
    for i in widths:
        MX[i][:NB] = XD[i][s]
        if CH: MX[i][NB:] = XIN[i][c0:c0 + CH]
    for l, k in [(l, k) for l in range(NL) for k in SITES]:
        Y = site(k, MX[meta[k]["i"]], l)
        if s == NDEC - 1 and l in (0, NL - 1): dec_ref[(k, l)] = Y.T.astype(np.float64).copy()
    DT.append((time.perf_counter() - ts) * 1e3)
t3 = time.perf_counter()
hwm = st("VmHWM:"); maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024; rb = rbytes() - io0
wb = int(sum(w.nbytes for Ws in WsL for w in Ws.values())); del WsL
# error vs f64 reference from each site's own int8 codes: last mixed step, all NB+CH rows, layer 0 and last layer, all 6 sites
err = {}
for k in SITES:
    m = meta[k]
    for l in sorted({0, NL - 1}):
        Q = np.fromfile(f"{LD[l]}/{k}.i8", dtype=np.int8).reshape(m["o"], m["i"]).astype(np.float64)
        ref = (MX[m["i"]].astype(np.float64) @ Q.T) * gsL[l][k][None, :]
        err[f"{k}_L{l}"] = float(np.abs(dec_ref[(k, l)] - ref).max() / np.abs(ref).max())
DT = np.array(DT)
print(json.dumps(dict(spec=SPEC, temp=TEMP, seed=SEED, nl=NL, nb=NB, chunk=CH, load=os.getloadavg()[0], weight_bytes=wb,
    read_bytes=rb, proc_peak=hwm - r0, rss0=r0, vmhwm=hwm, ru_maxrss=maxrss, wall_ms=(t3 - t0) * 1e3, load_ms=(t1 - t0) * 1e3,
    setup_ms=(t2 - t1) * 1e3, decode_ms=(t3 - t2) * 1e3, dec_step_med=float(np.median(DT)), max_rel=max(err.values()), err=err)))
```

## Results

NB = 8, 8 layers, D 2560, F 6912, 64 mixed steps. Median [min-max] over 5 seeds.

dropped (box pause): [('i8,i8,i8,i8,t5,i8', 'cold', 0, 12161049, 86963, 142.2), ('i8,i8,i8,i8,t5,i8', 'cold', 64, 12161050, 240366, 262.7)]
| spec | temp | chunk | rows/step | wall ms | load ms | decode-phase ms (64 mixed steps) | step ms | proc peak MB | weights MB | max rel err | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| i8,i8,i8,i8,i8,i8 | cold | 0 | 8 | 6540 [6357-6976] | 443 [363-465] | 6087 [5914-6511] | 95.5 | 531.7 | 555.7 | 4.87e-07 | 5 |
| i8,i8,i8,i8,i8,i8 | warm | 0 | 8 | 6384 [6162-6662] | 196 [186-415] | 6197 [5961-6287] | 94.3 | 531.7 | 555.7 | 4.87e-07 | 5 |
| i8,i8,i8,i8,t5,i8 | cold | 0 | 8 | 8350 [8211-10410] | 325 [270-1933] | 8025 [7931-8476] | 125.7 | 308.2 | 329.3 | 4.87e-07 | 5 |
| i8,i8,i8,i8,t5,i8 | warm | 0 | 8 | 8218 [7640-8870] | 119 [116-123] | 8101 [7521-8750] | 126.2 | 308.2 | 329.3 | 4.87e-07 | 5 |
| i8,i8,i8,i8,i8,i8 | warm | 32 | 40 | 10639 [10355-10941] | 192 [184-207] | 10432 [10170-10748] | 164.5 | 555.2 | 555.7 | 5.31e-07 | 5 |
| i8,i8,i8,i8,t5,i8 | warm | 32 | 40 | 12254 [11584-12757] | 139 [125-205] | 12123 [11378-12604] | 189.7 | 330.7 | 329.3 | 5.31e-07 | 5 |
| i8,i8,i8,i8,i8,i8 | cold | 64 | 72 | 15138 [14657-15627] | 653 [399-991] | 14291 [14009-15058] | 222.3 | 576.5 | 555.7 | 5.31e-07 | 5 |
| i8,i8,i8,i8,i8,i8 | warm | 64 | 72 | 14785 [14223-15171] | 200 [189-210] | 14595 [14012-14971] | 227.4 | 576.7 | 555.7 | 5.31e-07 | 5 |
| i8,i8,i8,i8,t5,i8 | cold | 64 | 72 | 16896 [16723-17124] | 294 [236-368] | 16602 [16401-16888] | 261.7 | 351.8 | 329.3 | 5.31e-07 | 5 |
| i8,i8,i8,i8,t5,i8 | warm | 64 | 72 | 16427 [16118-16878] | 126 [121-130] | 16306 [15991-16752] | 253.6 | 351.7 | 329.3 | 5.31e-07 | 5 |
| t5,t5,t5,t5,t5,t5 | cold | 64 | 72 | 18619 [18306-19398] | 124 [108-139] | 18495 [18168-19258] | 290.7 | 133.5 | 111.2 | 7.88e-07 | 5 |
| t5,t5,t5,t5,t5,t5 | warm | 64 | 72 | 18303 [17236-18850] | 47 [43-52] | 18259 [17191-18798] | 285.3 | 133.7 | 111.2 | 7.88e-07 | 5 |
| i8,i8,i8,i8,i8,i8 | warm | 128 | 136 | 23606 [22135-24098] | 189 [180-192] | 23414 [21946-23905] | 364.4 | 618.5 | 555.7 | 5.31e-07 | 5 |
| i8,i8,i8,i8,t5,i8 | warm | 128 | 136 | 25929 [25692-26146] | 133 [119-309] | 25709 [25572-26012] | 404.0 | 394.1 | 329.3 | 5.31e-07 | 5 |

| spec | chunk | temp | peak cut vs i8 | decode-phase vs i8 (seed-paired median [min-max]) | wall vs i8 | step-median vs i8 |
|---|---|---|---|---|---|---|
| i8,i8,i8,i8,t5,i8 | 0 | cold | 1.725x | 1.316x [1.258-1.357] | 1.314x | 1.315x |
| i8,i8,i8,i8,t5,i8 | 0 | warm | 1.725x | 1.350x [1.244-1.401] | 1.325x | 1.345x |
| i8,i8,i8,i8,t5,i8 | 32 | warm | 1.679x | 1.138x [1.091-1.193] | 1.130x | 1.147x |
| i8,i8,i8,i8,t5,i8 | 64 | cold | 1.639x | 1.162x [1.103-1.193] | 1.115x | 1.148x |
| i8,i8,i8,i8,t5,i8 | 64 | warm | 1.639x | 1.126x [1.089-1.179] | 1.120x | 1.139x |
| t5,t5,t5,t5,t5,t5 | 64 | cold | 4.318x | 1.286x [1.268-1.320] | 1.241x | 1.293x |
| t5,t5,t5,t5,t5,t5 | 64 | warm | 4.314x | 1.256x [1.178-1.326] | 1.243x | 1.251x |
| i8,i8,i8,i8,t5,i8 | 128 | warm | 1.569x | 1.098x [1.071-1.171] | 1.094x | 1.103x |

loads 1.22509765625 5.68408203125 n 70

Notes:
- At CHUNK 64, i8sd steps take 222-227 ms and gu-t5f steps 254-262 ms. The t5f premium per step is about 30-40 ms, against about 31 ms at CHUNK 0 (95 vs 126 ms). The extra rows cost both formats about the same per row (~2 ms per 8 rows per step for i8). So the absolute expand premium stays roughly fixed while the denominator grows. That is dilution inside the step, not a cheaper expand.
- Decode-phase ratio vs chunk (gu-t5f, warm): 1.350x (0) -> 1.138x (32) -> 1.126x (64) -> 1.098x (128). Cold at 64: 1.162x.
- Peak grows with chunk for both formats (i8 532 -> 577 -> 619 MB at chunk 0 / 64 / 128; gu-t5f 308 -> 352 -> 394 MB), about +43 MB per 64 rows regardless of format. So the cut erodes from 1.725x (0) to 1.639x (64) to 1.569x (128).
- Pure-decode baseline (CHUNK 0, same run): 1.316x cold / 1.350x warm. This is in line with rq57's 1.278x warm at NB 8.

## Verdict

**Not viable (near miss).** At the target point (NB 8 + 64-row chunk), gu-only t5f keeps a 1.639x lower whole-process peak and max rel err 5.31e-07. But the decode phase is 1.162x i8sd cold [1.103-1.193] and 1.126x warm [1.089-1.179], so the <= 1.1x bar is missed on both temps. Request wall (load + mixed steps) is 1.115x / 1.120x.

- Why: a prefill chunk in every step amortizes the t5f expand much better than plain batching does (decode-phase 1.35x -> 1.13x). But the remaining premium of about 30-40 ms per step is a fixed expand cost, and only bigger chunks dilute it further. CHUNK 128 crosses on warm (1.098x), but there the peak cut shrinks to 1.569x, because the mixed-row working set grows by about 43 MB per 64 rows for both formats. Cold at 128 was not measured.
- All-t5f at CHUNK 64: 4.32x lower peak at 1.286x cold / 1.256x warm decode-phase. Not close.

## Pair files this wave

- No pair or Quant Chief report reached this lane since the 05:42 note, so there are no pair files to link. The 10:46 MT push clone shows JuniorLLM main still at bf67f2e (the 05:42 note), so no Trit Pack, Handshake or LLC push has landed in the last 6 hours and there is no path overlap.

## Next question

At CHUNK 128 the decode phase crosses 1.1x on warm, but the peak cut is down to 1.569x and falling by about 0.07x per 64 rows. The per-chunk working set (+43 MB per 64 rows, the same for both formats) is what erodes it. If the mixed step streams the prefill chunk through the shared arena in fixed 32-row sub-blocks per expanded tile (same tile, several dots), does the peak growth stop? And does gu-only t5f then hold >= 1.5x lower peak while the decode phase stays <= 1.1x i8sd at CHUNK 128 and 256, cold and warm, with err <= 1e-6?

close: 5f8944b9c9c48227
