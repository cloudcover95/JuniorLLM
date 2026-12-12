---
local: true
date: 2026-12-12
wave: "2026-12-12 14:49 fire (bench 14:50-14:54 MT, 5 seeds x 2 fresh-process reps per mode plus 1 profiled process per mode per seed, 25 timed warm steps after 3 warm-ups, mode order rotated per seed, seed start gated to 1-min load < 2.0; observed load 1.59-3.20). No quant pair reports reached this run. Question = the 10:48 note's next question."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: not-viable
verdict_detail: "Target was t5sx step <= 1.3x i8sd persy at total peak >= 3.0x below it. Today's t5sx path (t5f) is 1.90x i8sd step at 3.26x lower total peak. Per-op split: the LUT take is 51% of t5f worker time, the code->intp copy 28%, and the dot only 21%. A two-stage take (int8 LUT5 into a persistent int8 tile, then int8->f32) is slower at 2.20x, with peak 3.05x. Byte-pair LUT10 is slower still: int8 2.64x at 2.94x peak, f32 2.32x at 2.46x peak. In numpy the take costs about the same per index whatever the element width, so a narrower LUT doesn't help. Memory-only win unchanged, no speed path found."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, decode, int8, i8sd, t5sx, lut, take, profile, b1, numpy, not-viable]
---

# B 1, one bitnetd layer: t5sx step split per op. The LUT take is 51% of the time; a two-stage int8 take (2.20x i8sd) and byte-pair LUT10 (2.32-2.64x) are both slower than today's 1.90x. Not viable

Previous note: [[2026-12-12_1048_b1-persistent-per-worker-scratch-tile-i8sd-scratch-1p06x-nominal-step-0p98x-t5sx-total-peak-3p25x-below-int8-at-1p66x-step-viable-on-memory-only]]. With persistent per-worker tiles it measured total layer peak 3.26x lower for t5sx than i8sd, but the step was 1.73x slower. It asked for a per-op split of the t5sx step and a two-stage take, with a target of step <= 1.3x i8sd persy at total peak >= 3.0x below.

Not a repeat: no earlier note profiled the t5sx step per op or changed the LUT width or shape (int8 LUT5, 10-trit byte-pair LUT).

## Question

One bitnetd decoder layer (D 2560, F 6912; q, k, v, o, gate+up, down), B 1, 8 workers, all modes with persistent tiles and preallocated Y/XT (persy). (1) Where does t5sx step time go: code->intp copy, LUT take, int8->f32 convert, or dot? (2) Does any of these LUT variants bring the t5sx step to <= 1.3x i8sd at total peak >= 3.0x below it?
- two-stage: int8 LUT5 into an int8 tile, then int8->f32
- byte-pair 65536x10 LUT, int8
- byte-pair 65536x10 LUT, f32

## Method

- Codes: the local 2026-12-11 10:43 code set (`/workspace/bench1043_1211/codes`). No downloads, numpy 2.5.4 only, nothing bound, no network.
- Kernels:
  - `i8`: i8sd persy.
  - `t5f`: t5sx persy, as in the 10:48 note.
  - `t5b`: intp copy, then take from the 256x5 **int8** LUT into a persistent int8 tile, then copyto the f32 tile, then dot.
  - `t5w`: codes viewed as uint16 byte pairs (the odd last byte of `down` goes through LUT5), take from a 65536x10 int8 LUT (655 KB), then convert and dot.
  - `t5wf`: the same byte pairs, taken from a 65536x10 f32 LUT (2.6 MB) straight into the f32 tile.
- Skipping the intp copy is not possible in numpy: `np.take` casts non-intp indices into its own intp temporary. So `t5b` keeps the explicit copy into the persistent intp tile, and the comparison isolates the LUT width.
- Total peak = VmHWM minus VmRSS before weight load, plus LUT10 bytes where used. Step ratios are of medians, with paired per-seed ranges vs i8 in brackets.
- Per-op times come from separate profiled processes using perf_counter around each op in each worker. They are used only for shares, never for step medians, because profiling inflates the step.
- Seeds 12121449-12121453.
- Error = max rel vs a float64 int8 reference on gate+up, down and q.
- This wave's absolute times run about 1.3x slower than the 10:48 wave for every mode (higher box load). Only ratios within a seed are compared.

Command, from `/workspace/bench1449_1212` (codes symlinked):

```bash
#!/bin/bash
cd /workspace/bench1449_1212
MODES="i8 t5f t5b t5w t5wf"
for s in 1 2 3 4 5; do
  n=0
  while [ "$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)" -ge 2 ] && [ $n -lt 15 ]; do sleep 20; n=$((n+1)); done
  echo "seed $s load $(cut -d' ' -f1 /proc/loadavg) $(date +%H:%M:%S)"
  ORD=$(echo $MODES | tr ' ' '\n' | awk -v s=$s '{a[NR]=$0} END{for(i=0;i<NR;i++) print a[(i+s)%NR+1]}')
  for m in $ORD; do for rep in 1 2; do python3 rq46.py $m $((12121448 + s)) >> run.jsonl 2>> run.err; done; python3 rq46.py $m $((12121448 + s)) prof >> run.jsonl 2>> run.err; done
done
echo DONE $(date +%H:%M:%S)
```

Inline script `rq46.py`:

```python
#!/usr/bin/env python3
# rq46.py - B1 one bitnetd layer (D 2560, F 6912), 8 workers, persistent tiles + preallocated Y/XT (persy) for every mode.
# KERN: i8   = i8sd: int8 rows -> f32 tile copyto -> np.dot (900k arena)
#       t5f  = t5sx today: uint8 codes -> intp idx copyto -> take 256x5 f32 LUT -> f32 tile -> dot (820k arena)
#       t5b  = two-stage: uint8 codes -> intp idx -> take 256x5 int8 LUT -> persistent int8 tile -> copyto f32 tile -> dot
#       t5w  = byte-pair: codes viewed as uint16 -> intp idx (n5/2) -> take 65536x10 int8 LUT -> int8 tile -> copyto f32 -> dot
#       t5wf = byte-pair into f32 directly: uint16 -> intp -> take 65536x10 f32 LUT -> f32 tile -> dot
# argv: KERN SEED [prof]. prof=1 times each op per worker (separate process; not used for step medians).
# numpy only, no network, nothing bound.
import os, sys, time, json
import numpy as np
from concurrent.futures import ThreadPoolExecutor
KERN = sys.argv[1]; SEED = int(sys.argv[2]); PROF = len(sys.argv) > 3; NREP = 25
C = "codes"; W, B = 8, 1
meta = json.load(open(f"{C}/meta.json"))
P3 = 3 ** np.arange(5, dtype=np.int64)
LUT5 = np.where(np.arange(256)[:, None] < 243, (np.arange(256)[:, None] // P3[None, :]) % 3 - 1, 0).astype(np.int8)
LUT5F = np.ascontiguousarray(LUT5.astype(np.float32))
pool = ThreadPoolExecutor(W)
def st(key):
    for l in open("/proc/self/status"):
        if l.startswith(key): return int(l.split()[1]) * 1024
r0 = st("VmRSS:")
if KERN in ("t5w", "t5wf"):
    u = np.arange(65536, dtype=np.uint16).view(np.uint8).reshape(65536, 2)  # little-endian byte pairs
    L10 = np.concatenate([LUT5[u[:, 0]], LUT5[u[:, 1]]], axis=1)
    L10 = np.ascontiguousarray(L10 if KERN == "t5w" else L10.astype(np.float32))
ARENA = 900000 if KERN == "i8" else 820000
def cols(m): return m["i"] if KERN == "i8" else m["n5"] * 5
def rows(m): return max(1, ARENA // (cols(m) * 4))
gs = {k: np.fromfile(f"{C}/{k}.g", dtype=np.float32) for k in meta}
X0 = {k: np.random.default_rng(SEED * 100 + j).standard_normal((B, m["i"])).astype(np.float32) for j, (k, m) in enumerate(meta.items())}
r1 = st("VmRSS:")
if KERN == "i8": Ws = {k: np.fromfile(f"{C}/{k}.i8", dtype=np.int8).reshape(m["o"], m["i"]) for k, m in meta.items()}
else: Ws = {k: np.fromfile(f"{C}/{k}.t5sx", dtype=np.uint8).reshape(m["o"], m["n5"]) for k, m in meta.items()}
r2 = st("VmRSS:")
nf = max(rows(m) * cols(m) for m in meta.values())
TF = [np.empty(nf, np.float32) for _ in range(W)]
T8 = [np.empty(nf, np.int8) for _ in range(W)] if KERN in ("t5b", "t5w") else None
ni = max(rows(m) * (m["n5"] if KERN in ("t5f", "t5b") else m["n5"] // 2 + 1) for m in meta.values())
TI = [np.empty(ni, np.intp) for _ in range(W)] if KERN != "i8" else None
YP = {k: np.empty((m["o"], B), np.float32) for k, m in meta.items()}
XP = {}
for k, m in meta.items():
    a = np.zeros((cols(m), B), np.float32); a[:m["i"]] = X0[k].T; XP[k] = a
PT = np.zeros((W, 4))  # idx, take, cvt, dot (seconds, summed)
def step():
    for k, m in meta.items():
        o, n5 = m["o"], m["n5"]; w = Ws[k]; R = rows(m); c = cols(m); XT = XP[k]; Y = YP[k]
        h = n5 // 2; odd = n5 % 2
        def work(x, a0, a1):
            s = TF[x][:R * c].reshape(R, c)
            pc = time.perf_counter if PROF else None
            for a in range(a0, a1, R):
                b = min(a + R, a1); r = b - a
                if PROF: t0 = pc()
                if KERN == "i8":
                    t1 = t0 if PROF else 0
                    np.copyto(s[:r], w[a:b], casting="unsafe")
                    if PROF: t2 = t3 = pc()
                elif KERN in ("t5f", "t5b"):
                    ib = TI[x][:R * n5].reshape(R, n5)
                    np.copyto(ib[:r], w[a:b])
                    if PROF: t1 = pc()
                    if KERN == "t5f":
                        np.take(LUT5F, ib[:r], axis=0, out=s[:r].reshape(r, n5, 5), mode="clip")
                        if PROF: t2 = t3 = pc()
                    else:
                        s8 = T8[x][:R * c].reshape(R, c)
                        np.take(LUT5, ib[:r], axis=0, out=s8[:r].reshape(r, n5, 5), mode="clip")
                        if PROF: t2 = pc()
                        np.copyto(s[:r], s8[:r], casting="unsafe")
                        if PROF: t3 = pc()
                else:
                    ib = TI[x][:R * h].reshape(R, h)
                    np.copyto(ib[:r], w[a:b, :2 * h].view(np.uint16))
                    if odd:
                        il = TI[x][R * h:R * h + R]; np.copyto(il[:r], w[a:b, n5 - 1])
                    if PROF: t1 = pc()
                    dst = T8[x][:R * c].reshape(R, c) if KERN == "t5w" else s
                    np.take(L10, ib[:r], axis=0, out=dst[:r, :10 * h].reshape(r, h, 10), mode="clip")
                    if odd:
                        np.take(LUT5 if KERN == "t5w" else LUT5F, il[:r], axis=0, out=dst[:r, 10 * h:], mode="clip")
                    if PROF: t2 = pc()
                    if KERN == "t5w": np.copyto(s[:r], dst[:r], casting="unsafe")
                    if PROF: t3 = pc()
                np.dot(s[:r], XT, out=Y[a:b])
                if PROF:
                    t4 = pc(); PT[x] += (t1 - t0, t2 - t1, t3 - t2, t4 - t3)
        list(pool.map(lambda cc: work(*cc), [(x, o * x // W, o * (x + 1) // W) for x in range(W)]))
        Y *= gs[k][:, None]
for _ in range(3): step()
PT[:] = 0
T = []
for _ in range(NREP):
    t = time.perf_counter(); step(); T.append((time.perf_counter() - t) * 1e3)
h2 = st("VmHWM:")
err = {}
for k in ("gu", "down", "q"):
    m = meta[k]; Q = np.fromfile(f"{C}/{k}.i8", dtype=np.int8).reshape(m["o"], m["i"]).astype(np.float64)
    ref = (X0[k].astype(np.float64) @ Q.T)[0] * gs[k]; y = YP[k][:, 0].astype(np.float64)
    err[k] = float(np.abs(y - ref).max() / np.abs(ref).max())
T = np.array(T)
d = dict(mode=KERN, prof=PROF, seed=SEED, load=os.getloadavg()[0], weight_bytes=int(sum(w.nbytes for w in Ws.values())),
    lut_rss=r1 - r0, total_peak=h2 - r1 + (L10.nbytes if KERN in ("t5w", "t5wf") else 0), lut_bytes=int(L10.nbytes) if KERN in ("t5w", "t5wf") else 0, scratch_peak=h2 - r2,
    med_ms=float(np.median(T)), p10_ms=float(np.percentile(T, 10)), p90_ms=float(np.percentile(T, 90)), max_rel=err)
if PROF: d["op_ms_per_step_per_worker"] = dict(zip(("idx", "take", "cvt", "dot"), (PT.sum(0) / W / NREP * 1e3).round(3).tolist()))
print(json.dumps(d))
```

## Results

| mode | weights MB | LUT10 MB | step median ms (min-max) | step vs i8 (paired) | scratch peak MB | total peak MB | i8 peak / mode peak | max rel err |
|---|---|---|---|---|---|---|---|---|
| i8 (i8sd persy) | 69.47 | 0 | 7.86 (6.55-8.87) | 1.00x | 7.57 | 77.07 | 1.00x | 3.8e-7 |
| t5f (t5sx persy today) | 13.90 | 0 | 14.96 (12.25-15.95) | 1.90x (1.72-2.39) | 9.73 | 23.65 | 3.26x | 3.9e-7 |
| t5b two-stage int8 take + cvt | 13.90 | 0 | 17.34 (14.40-21.35) | 2.20x (1.86-3.24) | 11.37 | 25.29 | 3.05x | 3.9e-7 |
| t5w byte-pair LUT10 int8 + cvt | 13.90 | 0.66 | 20.75 (17.79-25.98) | 2.64x (2.32-3.83) | 11.66 | 26.17 | 2.94x | 3.9e-7 |
| t5wf byte-pair LUT10 f32 | 13.90 | 2.62 | 18.26 (15.98-21.71) | 2.32x (2.19-3.28) | 14.83 | 31.31 | 2.46x | 3.9e-7 |

Per-op worker time, ms per step per worker (share). Medians of 5 profiled processes:

| mode | code->intp copy | take / i8 copyto | int8->f32 cvt | dot |
|---|---|---|---|---|
| i8 (i8sd persy) | 0 (0%) | 4.18 (58%) | 0 (0%) | 3.08 (42%) |
| t5f (t5sx persy today) | 3.55 (28%) | 6.55 (51%) | 0 (0%) | 2.69 (21%) |
| t5b two-stage int8 take + cvt | 3.52 (21%) | 6.52 (39%) | 3.85 (23%) | 2.93 (17%) |
| t5w byte-pair LUT10 int8 + cvt | 4.19 (21%) | 7.52 (38%) | 4.4 (22%) | 3.5 (18%) |
| t5wf byte-pair LUT10 f32 | 4.61 (25%) | 9.5 (52%) | 0.02 (0%) | 4.08 (22%) |

| target | result | status |
|---|---|---|
| t5sx step <= 1.3x i8sd persy | best 1.90x (t5f, today's path); t5b 2.20x, t5wf 2.32x, t5w 2.64x | missed |
| total peak >= 3.0x below i8sd | t5f 3.26x, t5b 3.05x, t5w 2.94x, t5wf 2.46x | met by t5f and t5b only |

## Verdict

**Not viable.** No LUT variant gets close to the 1.3x step target.
- The take dominates t5sx: 51% of worker time, plus 28% for the intp copy it needs. Its dot is cheaper than i8sd's because the f32 tile is already hot.
- The take costs about the same per index whether it writes 5 int8 or 5 f32 values (t5b take 6.52 vs t5f 6.55 ms). A narrower LUT therefore only adds a convert pass, about +3.9 ms.
- Halving the index count with byte pairs makes each gather 2x wider and the LUT bigger than L1/L2, so the take gets slower, not faster.
- t5sx in numpy stays memory-only: 3.26x lower total peak at 1.90x step. Keep `t5f` as the t5sx kernel. The two-stage and byte-pair LUT lines are closed.

## Pair files this wave

No quant pair reports reached this run, so there are no pair files to link. The latest ledger entry is JuniorHome `docs/ledger/2026-12-12_0505.md`.

## Next question

Drop the weight-side take and use a T-MAC-style activation LUT instead. For B 1, per site per step, build a table Tx[g, c] = dot(LUT5[c], x[5g:5g+5]) for the 243 codes of each 5-column group, which is n5 x 256 f32 per site. Each output row is then y[r] = sum_g Tx[g, code[r, g]], one gather of n5 per row with no f32 weight tile and no dot. Target: t5sx step <= 1.3x i8sd persy (including the table build), at total peak >= 3.0x below it, with max rel err <= 1e-6.

close: 5cad3b05b80956b8
