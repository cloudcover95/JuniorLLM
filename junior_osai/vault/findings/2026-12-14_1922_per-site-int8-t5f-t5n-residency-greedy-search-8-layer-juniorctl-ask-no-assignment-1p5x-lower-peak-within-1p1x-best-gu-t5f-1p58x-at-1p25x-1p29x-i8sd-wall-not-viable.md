---
local: true
date: 2026-12-14
wave: "2026-12-14 18:42 fire (bench 18:45-19:20 MT: phase 1 = 9 single-site specs x cold/warm x 3 seeds = 54 fresh processes; phase 2 = 9 candidate specs x cold/warm x 5 seeds = 90 fresh processes; spec order and cold/warm order alternated per seed, seed start gated to 1-min load < 2.0; observed load 1.54-4.80). No pair report reached this lane since 14:41 MT. Question = the 14:41 note's next question."
roadmap_item: "JuniorLLM docs/BETA_TO_OS.md Live beta step 2: juniorctl ask (one request: load + prefill + decode) / JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767"
verdict: not-viable
verdict_detail: "Target (whole-process peak >= 1.5x below all-int8 i8sd at request wall <= 1.1x, cold and warm, err <= 1e-6) missed. No per-site assignment of q k v o gu down over {int8, t5sx/t5f, gu t5n} meets both bars at 8 layers. The cheapest assignments that reach 1.5x are gu-only t5f (1.583x lower peak, 384.5 vs 608.7 MB, at 1.247x cold / 1.293x warm i8sd wall) and q k v o down t5f with gu int8 (1.549x at 1.269x / 1.317x). The only spec within ~1.1x wall (k v o t5f) cuts peak just 1.11x. Exact: max rel err 5.88e-7."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, juniorctl, end-to-end, multi-layer, shared-arena, cold-start, prefill, decode, t5sx, t5f, t5n, int8, i8sd, per-site, mixed-residency, greedy-search, pareto, process-peak, numpy, not-viable]
---

# Per-site int8 / t5f / t5n residency search over an 8-layer juniorctl ask request: no assignment gives 1.5x lower peak within 1.1x i8sd wall. Best qualifying pick is gu-only t5f, 1.58x lower peak at 1.25x / 1.29x wall. Not viable

Previous note: [[2026-12-14_1441_interleaved-int4-gu-arithmetic-unpack-t5a-t5b-and-split-nibble-tile-8-layer-juniorctl-ask-2p22x-lower-peak-at-1p69x-1p81x-i8sd-wall-slower-than-nibble-lut-not-viable]]. It found that arithmetic nibble unpack (t5a/t5b) is slower than the nibble LUT take, and it called the numpy gu-decode series exhausted. Its next step was to stop tuning the gu kernel and choose residency per site instead.

Not a repeat. Earlier notes tested whole-model modes only: i8, t5f everywhere, t5m (gu int8, rest t5f), and t5n/t5a/t5b (gu nibbles, rest t5f). No earlier note varies residency per site or reports a Pareto front over assignments.

## Question

At 8 layers of the cold B1 juniorctl ask request (load + B512 prefill + 64 B1 decode steps, one shared arena and tile set), each of q k v o gu down can independently be int8-resident or t5sx/t5f, and gu can also be t5n. Is there an assignment whose whole-process peak is >= 1.5x below all-int8 i8sd at request wall <= 1.1x, cold and warm, err <= 1e-6? What is the Pareto front of peak cut vs wall?

## Method

- rq56.py = rq55.py with a per-site spec argument (`q,k,v,o,gu,down`, each `i8` | `t5`, and gu may also be `t4` = t5n). The kernels are unchanged from rq54/rq55: i8 uses copyto into a 900k-float tile + dot; t5 uses the t5f intp index tile + 243 x 5 f32 LUT take; t4 uses per-layer expansion of .t5sx to interleaved nibbles, with packed gu freed before the next layer, then a 256 x 2 f32 LUT take. Load runs per layer, with each site read in its own format. One X/Y arena and one per-worker tile set are sized only for the kinds present. Shape is D 2560, F 6912, 8 layers, 8 workers, BLAS 1 thread per call. Numpy only, no network, nothing bound.
- Phase 1 (marginals): all-i8, all-t5 and each single-site flip from all-i8 (q/k/v/o/gu/down -> t5, gu -> t4), cold and warm, 3 seeds. For each flip: MB of peak saved and seed-paired +ms wall. An additive model then predicted all 96 assignments, and the greedy order was ranked by MB saved per ms added.
- Phase 2 (confirm): the greedy chain plus the predicted front, 9 specs x cold/warm x 5 seeds as fresh processes. Spec order was reversed and temp order swapped on even seeds, and each seed start waited for 1-min load < 2.
- Peak = VmHWM - RSS before load (ru_maxrss is also reported; it includes the ~64 MB interpreter + inputs baseline). Error is max rel vs an f64 reference built from each site's own int8 codes: last-layer decode output for all 6 sites, plus layer-0 prefill rows 0-3 for all 6 sites.
- Bench dir /workspace/bench1842_1214 (codes -> /workspace/bench1043_1211/codes, layers -> /workspace/bench0546_1214/layers). Files: rq56.py, run1.sh / run2.sh, analyze1.py, predict.py, analyze2.py, p1.jsonl, p2.jsonl.

Command:

```bash
cd /workspace/bench1842_1214
./run1.sh    # phase 1: for s in 1 2 3; for t in cold warm; for spec in <9 specs>; python3 rq56.py $spec $t $((12141842+s)) 8 >> p1.jsonl
python3 analyze1.py && python3 predict.py
./run2.sh    # phase 2: for s in 1..5; for t in cold warm; for spec in <9 candidates>; python3 rq56.py $spec $t $((12141942+s)) 8 >> p2.jsonl
python3 analyze2.py
```

Full rq56.py:

```python
#!/usr/bin/env python3
# rq56.py - per-site residency spec (12-14 18:42 fire). Built from rq55.py (14:41); kernels unchanged:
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
SPEC, TEMP, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3]); NL = int(sys.argv[4]); B = 512; NDEC = 64; W = 8; C = "codes"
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
XD = {i: rng.standard_normal((NDEC, i)).astype(np.float32) for i in widths}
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
for l, k in [(l, k) for l in range(NL) for k in SITES]:
    Y = site(k, XIN[meta[k]["i"]], l)
    if l == 0: pre_ref[k] = Y[:, :4].T.astype(np.float64).copy()
t2 = time.perf_counter()
dec_ref = {}; DT = []
for s in range(NDEC):
    ts = time.perf_counter()
    for l, k in [(l, k) for l in range(NL) for k in SITES]:
        Y = site(k, XD[meta[k]["i"]][s:s + 1], l)
        if s == NDEC - 1 and l == NL - 1: dec_ref[k] = Y[:, 0].astype(np.float64).copy()
    DT.append((time.perf_counter() - ts) * 1e3)
t3 = time.perf_counter()
hwm = st("VmHWM:"); maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024; rb = rbytes() - io0
wb = int(sum(w.nbytes for Ws in WsL for w in Ws.values())); del WsL
# error vs f64 reference from each site's own int8 codes: last layer decode (all 6 sites), layer 0 prefill rows 0-3 (all 6)
err = {}
for k in SITES:
    m = meta[k]
    for tag, d, g, got, xin in (("dec", LD[-1], gsL[-1][k], dec_ref[k][None, :], XD[m["i"]][NDEC - 1:NDEC]),
                                ("pre", LD[0], gsL[0][k], pre_ref[k], XIN[m["i"]][:4])):
        Q = np.fromfile(f"{d}/{k}.i8", dtype=np.int8).reshape(m["o"], m["i"]).astype(np.float64)
        ref = (xin.astype(np.float64) @ Q.T) * g[None, :]
        err[f"{k}_{tag}"] = float(np.abs(got - ref).max() / np.abs(ref).max())
DT = np.array(DT)
print(json.dumps(dict(spec=SPEC, temp=TEMP, seed=SEED, nl=NL, load=os.getloadavg()[0], weight_bytes=wb,
    read_bytes=rb, proc_peak=hwm - r0, rss0=r0, vmhwm=hwm, ru_maxrss=maxrss, wall_ms=(t3 - t0) * 1e3, load_ms=(t1 - t0) * 1e3,
    prefill_ms=(t2 - t1) * 1e3, decode_ms=(t3 - t2) * 1e3, dec_step_med=float(np.median(DT)), max_rel=max(err.values()), err=err)))
```

## Results

### Phase 1: single-site flips from all-i8 (8 layers, 3 seeds, median [min-max] ms)

| spec q,k,v,o,gu,down | temp | wall ms | decode ms | proc peak MB | weights MB | n |
|---|---|---|---|---|---|---|
| i8,i8,i8,i8,i8,i8 | cold | 6625 [6425-6818] | 5058 | 608.7 | 555.7 | 3 |
| i8,i8,i8,i8,i8,i8 | warm | 6528 [6246-6634] | 5181 | 608.7 | 555.7 | 3 |
| i8,i8,i8,i8,i8,t5 | cold | 7288 [6897-7650] | 5865 | 497.8 | 442.5 | 3 |
| i8,i8,i8,i8,i8,t5 | warm | 7253 [7226-7442] | 5786 | 497.8 | 442.5 | 3 |
| i8,i8,i8,i8,t4,i8 | cold | 8015 [7672-9008] | 6564 | 497.8 | 414.2 | 3 |
| i8,i8,i8,i8,t4,i8 | warm | 8489 [8329-8508] | 7024 | 497.8 | 414.2 | 3 |
| i8,i8,i8,i8,t5,i8 | cold | 7973 [7032-8488] | 6523 | 384.5 | 329.3 | 3 |
| i8,i8,i8,i8,t5,i8 | warm | 7914 [7463-7996] | 6571 | 384.5 | 329.3 | 3 |
| i8,i8,i8,t5,i8,i8 | cold | 6448 [6114-7409] | 5007 | 569.0 | 513.8 | 3 |
| i8,i8,i8,t5,i8,i8 | warm | 6500 [6272-6630] | 5120 | 569.0 | 513.8 | 3 |
| i8,i8,t5,i8,i8,i8 | cold | 6331 [5783-7102] | 4862 | 600.8 | 545.3 | 3 |
| i8,i8,t5,i8,i8,i8 | warm | 6394 [6327-6435] | 4970 | 600.8 | 545.3 | 3 |
| i8,t5,i8,i8,i8,i8 | cold | 6519 [6087-6700] | 4941 | 600.8 | 545.3 | 3 |
| i8,t5,i8,i8,i8,i8 | warm | 6527 [6422-6662] | 5175 | 600.8 | 545.3 | 3 |
| t5,i8,i8,i8,i8,i8 | cold | 6635 [6311-7063] | 5166 | 569.0 | 513.8 | 3 |
| t5,i8,i8,i8,i8,i8 | warm | 6938 [6505-7023] | 5579 | 569.0 | 513.8 | 3 |
| t5,t5,t5,t5,t5,t5 | cold | 9459 [9363-9789] | 8043 | 165.7 | 111.2 | 3 |
| t5,t5,t5,t5,t5,t5 | warm | 9620 [9563-10071] | 8238 | 165.7 | 111.2 | 3 |

| flip | MB peak saved | +ms wall cold | +ms wall warm | MB/ms (mean of cold/warm) |
|---|---|---|---|---|
| down->t5 | 110.9 | +663 | +808 | 0.151 |
| gu->t4 | 110.9 | +1390 | +1981 | 0.066 |
| gu->t5 | 224.1 | +1348 | +1362 | 0.165 |
| o->t5 | 39.7 | -177 | -27 | free (delta within noise) |
| v->t5 | 7.9 | -294 | -93 | free (delta within noise) |
| k->t5 | 7.9 | -119 | -1 | free (delta within noise) |
| q->t5 | 39.7 | +10 | +496 | 0.157 |

Greedy order by MB saved per ms added: o, k, v (no measurable cost; the negative deltas are noise) -> gu t5 (0.165 MB/ms) -> q (0.157) -> down (0.151) -> gu t4 (0.066). gu t4 is dominated by gu t5: it saves half the bytes at the same or higher cost, and its load briefly holds packed + nibble gu, so its peak equals down-t5's.

Additive-model prediction (all 96 assignments). The prediction is optimistic on wall, since flips do not add linearly: all-t5 predicted 1.22x / 1.39x, measured 1.55x / 1.54x.

| spec | pred peak cut | pred wall cold | pred wall warm |
|---|---|---|---|
| i8,t5,t5,t5,i8,i8 | 1.100x | 0.911x | 0.981x |
| t5,t5,t5,t5,i8,i8 | 1.185x | 0.912x | 1.057x |
| i8,t5,t5,t5,i8,t5 | 1.376x | 1.011x | 1.105x |
| t5,t5,t5,t5,i8,t5 | 1.512x | 1.012x | 1.181x |
| i8,t5,t5,t5,t5,i8 | 1.850x | 1.114x | 1.190x |
| t5,t5,t5,t5,t5,i8 | 2.103x | 1.116x | 1.266x |
| i8,t5,t5,t5,t5,t5 | 2.790x | 1.214x | 1.314x |
| t5,t5,t5,t5,t5,t5 | 3.410x | 1.216x | 1.390x |
predicted hits (cut>=1.5, both walls<=1.1): []

### Phase 2: confirmation, 5 seeds x cold/warm, fresh processes (median [min-max])

| spec q,k,v,o,gu,down | temp | wall ms | load ms | prefill ms | decode ms | step ms | proc peak MB | ru_maxrss MB | weights MB | read MB | max rel err | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i8,i8,i8,i8,i8,i8 | cold | 6169 [5342-6677] | 616 [428-691] | 1069 [1014-1192] | 4346 [3900-4981] | 68.5 | 608.7 | 672.3 | 555.7 | 555.7 | 5.88e-07 | 5 |
| i8,i8,i8,i8,i8,i8 | warm | 5921 [5281-6655] | 210 [200-327] | 1116 [972-1226] | 4499 [4109-5256] | 69.3 | 608.7 | 672.2 | 555.7 | 0.0 | 5.88e-07 | 5 |
| i8,t5,t5,t5,i8,i8 | cold | 6640 [6132-7067] | 387 [352-454] | 1189 [1062-1253] | 4982 [4701-5514] | 78.6 | 548.4 | 611.9 | 492.8 | 492.8 | 5.88e-07 | 5 |
| i8,t5,t5,t5,i8,i8 | warm | 6337 [5956-20428] | 178 [175-12829] | 1211 [1091-1943] | 4963 [4555-5656] | 77.4 | 548.4 | 612.0 | 492.8 | 0.0 | 5.88e-07 | 5 |
| i8,t5,t5,t5,i8,t5 | cold | 7826 [7171-7961] | 322 [273-371] | 1192 [1153-1321] | 6263 [5637-6461] | 96.5 | 435.2 | 498.7 | 379.6 | 379.6 | 5.88e-07 | 5 |
| i8,t5,t5,t5,i8,t5 | warm | 7171 [6703-7936] | 145 [138-234] | 1108 [1095-1274] | 5918 [5467-6512] | 93.2 | 435.2 | 498.8 | 379.6 | 0.0 | 5.88e-07 | 5 |
| t5,t5,t5,t5,i8,t5 | cold | 7890 [7297-8666] | 427 [240-854] | 1152 [1013-1235] | 6221 [5857-6660] | 97.5 | 392.9 | 456.5 | 337.7 | 337.7 | 5.88e-07 | 5 |
| t5,t5,t5,t5,i8,t5 | warm | 7698 [7496-8006] | 131 [124-147] | 1241 [1107-1312] | 6365 [6085-6600] | 98.1 | 392.9 | 456.5 | 337.7 | 0.0 | 5.88e-07 | 5 |
| i8,i8,i8,i8,t5,i8 | cold | 7752 [7336-8167] | 385 [248-696] | 1174 [1096-1199] | 6266 [5899-6720] | 98.5 | 384.5 | 448.2 | 329.3 | 329.3 | 5.88e-07 | 5 |
| i8,i8,i8,i8,t5,i8 | warm | 7658 [6994-7962] | 146 [136-308] | 1234 [1119-2117] | 6157 [5396-6515] | 95.9 | 384.5 | 448.0 | 329.3 | 0.0 | 5.88e-07 | 5 |
| i8,t5,t5,t5,t5,i8 | cold | 8179 [7985-8625] | 269 [208-292] | 1171 [1035-1308] | 6755 [6396-7360] | 106.8 | 321.9 | 385.4 | 266.3 | 266.3 | 5.88e-07 | 5 |
| i8,t5,t5,t5,t5,i8 | warm | 7824 [7285-8208] | 105 [103-120] | 1116 [991-1333] | 6601 [6174-6859] | 103.7 | 321.9 | 385.5 | 266.3 | 0.0 | 5.88e-07 | 5 |
| t5,t5,t5,t5,t5,i8 | cold | 8461 [8100-8735] | 213 [189-351] | 1144 [998-1274] | 6974 [6750-7375] | 109.2 | 279.4 | 342.7 | 224.4 | 224.4 | 5.88e-07 | 5 |
| t5,t5,t5,t5,t5,i8 | warm | 8042 [7626-8192] | 90 [88-103] | 1173 [1055-1237] | 6772 [6366-7048] | 106.5 | 279.4 | 342.8 | 224.4 | 0.0 | 5.88e-07 | 5 |
| t5,t5,t5,t5,t4,t5 | cold | 9422 [8826-19211] | 212 [197-219] | 1292 [1111-1495] | 7911 [7496-17518] | 124.2 | 277.7 | 341.3 | 196.1 | 111.2 | 5.88e-07 | 5 |
| t5,t5,t5,t5,t4,t5 | warm | 9590 [8975-9900] | 132 [121-137] | 1160 [1124-1309] | 8313 [7714-8457] | 130.8 | 277.7 | 341.2 | 196.1 | 0.0 | 5.88e-07 | 5 |
| t5,t5,t5,t5,t5,t5 | cold | 9191 [8613-10127] | 143 [128-351] | 1220 [1077-1355] | 7923 [7371-8460] | 125.0 | 165.7 | 229.2 | 111.2 | 111.2 | 5.88e-07 | 5 |
| t5,t5,t5,t5,t5,t5 | warm | 8951 [8658-9475] | 65 [56-100] | 1200 [1131-1263] | 7722 [7428-8147] | 122.5 | 165.7 | 229.3 | 111.2 | 0.0 | 5.88e-07 | 5 |

| spec | peak cut vs i8 (>= 1.5x) | wall vs i8 cold (<= 1.1x) | wall vs i8 warm (<= 1.1x) | hit |
|---|---|---|---|---|
| i8,t5,t5,t5,i8,i8 | 1.110x | 1.091x [0.994-1.226] | 1.126x [1.006-3.069] | no |
| i8,t5,t5,t5,i8,t5 | 1.399x | 1.259x [1.173-1.342] | 1.269x [1.141-1.306] | no |
| t5,t5,t5,t5,i8,t5 | 1.549x | 1.269x [1.199-1.457] | 1.317x [1.157-1.461] | no |
| i8,i8,i8,i8,t5,i8 | 1.583x | 1.247x [1.189-1.399] | 1.293x [1.196-1.406] | no |
| i8,t5,t5,t5,t5,i8 | 1.891x | 1.326x [1.288-1.495] | 1.351x [1.170-1.482] | no |
| t5,t5,t5,t5,t5,i8 | 2.178x | 1.338x [1.303-1.597] | 1.358x [1.231-1.502] | no |
| t5,t5,t5,t5,t4,t5 | 2.192x | 1.568x [1.516-3.114] | 1.620x [1.349-1.760] | no |
| t5,t5,t5,t5,t5,t5 | 3.674x | 1.545x [1.386-1.658] | 1.543x [1.301-1.684] | no |

Pareto front (cold): i8,i8,i8,i8,i8,i8 1.00x cut @ 1.000x ; i8,t5,t5,t5,i8,i8 1.11x cut @ 1.091x ; i8,i8,i8,i8,t5,i8 1.58x cut @ 1.247x ; i8,t5,t5,t5,t5,i8 1.89x cut @ 1.326x ; t5,t5,t5,t5,t5,i8 2.18x cut @ 1.338x ; t5,t5,t5,t5,t5,t5 3.67x cut @ 1.545x

Pareto front (warm): i8,i8,i8,i8,i8,i8 1.00x cut @ 1.000x ; i8,t5,t5,t5,i8,i8 1.11x cut @ 1.126x ; i8,t5,t5,t5,i8,t5 1.40x cut @ 1.269x ; i8,i8,i8,i8,t5,i8 1.58x cut @ 1.293x ; i8,t5,t5,t5,t5,i8 1.89x cut @ 1.351x ; t5,t5,t5,t5,t5,i8 2.18x cut @ 1.358x ; t5,t5,t5,t5,t5,t5 3.67x cut @ 1.543x

max err 5.876126169906918e-07 n 90 load 1.67 4.8

Two isolated outliers came from box stalls, not from the format: one k v o warm load of 12.8 s, and one all-t5/t4 cold run of 19.2 s. Medians are unaffected.

## Verdict

**Not viable. Not pinged.**

- No assignment meets both bars. Every spec with peak cut >= 1.5x is at >= 1.25x cold and >= 1.29x warm i8sd wall, and even the fastest seed of each is >= 1.15x. The one spec near 1.1x wall (k v o t5f, 1.09x cold / 1.13x warm) cuts peak only 1.11x.
- Why: weights are 556 MB at 8 layers and the 1.5x bar needs peak <= 406 MB, so at least ~254 MB of int8 must go packed (each flipped byte saves 0.8). That is >= 46% of weight bytes, and B1 decode is weight-stream bound. A t5f-resident weight costs about 1.5x an int8 one per decode step (gu alone is 51% of bytes: +25-29% wall; everything: +54%), so the floor is about 0.46 x 0.54, or roughly 1.25x wall. gu is the best single lever (biggest bytes, best MB/ms). q k v o + down reach the same cut at the same cost.
- The front is smooth and convex. Past 1.5x, extra memory is cheap: gu + k v o = 1.89x at 1.33x / 1.35x, gu + q k v o = 2.18x at 1.34x / 1.36x, all t5f = 3.67x at 1.55x / 1.54x. The 1.1x wall bar is the binding constraint, and per-site residency cannot lift it. Error is unchanged by format (max rel 5.88e-7 everywhere; the t5 decode is exact).

## Pair files this wave

- No pair report reached this lane since 14:41 MT. The push clone at 19:22 MT showed JuniorLLM main still at fa5458e (the 14:41 note). Local clones show only the ledger entry JuniorHome acff1ff (16:29 MT, `docs/ledger/2026-12-14_1405.md`), which touches no findings path, so there is no overlap.

## Next question

Per-site residency is capped by B1 weight streaming. At 8 layers, with the gu-only t5f assignment (1.58x lower peak), does batching decode across 4 or 8 concurrent i2sd asks (B4/B8 rows per step, one shared expand per weight tile) amortize the t5f expand enough to bring per-request wall <= 1.1x of i8sd at the same batch, cold and warm?

close: 8cca6308bdcf4bcb
