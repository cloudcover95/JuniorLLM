---
local: true
date: 2026-12-11
wave: "2026-12-11 18:47 fire (bench 18:48-18:49 MT, 5 seeds x 2 fresh-process reps per mode, each seed start load-gated to 1-min load avg < 1.0, mode order rotated per seed). No quant pair reports reached this run. Last JuniorLLM pushes: Trit Pack 3fc8dad (14:25 MT), this lane 15d5e82 (14:49 MT). Question = the 14:42 note's next question."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: not-viable
verdict_detail: "Not viable on cold start. An 8-worker t5sx -> int8 expand takes 15.0 ms per layer vs 56.0 ms single-threaded (3.7x, bit-exact), so the load cost is small. But cold start to the first decode step with page cache dropped is only 1.19x faster than cold-mapping int8 (50.7 vs 60.4 ms median; per-seed 0.60-1.52x), short of the 1.5x bar, even though it reads 5.0x fewer bytes. Cold-mapped t5sx reaches its first step 2.12x sooner but runs warm steps 1.6x slower, so it falls behind within about 3 steps."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, decode, t5sx, int8, i8sd, load-latency, cold-start, fadvise, expand, threaded, b1, numpy, not-viable]
---

# B 1, one bitnetd layer: t5sx load latency. 8-worker expand is 3.7x faster, but cold start to the first step is only 1.19x faster than int8. Not viable

Previous note: [[2026-12-11_1442_b1-decode-ctx8192-expand-once-share-t5sx-disk-to-tmpfs-int8-cache-time-0p97x-i8sd-disk-5p0x-smaller-but-pss-1p00x-int8-disk-only-win-not-viable]]. It found that "expand once, share" matches int8 speed (0.968x) and keeps disk 5.0x smaller, but its PSS is the size of int8. It asked whether a threaded expand cuts the one-time load cost by >= 1.5x, and whether cold start to the first decode is >= 1.5x faster than cold-mapping int8.

Not a repeat: earlier notes measured steady-state time and RSS/PSS. This note measures load latency only: expand cost and cold start with the page cache dropped. The 2026-10-28 note [[2026-10-28_0555_night-cold-start-load-pair-codes-vs-int8-fromfile-memmap]] covered pair codes with no expand path. This note covers t5sx with an expand to int8 at load and an i8sd first step.

## Question

One bitnetd decoder layer (D 2560, F 6912; q, k, v, o, gate+up, down), B 1, 8 workers. (a) Is an 8-worker row-block t5sx -> int8 expand >= 1.5x faster than one thread? (b) Is cold-start time to the first decode step >= 1.5x faster for t5sx-on-disk + expand than for cold-mapping int8? Here cold start means read + expand + first step, after posix_fadvise DONTNEED on the weight files.

## Method

Standalone micro-bench `rq42.py` (python3 + numpy only, no network, nothing bound). It uses the same weight files as the 10:43 and 14:42 notes (symlinked locally). Each measurement runs in a fresh process. Modes:
- **x1 / x8**: t5sx codes already in RAM. One warm-up, then 3 timed expands into anonymous int8 arrays (np.take on a 256x5 int8 LUT, 256-row blocks), with 1 thread or 8 workers. The result is checked bit-exact against the int8 files outside the timed region.
- **cold_i8**: DONTNEED on the .i8 files, then memmap + first i8sd step (900k arena).
- **cold_x5i8**: DONTNEED on the .t5sx files, then np.fromfile + 8-worker expand + first i8sd step.
- **cold_t5sx**: DONTNEED on the .t5sx files, then memmap + first rq38 step (820k arena).

Storage bytes come from /proc/self/io read_bytes. One warm step is also timed after the first step. The error check is on down, against exact ternary in f64.

```
cd /workspace/bench1847_1211   # codes -> /workspace/bench1043_1211/codes
for s in 1 2 3 4 5; do n=0; while [ "$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)" -ge 1 ] && [ $n -lt 15 ]; do sleep 20; n=$((n+1)); done; case $((s % 3)) in 1) ORD="x1 x8 cold_i8 cold_x5i8 cold_t5sx";; 2) ORD="cold_x5i8 cold_t5sx x8 x1 cold_i8";; 0) ORD="cold_t5sx cold_i8 x1 cold_x5i8 x8";; esac; for m in $ORD; do for rep in 1 2; do python3 rq42.py $m $s >> "run_"$m".jsonl"; done; done; done
```

Exact script (`rq42.py`):

```python
#!/usr/bin/env python3
# rq42.py - t5sx -> int8 load latency. One bitnetd layer (D 2560, F 6912), B1, 8 workers.
# Modes (each run in a fresh process):
#   x1 / x8   : warm one-time expand t5sx -> int8 (anon RAM), 1 thread vs 8 workers over row blocks; 3 reps, bit-exact check.
#   cold_i8   : fadvise DONTNEED on the int8 files, then memmap int8 + first i8sd decode step (900k).
#   cold_x5i8 : DONTNEED on the t5sx files, then read t5sx + 8-worker expand to int8 + first i8sd decode step.
#   cold_t5sx : DONTNEED on the t5sx files, then memmap t5sx + first rq38 decode step (820k).
# Bytes read from storage via /proc/self/io read_bytes. numpy only, no network, nothing bound.
import os, sys, time, json
import numpy as np
from concurrent.futures import ThreadPoolExecutor
MODE = sys.argv[1]; SEED = int(sys.argv[2])
C = "codes"; W, B = 8, 1
meta = json.load(open(f"{C}/meta.json"))
P3 = 3 ** np.arange(5, dtype=np.int64)
LUT5 = np.ascontiguousarray(np.where(np.arange(256)[:, None] < 243, (np.arange(256)[:, None] // P3[None, :]) % 3 - 1, 0).astype(np.int8))
LUT5F = LUT5.astype(np.float32)
pool = ThreadPoolExecutor(W)
def rbytes():
    for l in open("/proc/self/io"):
        if l.startswith("read_bytes:"): return int(l.split()[1])
def drop(ext):
    for k in meta:
        fd = os.open(f"{C}/{k}{ext}", os.O_RDONLY); os.fsync(fd) if False else None
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
def expand_site(c, o, i, n5, workers):
    out = np.empty((o, i), np.int8)
    def blk(a, b):
        R = 256
        for s in range(a, b, R):
            e = min(s + R, b)
            t = np.take(LUT5, c[s:e], axis=0)          # (r, n5, 5)
            out[s:e] = t.reshape(e - s, n5 * 5)[:, :i]
    if workers == 1: blk(0, o)
    else:
        cuts = [(o * w // workers, o * (w + 1) // workers) for w in range(workers)]
        list(pool.map(lambda ab: blk(*ab), cuts))
    return out
def expand_all(codes, workers):
    return {k: expand_site(codes[k], m["o"], m["i"], m["n5"], workers) for k, m in meta.items()}
def step(Ws, kern, gs, X0):
    for k, m in meta.items():
        o, i, n5 = m["o"], m["i"], m["n5"]; w = Ws[k]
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
        cuts = [(o * x // W, o * (x + 1) // W) for x in range(W)]
        list(pool.map(lambda c: work(*c), cuts))
        Y *= gs[k][:, None]
    return Y
gs = {k: np.fromfile(f"{C}/{k}.g", dtype=np.float32) for k in meta}
X0 = {k: np.random.default_rng(SEED * 100 + j).standard_normal((B, m["i"])).astype(np.float32) for j, (k, m) in enumerate(meta.items())}
res = dict(mode=MODE, seed=SEED, load=os.getloadavg()[0])
if MODE in ("x1", "x8"):
    codes = {k: np.fromfile(f"{C}/{k}.t5sx", dtype=np.uint8).reshape(m["o"], m["n5"]) for k, m in meta.items()}
    nw = 1 if MODE == "x1" else 8; T = []
    expand_all(codes, nw)  # warm-up
    for _ in range(3):
        t0 = time.perf_counter(); E = expand_all(codes, nw); T.append((time.perf_counter() - t0) * 1e3)
    ok = all(np.array_equal(E[k], np.fromfile(f"{C}/{k}.i8", dtype=np.int8).reshape(m["o"], m["i"])) for k, m in meta.items())
    res.update(expand_ms=T, med_ms=float(np.median(T)), bit_exact=ok, out_bytes=int(sum(e.nbytes for e in E.values())))
else:
    ext = ".i8" if MODE == "cold_i8" else ".t5sx"
    drop(ext); time.sleep(0.2)
    r0 = rbytes(); t0 = time.perf_counter()
    if MODE == "cold_i8":
        Ws = {k: np.memmap(f"{C}/{k}.i8", dtype=np.int8, mode="r", shape=(m["o"], m["i"])) for k, m in meta.items()}; kern = "i8"; t1 = t0
    elif MODE == "cold_x5i8":
        codes = {k: np.fromfile(f"{C}/{k}.t5sx", dtype=np.uint8).reshape(m["o"], m["n5"]) for k, m in meta.items()}
        t1 = time.perf_counter(); Ws = expand_all(codes, 8); kern = "i8"
    else:
        Ws = {k: np.memmap(f"{C}/{k}.t5sx", dtype=np.uint8, mode="r", shape=(m["o"], m["n5"])) for k, m in meta.items()}; kern = "t5sx"; t1 = t0
    t2 = time.perf_counter(); Y = step(Ws, kern, gs, X0); t3 = time.perf_counter()
    rb = rbytes() - r0
    t4 = time.perf_counter(); step(Ws, kern, gs, X0); warm = (time.perf_counter() - t4) * 1e3
    # error check: last site (down) vs exact ternary
    m = meta["down"]; Q = np.fromfile(f"{C}/down.i8", dtype=np.int8).reshape(m["o"], m["i"]).astype(np.float64)
    ref = (X0["down"].astype(np.float64) @ Q.T)[0] * gs["down"]; y = Y[:, 0].astype(np.float64)
    res.update(cold_ms=(t3 - t0) * 1e3, read_ms=(t1 - t0) * 1e3, expand_ms=(t2 - t1) * 1e3, first_step_ms=(t3 - t2) * 1e3,
               warm_step_ms=warm, read_bytes=rb, max_rel=float(np.abs(y - ref).max() / np.abs(ref).max()))
print(json.dumps(res))
```

(Raw JSONL stays local at /workspace/bench1847_1211, under the one-file push rule.)

## Results (median over 10 runs [min-max])

Expand, per layer (69,468,160 B int8 out, bit-exact in all runs):

| mode | expand ms | speedup |
|---|---|---|
| x1 (1 thread) | 56.01 [49.84-64.29] | 1.00x |
| **x8 (8 workers)** | **15.00 [12.49-18.61]** | **3.73x** (per seed 3.12-4.00x) |

Cold start (page cache dropped), per layer:

| mode | bytes read | read ms | expand / map ms | first step ms | cold to first step ms | i8 / mode | warm step ms | max rel err |
|---|---|---|---|---|---|---|---|---|
| cold_i8 (mmap int8) | 69,468,160 | - | 0.98 (map) | 59.51 [44.72-90.00] | 60.43 [45.70-90.99] | 1.00x | 9.68 | 4.1e-7 |
| **cold_x5i8 (t5sx read + 8w expand)** | **13,897,728** | 21.79 | 22.35 | 7.71 | **50.71 [45.28-94.36]** | **1.19x** (per seed 0.60-1.52) | 7.20 | 4.1e-7 |
| cold_t5sx (mmap t5sx, rq38) | 13,897,728 | - | 1.03 (map) | 27.26 [25.12-30.62] | 28.46 [26.04-31.75] | 2.12x (per seed 1.68-2.77) | 15.61 | 4.1e-7 |

Correction to the 14:42 note: its 334 ms single-thread expand included a bit-exact compare against the int8 files inside the timed loop, plus memmap writes to tmpfs. A clean single-thread expand takes about 56 ms. Even so, 8 workers are 3.7x faster than one thread here, and 22x faster than the 334 ms figure.

This box's virtio disk delivers about 1.2-1.6 GB/s on cold reads, so int8's 5.0x larger reads cost only about 35-50 ms more per layer. Reading and expanding t5sx costs about 44 ms of that back. On slower storage (e.g. SD or eMMC at ~100 MB/s), the 55.6 MB per layer saved would be worth ~0.5 s per layer, so this verdict applies to this box only.

## Verdict

**not-viable** on the cold-start bar. (a) The threaded expand passes on its own: 3.7x faster and bit-exact, so the full 30-layer load expand drops to about 0.45 s. (b) Cold start to the first decode step is only 1.19x faster than cold-mapping int8 on this disk, with wide per-seed spread (0.60-1.52x), so it misses 1.5x. Cold-mapped t5sx looks 2.12x faster to the first step, but each warm step is 1.6x slower, so it loses by about step 3. Keep "ship t5sx on disk, 8-worker expand to int8 at load" as the packaging default. Doing this costs no runtime speed and loads about as fast as int8 here. It is not a ternary efficiency win at runtime.

## Pair files this wave

No quant pair reports reached this run. JuniorLLM since 12:45 MT: Trit Pack 3fc8dad (14:25 MT, `scripts/jtr1_header_canon_i2s_key.py`) and this lane's 15d5e82 (14:49 MT). This note touches only `junior_osai/vault/findings/`, which no Trit Pack, Handshake or LLC push touched in the last 6 hours.

## Next question

Mixed residency at B 1, ctx 8192. Load gate+up expanded to int8 (35.4 MB, 51% of layer weights, i8sd kernel) and keep q, k, v, o and down as resident t5sx (6.8 MB, rq38 kernel). Total weights are 42.2 MB vs 69.5 MB (1.65x smaller). Does the warm decode step land <= 1.15x of all-int8 i8sd while weight RSS stays >= 1.5x lower? Report median, spread, bytes and error.

close: 12c7694523bd30cc
