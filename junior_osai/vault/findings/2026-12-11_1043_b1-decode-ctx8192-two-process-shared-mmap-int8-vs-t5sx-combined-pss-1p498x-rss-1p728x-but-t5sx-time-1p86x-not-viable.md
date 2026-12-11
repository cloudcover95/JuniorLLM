---
local: true
date: 2026-12-11
wave: "2026-12-11 10:43 fire (bench 10:48-10:51 MT, 5 seeds, each seed start load-gated to 1-min load avg < 1.0, order alternated per seed). No pair reports reached this run. Quant Chief tip record on disk: JuniorLLM 8eab2f1 (the 12-11 05:59 findings note). Question = the 05:59 note's next question."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: not-viable
verdict_detail: "Not viable. With both formats shared by np.memmap across two concurrent B 1 decode processes, combined PSS is 108.94 MB for t5sx versus 163.18 MB for int8, 1.498x [1.492-1.510], right at but not over the 1.5x bar; combined VmRSS is 1.728x lower. But the t5sx pair's decode-linear time is 1.859x [1.701-2.158] the int8 (i8sd 900k) pair, far over the 1.1x limit. Error is identical (max rel 4.5e-7)."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, decode, decode-linear, t5sx, int8, i8sd, memmap, pss, vmrss, shared-pages, two-process, b1, ctx8192, k8v4, load-gated, numpy, not-viable]
---

# B 1 decode, ctx 8192: two processes sharing mmapped weights, t5sx vs int8. Combined PSS 1.498x lower for t5sx, but decode-linear 1.86x slower. Not viable

Previous note: [[2026-12-11_0559_b1-decode-ctx8192-two-process-shared-mmap-t5sx-combined-pss-1p126x-vs-two-resident-copies-rss-1p001x-time-0p984x-not-viable]]. It found that sharing one mmapped t5sx copy across two processes saves only one 13.25 MB copy (1.126x PSS vs private copies), and asked: at B 1 decode, ctx 8192, do two processes that both map the same int8 weight files versus two that both map the same t5sx code files differ in combined PSS by >= 1.5x, at <= 1.1x decode-linear time for the t5sx pair versus the int8 pair?

Not a repeat: 05:59 compared shared t5sx with private t5sx. This run compares shared t5sx with shared int8, so both sides get the page-sharing credit.

## Question

One bitnetd decoder layer (D 2560, F 6912; q, k, v, o, gate+up, down), B 1, 8 workers per process, plus a touched resident K8V4 cache of 5,530,000 B (B 1, ctx 8192) in each process. Two processes run at the same time, both np.memmap (mode r) the same weight files. int8 = 69,468,160 B with the i8sd kernel (900k arena: copyto f32, dot). t5sx = 13,895,168 B with the rq38 kernel (820k arena: copyto intp, take LUT5F, dot). Is combined PSS >= 1.5x lower for t5sx at <= 1.1x decode-linear time per process versus int8?

## Method

Standalone micro-bench `rq40.py` (numpy 2.5.4, python3, 8 threads per child, no network, nothing bound), built from rq39. The parent starts two children of one mode; each runs 2 warm-up + 20 timed steps, prints READY and waits; the parent reads `/proc/<pid>/smaps_rollup` and sums Rss/Pss of mappings ending in the mode's weight extension, then releases the children, which run the error check (against exact ternary from the int8 files) after the snapshot. Seeds 1-5; odd seeds run int8 then t5sx, even seeds t5sx then int8; each seed starts when the 1-min load average is below 1.0. Per-process time for a pair = median of the two children's median step times. Weight files are the 02:45 files (same ternary matrices in both formats), copied locally.

```
cd /workspace/bench1043_1211
for s in 1 2 3 4 5; do n=0; while [ "$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)" -ge 1 ] && [ $n -lt 15 ]; do sleep 20; n=$((n+1)); done; if [ $((s % 2)) -eq 1 ]; then ORD="i8 t5sx"; else ORD="t5sx i8"; fi; for m in $ORD; do STEPS=20 python3 rq40.py $m $s > "run_"$m"_"$s.json; done; done
```

Exact script (`rq40.py`):

```python
#!/usr/bin/env python3
# rq40.py - two concurrent B1 decode processes, one bitnetd layer, ctx 8192 K8V4 resident.
# Both processes np.memmap the SAME weight files: int8 (i8sd kernel, 900k arena) vs t5sx (rq38 kernel, 820k arena).
# Combined PSS / RSS from /proc/<pid>/smaps(_rollup), decode-linear time per process. numpy only, no network, nothing bound.
import os, sys, time, json, threading, subprocess
import numpy as np
from concurrent.futures import ThreadPoolExecutor

MODE = sys.argv[1]          # i8 | t5sx
SEED = int(sys.argv[2])
ROLE = sys.argv[3] if len(sys.argv) > 3 else "parent"
STEPS = int(os.environ.get("STEPS", "20"))
D, F, W, B = 2560, 6912, 8, 1
ARENA = 900000 if MODE == "i8" else 820000
EXT = ".i8" if MODE == "i8" else ".t5sx"
KV_BYTES = 4 * 1_382_500

def rollup(pid):
    d = {}
    for l in open(f"/proc/{pid}/smaps_rollup"):
        if ":" in l:
            k, v = l.split(":", 1); p = v.split()
            if p and p[0].isdigit(): d[k] = int(p[0])
    return d

def wmap(pid):
    tot = {"Rss": 0, "Pss": 0, "Shared_Clean": 0, "Private_Clean": 0}; cur = None
    for l in open(f"/proc/{pid}/smaps"):
        if l[:1] in "0123456789abcdef" and "-" in l.split()[0]: cur = l
        elif cur is not None and cur.rstrip().endswith(EXT):
            k = l.split(":", 1)[0]
            if k in tot: tot[k] += int(l.split()[1])
    return tot

def child():
    meta = json.load(open("codes/meta.json"))
    P3 = 3 ** np.arange(5, dtype=np.int64)
    LUT5F = np.ascontiguousarray(np.where(np.arange(256)[:, None] < 243, (np.arange(256)[:, None] // P3[None, :]) % 3 - 1, 0).astype(np.float32))
    M = {}
    for k, m in meta.items():
        if MODE == "i8": w = np.memmap(f"codes/{k}.i8", dtype=np.int8, mode="r", shape=(m["o"], m["i"]))
        else: w = np.memmap(f"codes/{k}.t5sx", dtype=np.uint8, mode="r", shape=(m["o"], m["n5"]))
        M[k] = dict(o=m["o"], i=m["i"], n5=m["n5"], w=w, g=np.fromfile(f"codes/{k}.g", dtype=np.float32))
    kv = np.ones(KV_BYTES, dtype=np.uint8)
    _tl = threading.local()
    def buf(name, shape, dt):
        d = _tl.__dict__; a = d.get(name)
        if a is None or a.shape != shape: a = d[name] = np.empty(shape, dt)
        return a
    def work(m, XT, XT5, Y, a0, a1):
        i, n5 = m["i"], m["n5"]; R = max(1, ARENA // (i * 4))
        for a in range(a0, a1, R):
            b = min(a + R, a1); r = b - a
            if MODE == "i8":
                s = buf("s", (R, i), np.float32)[:r]; np.copyto(s, m["w"][a:b], casting="unsafe"); np.dot(s, XT, out=Y[a:b])
            else:
                s = buf("s5", (R, n5, 5), np.float32)[:r]; ib = buf("ib5", (R, n5), np.intp)[:r]
                np.copyto(ib, m["w"][a:b]); np.take(LUT5F, ib, axis=0, out=s, mode="clip"); np.dot(s.reshape(r, n5 * 5), XT5, out=Y[a:b])
    pool = ThreadPoolExecutor(W)
    def lin(site, X):
        m = M[site]; o, i = m["o"], m["i"]
        XT = np.ascontiguousarray(X.T); XT5 = np.zeros((m["n5"] * 5, B), np.float32); XT5[:i] = XT
        Y = np.empty((o, B), np.float32); cuts = [(o * w // W, o * (w + 1) // W) for w in range(W)]
        list(pool.map(lambda c: work(m, XT, XT5, Y, c[0], c[1]), cuts))
        return (Y * m["g"][:, None]).T
    X0 = {k: np.random.default_rng(SEED * 100 + 1 + j).standard_normal((B, m["i"])).astype(np.float32) for j, (k, m) in enumerate(M.items())}
    T = []
    for step in range(STEPS + 2):
        t0 = time.perf_counter()
        for k in M: lin(k, X0[k])
        if step >= 2: T.append(time.perf_counter() - t0)
    sys.stdout.write("READY\n"); sys.stdout.flush(); sys.stdin.readline()
    # error vs exact ternary from the int8 files (read after the memory snapshot)
    max_rel = 0.0; min_cos = 1.0
    for k, m in M.items():
        Q = np.fromfile(f"codes/{k}.i8", dtype=np.int8).reshape(m["o"], m["i"]).astype(np.float64)
        ref = (X0[k].astype(np.float64) @ Q.T) * m["g"]; y = lin(k, X0[k]).astype(np.float64)
        max_rel = max(max_rel, float(np.abs(y - ref).max() / np.abs(ref).max()))
        min_cos = min(min_cos, float(((y * ref).sum(1) / np.linalg.norm(y, axis=1) / np.linalg.norm(ref, axis=1)).min()))
    a = np.array(T) * 1e3
    print(json.dumps(dict(pid=os.getpid(), med_ms=float(np.median(a)), p10=float(np.percentile(a, 10)), p90=float(np.percentile(a, 90)),
        max_rel=max_rel, min_cos=min_cos, weight_bytes=int(sum(m["w"].nbytes for m in M.values()))))); sys.stdout.flush()

def parent():
    procs = [subprocess.Popen([sys.executable, __file__, MODE, str(SEED), "child"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) for _ in range(2)]
    for p in procs:
        line = p.stdout.readline()
        if line.strip() != "READY": raise SystemExit(f"child failed: {line!r}")
    snaps = [dict(pid=p.pid, rollup=rollup(p.pid), w=wmap(p.pid)) for p in procs]
    for p in procs: p.stdin.write("go\n"); p.stdin.flush()
    kids = [json.loads(p.communicate()[0].strip().splitlines()[-1]) for p in procs]
    kb = lambda key: sum(s["rollup"].get(key, 0) for s in snaps)
    print(json.dumps(dict(mode=MODE, seed=SEED, load=os.getloadavg()[0], kids=kids, snaps=snaps,
        combined_pss_kb=kb("Pss"), combined_rss_kb=kb("Rss"), combined_private_dirty_kb=kb("Private_Dirty"),
        combined_w_pss_kb=sum(s["w"]["Pss"] for s in snaps), combined_w_rss_kb=sum(s["w"]["Rss"] for s in snaps))))

child() if ROLE == "child" else parent()
```

(The script and raw JSON stay local at /workspace/bench1043_1211, under the one-file push rule.)

## Results (median over 5 seeds [seed min-max])

| mode (both procs mmap same files) | decode-linear ms per process | x int8 time | combined PSS, MB | int8 / mode PSS | combined VmRSS, MB | int8 / mode RSS | combined weight-map PSS, MB | combined weight-map RSS, MB | weight bytes | max rel err | min cos |
|---|---|---|---|---|---|---|---|---|---|---|---|
| int8, i8sd 900k | 11.462 [11.090-11.807] | 1.000x | 163.18 [162.37-163.22] | 1.000x | 254.80 [254.03-254.93] | 1.000x | 66.25 | 132.50 | 69,468,160 | 4.5e-7 | 0.99999999999995 |
| t5sx 820k | 20.875 [19.712-24.736] | 1.859x [1.701-2.158] | 108.94 [107.56-109.40] | 1.498x [1.492-1.510] | 147.53 [146.20-148.09] | 1.728x [1.721-1.738] | 13.254 | 26.508 | 13,895,168 | 4.5e-7 | 0.99999999999995 |

Per-seed PSS ratio int8/t5sx: 1.497, 1.510, 1.492, 1.503, 1.498. Per-seed time ratio t5sx/int8: 1.859, 1.865, 2.158, 1.701, 1.846. The t5sx row reproduces 05:59's shared-t5sx PSS (108.78 MB) within 0.2%.

Sharing works for both formats: each process's weight mappings show Pss = Rss/2 (int8 33.1 MB of 66.25 MB; t5sx 6.6 of 13.25 MB), so combined weight PSS is one copy of each format. The 54.2 MB PSS gap is the int8-minus-t5sx weight size (55.6 MB) less rounding; the ~95 MB of private KV, scratch and interpreter per pair is identical in both and caps the ratio near 1.5x for one layer. VmRSS counts shared pages twice, so it shows a larger 1.73x.

## Verdict

**not-viable.** When both formats are page-shared across two decoders, the t5sx pair's combined PSS is 1.498x lower than the int8 pair (seed range 1.492-1.510x): the ternary size advantage survives sharing, but it sits on the 1.5x line, not over it. The decisive failure is speed: at B 1 with two processes contending for 8 cores, the t5sx LUT expand is 1.86x slower than the i8sd copy-and-dot (11.46 vs 20.88 ms per layer), far beyond the 1.1x limit. Error is the same for both (max rel 4.5e-7). Keep i8sd for B 1 decode latency; t5sx only buys memory at a near-2x time cost here.

## Pair files this wave

No pair reports reached this run. The Quant Chief tip record on disk names JuniorLLM 8eab2f1 (this lane's 05:59 findings note) as the JuniorLLM tip; no Trit Pack, Handshake or LLC path in JuniorLLM newer than that is in the local record. This note touches only junior_osai/vault/findings/.

## Next question

The PSS ratio is capped by per-process private memory, not by weights, and the B 1 time gap is the LUT expand. Does a t5sx -> int8 expand cached once per site in a shared, read-only file (a memmapped int8 page cache built from t5sx at load, the "expand once, share" path) give the i8sd time (<= 1.1x) while storing only t5sx on disk? Measure disk bytes, combined PSS of two processes, and decode-linear time versus shared int8 and shared t5sx at B 1, ctx 8192. If the expanded cache is int8-sized in PSS, record it as a disk-only win and close the two-process sharing line.

close: 3c3ff80c4ad5063f
