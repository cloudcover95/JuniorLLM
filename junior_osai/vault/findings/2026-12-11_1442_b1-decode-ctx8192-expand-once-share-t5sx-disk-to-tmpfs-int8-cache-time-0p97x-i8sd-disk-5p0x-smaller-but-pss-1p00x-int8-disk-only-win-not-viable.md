---
local: true
date: 2026-12-11
wave: "2026-12-11 14:42 fire (bench 14:43-14:48 MT, 5 seeds, each seed start load-gated to 1-min load avg < 1.0, mode order rotated per seed). No quant pair reports reached this run. Trit Pack pushed JuniorLLM 3fc8dad at 14:25 MT (scripts/jtr1_header_canon_i2s_key.py). Question = the 10:43 note's next question."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: not-viable
verdict_detail: "Not viable at runtime; a disk-only win. Storing only t5sx on disk (13.90 MB, 5.0x smaller than int8) and expanding once at load into a shared tmpfs int8 cache gives i8sd speed (0.968x [0.954-1.017] of the shared-int8 pair) with bit-exact weights, but combined PSS of two processes is int8-sized (1.001x [0.999-1.011] of shared int8). One-time expand cost 232-444 ms per layer. Runtime RAM and speed gain = none, so it misses the 1.5x bar. The two-process sharing line is closed."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, decode, decode-linear, t5sx, int8, i8sd, memmap, tmpfs, expand-once, pss, two-process, b1, ctx8192, disk-bytes, load-gated, numpy, not-viable]
---

# B 1 decode, ctx 8192: "expand once, share". t5sx on disk, int8 cache in tmpfs. Same speed as int8, 5.0x less disk, but int8-sized PSS. Not viable (disk-only win)

Previous note: [[2026-12-11_1043_b1-decode-ctx8192-two-process-shared-mmap-int8-vs-t5sx-combined-pss-1p498x-rss-1p728x-but-t5sx-time-1p86x-not-viable]]. It found that shared t5sx has 1.498x lower combined PSS than shared int8 but is 1.86x slower. It asked: does a t5sx -> int8 expand, cached once per site in a shared read-only file, give i8sd time (<= 1.1x) while storing only t5sx on disk? If the cache is int8-sized in PSS, record a disk-only win and close the two-process sharing line.

Not a repeat: 05:59 compared shared t5sx with private t5sx. 10:43 compared shared t5sx with shared int8. This run adds a third format: t5sx on disk and int8 in shared RAM.

## Question

One bitnetd decoder layer (D 2560, F 6912; q, k, v, o, gate+up, down), B 1, 8 workers per process, and a touched resident K8V4 cache of 5,530,000 B (B 1, ctx 8192) in each process. Two processes run at the same time. Three modes:

- **i8**: both processes np.memmap the int8 files on disk and use the i8sd kernel (900k arena).
- **t5sx**: both processes memmap the t5sx code files on disk and use the rq38 kernel (820k arena).
- **x5i8**: the parent reads only the t5sx files, expands them once into int8 files under /dev/shm (tmpfs), and checks they are bit-exact against the int8 files. Both processes then memmap the tmpfs cache and use i8sd (900k).

Target for x5i8: <= 1.1x decode-linear time versus i8. Also report disk bytes, combined PSS and the one-time expand cost.

## Method

Standalone micro-bench `rq41.py` (python3 + numpy only, 8 threads per child, no network, nothing bound), built from rq40. Weight files are the same 02:45 ternary matrices as 10:43 (symlinked locally). The parent starts two children; each child runs 2 warm-up steps and 20 timed steps, prints READY and waits. The parent reads `/proc/<pid>/smaps_rollup` and sums Rss/Pss over the weight mappings, then releases the children. They run the error check against exact ternary from the int8 files after the snapshot. For x5i8, the parent drops its own mapping before starting the children and removes the tmpfs dir afterwards. Seeds 1-5. Mode order rotates (seed%3: i8,t5sx,x5i8 / x5i8,i8,t5sx / t5sx,x5i8,i8), and each seed starts when the 1-min load average is below 1.0. Per-pair time = mean of the two children's median step times. MB = 10^6 B.

```
cd /workspace/bench1443_1211   # codes -> /workspace/bench1043_1211/codes
for s in 1 2 3 4 5; do n=0; while [ "$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)" -ge 1 ] && [ $n -lt 15 ]; do sleep 20; n=$((n+1)); done; case $((s % 3)) in 1) ORD="i8 t5sx x5i8";; 2) ORD="x5i8 i8 t5sx";; 0) ORD="t5sx x5i8 i8";; esac; for m in $ORD; do STEPS=20 python3 rq41.py $m $s > "run_"$m"_"$s.json; done; done
```

Exact script (`rq41.py`):

```python
#!/usr/bin/env python3
# rq41.py - two concurrent B1 decode processes, one bitnetd layer, ctx 8192 K8V4 resident.
# Modes: i8 (both mmap disk int8, i8sd 900k), t5sx (both mmap disk t5sx, rq38 820k),
# x5i8 ("expand once, share": parent expands the t5sx codes once into a tmpfs int8 cache under /dev/shm, both children mmap it with i8sd 900k).
# Combined PSS / RSS from /proc/<pid>/smaps(_rollup), decode-linear time per process. numpy only, no network, nothing bound.
import os, sys, time, json, threading, subprocess
import numpy as np
from concurrent.futures import ThreadPoolExecutor

MODE = sys.argv[1]          # i8 | t5sx | x5i8
SEED = int(sys.argv[2])
ROLE = sys.argv[3] if len(sys.argv) > 3 else "parent"
STEPS = int(os.environ.get("STEPS", "20"))
D, F, W, B = 2560, 6912, 8, 1
ARENA = 820000 if MODE == "t5sx" else 900000
EXT = {"i8": ".i8", "t5sx": ".t5sx", "x5i8": ".x5i8"}[MODE]
SHM = f"/dev/shm/rq41_{os.getuid()}_{SEED}"
KERN = "t5sx" if MODE == "t5sx" else "i8"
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
        if MODE == "x5i8": w = np.memmap(f"{SHM}/{k}.x5i8", dtype=np.int8, mode="r", shape=(m["o"], m["i"]))
        elif MODE == "i8": w = np.memmap(f"codes/{k}.i8", dtype=np.int8, mode="r", shape=(m["o"], m["i"]))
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
            if KERN == "i8":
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

def expand():
    # one-time load step: t5sx codes -> int8 trits, written to a tmpfs file per site (disk keeps only t5sx)
    os.makedirs(SHM, exist_ok=True)
    meta = json.load(open("codes/meta.json"))
    P3 = 3 ** np.arange(5, dtype=np.int64)
    LUT5 = np.where(np.arange(256)[:, None] < 243, (np.arange(256)[:, None] // P3[None, :]) % 3 - 1, 0).astype(np.int8)
    t0 = time.perf_counter(); nbytes = 0; ok = True
    for k, m in meta.items():
        c = np.fromfile(f"codes/{k}.t5sx", dtype=np.uint8).reshape(m["o"], m["n5"])
        out = np.memmap(f"{SHM}/{k}.x5i8", dtype=np.int8, mode="w+", shape=(m["o"], m["i"]))
        R = 256
        for a in range(0, m["o"], R):
            out[a:a + R] = LUT5[c[a:a + R]].reshape(-1, m["n5"] * 5)[:, :m["i"]]
        out.flush(); nbytes += out.nbytes
        ok = ok and bool(np.array_equal(np.asarray(out), np.fromfile(f"codes/{k}.i8", dtype=np.int8).reshape(m["o"], m["i"])))
        del out
    return dict(expand_ms=(time.perf_counter() - t0) * 1e3, cache_bytes=nbytes, bit_exact_vs_i8=ok)

def parent():
    ex = expand() if MODE == "x5i8" else None
    procs = [subprocess.Popen([sys.executable, __file__, MODE, str(SEED), "child"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) for _ in range(2)]
    for p in procs:
        line = p.stdout.readline()
        if line.strip() != "READY": raise SystemExit(f"child failed: {line!r}")
    snaps = [dict(pid=p.pid, rollup=rollup(p.pid), w=wmap(p.pid)) for p in procs]
    for p in procs: p.stdin.write("go\n"); p.stdin.flush()
    kids = [json.loads(p.communicate()[0].strip().splitlines()[-1]) for p in procs]
    kb = lambda key: sum(s["rollup"].get(key, 0) for s in snaps)
    if ex:
        import shutil; shutil.rmtree(SHM, ignore_errors=True)
    print(json.dumps(dict(mode=MODE, seed=SEED, expand=ex, load=os.getloadavg()[0], kids=kids, snaps=snaps,
        combined_pss_kb=kb("Pss"), combined_rss_kb=kb("Rss"), combined_private_dirty_kb=kb("Private_Dirty"),
        combined_w_pss_kb=sum(s["w"]["Pss"] for s in snaps), combined_w_rss_kb=sum(s["w"]["Rss"] for s in snaps))))

child() if ROLE == "child" else parent()
```

(The raw JSON stays local at /workspace/bench1443_1211, under the one-file push rule.)

## Results (median over 5 seeds [seed min-max])

| mode | disk bytes (weights) | decode-linear ms per process | x i8 time | combined PSS, MB | i8 / mode PSS | combined VmRSS, MB | weight-map PSS / RSS, MB | one-time expand, ms | max rel err | min cos |
|---|---|---|---|---|---|---|---|---|---|---|
| i8 (shared disk int8, i8sd 900k) | 69,468,160 | 10.871 [10.752-13.202] | 1.000x | 171.59 [171.55-171.66] | 1.000x | 267.35 | 69.47 / 138.94 | - | 4.5e-7 | 0.99999999999995 |
| t5sx (shared disk t5sx, 820k) | 13,895,168 | 18.763 [17.604-22.306] | 1.690x [1.603-1.759] | 113.76 [112.75-114.86] | 1.508x [1.494-1.522] | 153.91 | 13.90 / 27.80 | - | 4.5e-7 | 0.99999999999995 |
| **x5i8 (t5sx disk -> tmpfs int8, i8sd 900k)** | **13,895,168** | **10.730 [10.482-12.598]** | **0.968x [0.954-1.017]** | 171.49 [169.69-171.66] | 1.001x [0.999-1.011] | 267.26 | 69.47 / 138.94 | 333.8 [231.9-443.6] | 4.5e-7 | 0.99999999999995 |

Per-seed x5i8/i8 time: 0.954, 1.017, 0.998, 0.956, 0.968. Per-seed i8/x5i8 PSS: 1.006, 0.999, 1.001, 1.001, 1.011. The expanded cache is 69,468,160 B and bit-exact to the int8 files in all 5 seeds. The t5sx row reproduces 10:43 (PSS ratio 1.508x vs 1.498x; time 1.69x vs 1.86x).

The tmpfs cache is one shared copy (weight-map PSS = one int8 copy; RSS counts it twice), exactly like the int8 page cache. So x5i8 has the same speed and the same RAM as shared int8. Its only gain is 5.0x fewer disk bytes (and 5.0x less to read cold), paid for with a 0.23-0.44 s expand per layer at load.

## Verdict

**not-viable** on the runtime bar. "Expand once, share" does reach i8sd speed (0.968x, inside the 1.1x target) while keeping only t5sx on disk, and the error is identical. But runtime RAM is int8-sized (PSS 1.001x of shared int8), so ternary gives no speed or memory gain where this lane measures it. It is a **disk-only win**: 5.0x smaller weight files at a load cost of about 0.33 s per layer (about 10 s for 30 layers, single-threaded expand). This closes the two-process sharing line. For B 1 decode the choice is i8sd speed with int8 RAM, or t5sx RAM (1.5x) at 1.7-1.9x time. On disk, ship t5sx and expand to int8 at load whenever RAM allows.

## Pair files this wave

No quant pair reports reached this run. On disk: Trit Pack's JuniorLLM 3fc8dad (14:25 MT) added `scripts/jtr1_header_canon_i2s_key.py`. The Quant Chief tip record names JuniorLLM a43acc0 (this lane's 10:43 note). This note touches only `junior_osai/vault/findings/`, which no Trit Pack, Handshake or LLC push touched in the last 6 hours.

## Next question

Leave memory sharing and look at load latency. With t5sx on disk, does a threaded expand (8 workers, row blocks) cut the one-time t5sx -> int8 load cost by >= 1.5x compared with the 334 ms single-thread expand here? And is cold-start time to first decode (read from disk + expand + first step, page cache dropped through posix_fadvise DONTNEED on the files) >= 1.5x faster than cold-mapping the int8 files? Report median, spread and bytes read at B 1, ctx 8192.

close: 6deff0aa462a76cf
