---
local: true
date: 2026-12-11
wave: "2026-12-11 05:49 fire (bench 05:52-05:58 MT, 5 seeds, each seed start load-gated to 1-min load avg < 1.0). No pair reports reached this run. Quant Chief 05:05 MT assignment on disk: both pairs no gap; JuniorLLM tip 742ba4f (the 12-11 02:45 findings note). Question = the 12-11 02:45 note's next question."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: not-viable
verdict_detail: "Not viable. Two concurrent B 1 decode processes that both map the same t5sx code files do share the code pages: each process charges the 13.25 MB code mapping at Rss 13.25 MB but Pss 6.79 MB, so combined code PSS is one copy (13.25 MB) while combined code RSS counts it twice (26.51 MB). Combined PSS is 108.78 MB versus 122.80 MB for two resident copies, 1.126x [1.109-1.142], below the 1.5x bar, because the 13.9 MB of codes are only about a fifth of each process. Combined VmRSS is unchanged, 1.001x [0.991-1.013]. Decode-linear time per process is 0.984x resident [0.866-1.103], inside the 1.1x limit. Error is unchanged (max rel 4.5e-7, min cos ~1)."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, decode, decode-linear, t5sx, memmap, pss, vmrss, shared-pages, two-process, b1, ctx8192, k8v4, load-gated, numpy, not-viable]
---

# B 1 decode, ctx 8192: two processes mapping the same t5sx code file share the code pages, but combined PSS falls only 1.126x versus two resident copies. Not viable

Previous note: [[2026-12-11_0245_b1-decode-ctx8192-memmap-t5sx-codes-vs-resident-steady-vmrss-0p999x-warm-1p005x-cold-dontneed-1p21x-rss-at-2p10x-time-not-viable]]. It found that one process mapping t5sx codes does not cut steady VmRSS (0.999x warm, 1.005x cold), and asked: at B 1 decode, ctx 8192, do two concurrent i2sd-style processes that both map the same t5sx code file share those pages, so that combined PSS is >= 1.5x lower than two processes with resident copies, at <= 1.1x decode-linear time per process? Compare with combined VmRSS, which counts the shared pages twice.

Not a repeat: 2026-12-11_0245 measured one process and VmRSS. This run measures two concurrent processes and PSS, which splits shared pages across the processes that map them.

## Question

One bitnetd decoder layer (D 2560, F 6912; q, k, v, o, gate+up, down), B 1, 8 workers per process, t5sx arena 820k, plus a touched resident K8V4 cache of 5,530,000 B (B 1, ctx 8192) in each process. Two processes run at the same time. Does mapping the same 13,895,168 B of t5sx code files in both (np.memmap, mode r) make combined PSS >= 1.5x lower than two processes that each read the codes into private memory, while each process's decode-linear time stays <= 1.1x the resident pair?

## Method

Standalone micro-bench `rq39.py` (numpy 2.5.4, python3, 8 threads per child, no network, nothing bound). The parent starts two child processes of the same mode. The t5sx kernel is the rq38 kernel: copyto codes to intp, take(LUT5F), dot, per-row gain. Modes:

- resident: each child `np.fromfile`s each site's codes into private memory.
- mmap: each child `np.memmap(..., mode="r")`s the same code files, left in the page cache.

Each child runs 20 timed steps after 2 warm-up steps, then prints READY and waits. The parent then reads `/proc/<pid>/smaps_rollup` (Pss, Rss, Shared_Clean, Private_Dirty) and sums Rss/Pss of mappings whose path contains `.t5sx`, then releases the children. The error check decodes the codes through int64 and runs only after that snapshot, because it inflates RSS. Seeds 1-5. Each seed runs the resident pair and then the mmap pair, and the seed starts only when the 1-min load average is below 1.0. The per-process time for a pair is the median of the two children's median step times. Code files are the 02:45 files, copied locally.

```
cd /workspace/bench0549_1211
for s in 1 2 3 4 5; do n=0; while [ "$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)" -ge 1 ] && [ $n -lt 20 ]; do sleep 20; n=$((n+1)); done; for m in resident mmap; do STEPS=20 python3 rq39.py $m $s > run_${m}_$s.json; done; done
```

Exact script (`rq39.py`):

```python
#!/usr/bin/env python3
# rq39.py - two concurrent B1 decode processes, one bitnetd layer, ctx 8192 K8V4 resident.
# Compares two processes that each hold resident t5sx copies vs two processes that both np.memmap the same t5sx code files.
# Combined PSS / RSS from /proc/<pid>/smaps_rollup, decode-linear time per process. numpy only, no network, nothing bound.
import os, sys, time, json, threading, subprocess
import numpy as np
from concurrent.futures import ThreadPoolExecutor

MODE = sys.argv[1]          # resident | mmap
SEED = int(sys.argv[2])
ROLE = sys.argv[3] if len(sys.argv) > 3 else "parent"   # parent | child
STEPS = int(os.environ.get("STEPS", "20"))
D, F, W, B = 2560, 6912, 8, 1
ARENA = 820000
KV_BYTES = 4 * 1_382_500

def rollup(pid):
    d = {}
    for l in open(f"/proc/{pid}/smaps_rollup"):
        if ":" in l:
            k, v = l.split(":", 1)
            p = v.split()
            if p and p[0].isdigit():
                d[k] = int(p[0])
    return d

def code_map(pid):
    tot = {"Rss": 0, "Pss": 0, "Shared_Clean": 0, "Private_Clean": 0}
    cur = None
    for l in open(f"/proc/{pid}/smaps"):
        if l[:1] in "0123456789abcdef" and "-" in l.split()[0]:
            cur = l
        elif cur is not None and ".t5sx" in cur:
            k = l.split(":", 1)[0]
            if k in tot:
                tot[k] += int(l.split()[1])
    return tot

def child():
    meta = json.load(open("codes/meta.json"))
    P3 = 3 ** np.arange(5, dtype=np.int64)
    LUT5F = np.ascontiguousarray(np.where(np.arange(256)[:, None] < 243, (np.arange(256)[:, None] // P3[None, :]) % 3 - 1, 0).astype(np.float32))
    M = {}
    for k, m in meta.items():
        p = f"codes/{k}.t5sx"
        if MODE == "resident":
            c5 = np.fromfile(p, dtype=np.uint8).reshape(m["o"], m["n5"])
        else:
            c5 = np.memmap(p, dtype=np.uint8, mode="r", shape=(m["o"], m["n5"]))
        g = np.fromfile(f"codes/{k}.g", dtype=np.float32)
        M[k] = dict(o=m["o"], i=m["i"], n5=m["n5"], c5=c5, g=g)
    kv = np.ones(KV_BYTES, dtype=np.uint8)
    _tl = threading.local()
    def buf(name, shape, dt):
        d = _tl.__dict__; a = d.get(name)
        if a is None or a.shape != shape: a = d[name] = np.empty(shape, dt)
        return a
    def work(m, XT5, Y, a0, a1):
        i, n5 = m["i"], m["n5"]; R = max(1, ARENA // (i * 4))
        for a in range(a0, a1, R):
            b = min(a + R, a1); r = b - a
            s = buf("s5", (R, n5, 5), np.float32)[:r]; ib = buf("ib5", (R, n5), np.intp)[:r]
            np.copyto(ib, m["c5"][a:b]); np.take(LUT5F, ib, axis=0, out=s, mode="clip")
            np.dot(s.reshape(r, n5 * 5), XT5, out=Y[a:b])
    pool = ThreadPoolExecutor(W)
    def lin(site, X):
        m = M[site]; o, i = m["o"], m["i"]
        XT = np.ascontiguousarray(X.T); XT5 = np.zeros((m["n5"] * 5, B), np.float32); XT5[:i] = XT
        Y = np.empty((o, B), np.float32); cuts = [(o * w // W, o * (w + 1) // W) for w in range(W)]
        list(pool.map(lambda c: work(m, XT5, Y, c[0], c[1]), cuts))
        return (Y * m["g"][:, None]).T
    X0 = {k: np.random.default_rng(SEED * 100 + 1 + j).standard_normal((B, m["i"])).astype(np.float32) for j, (k, m) in enumerate(M.items())}
    T = []
    for step in range(STEPS + 2):
        t0 = time.perf_counter()
        for k in M: lin(k, X0[k])
        dt = time.perf_counter() - t0
        if step >= 2: T.append(dt)
    # hold the process alive while the parent snapshots memory
    sys.stdout.write("READY\n"); sys.stdout.flush()
    sys.stdin.readline()
    # error vs exact ternary decoded from the stored codes, after the memory snapshot
    def decode_codes(c5, i):
        c = np.asarray(c5).astype(np.int64)
        t = ((c[:, :, None] // P3[None, None, :]) % 3 - 1).reshape(c.shape[0], -1)[:, :i]
        return t
    max_rel = 0.0; min_cos = 1.0
    for k, m in M.items():
        Q = decode_codes(m["c5"], m["i"]).astype(np.float64)
        ref = (X0[k].astype(np.float64) @ Q.T) * m["g"]
        y = lin(k, X0[k]).astype(np.float64)
        max_rel = max(max_rel, float(np.abs(y - ref).max() / np.abs(ref).max()))
        min_cos = min(min_cos, float(((y * ref).sum(1) / np.linalg.norm(y, axis=1) / np.linalg.norm(ref, axis=1)).min()))
    a = np.array(T) * 1e3
    print(json.dumps(dict(pid=os.getpid(), med_ms=float(np.median(a)), p10=float(np.percentile(a, 10)), p90=float(np.percentile(a, 90)),
                          max_rel=max_rel, min_cos=min_cos, code_bytes=int(sum(np.asarray(m["c5"]).nbytes for m in M.values())))))
    sys.stdout.flush()

def parent():
    procs = []
    for _ in range(2):
        p = subprocess.Popen([sys.executable, __file__, MODE, str(SEED), "child"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        procs.append(p)
    for p in procs:
        line = p.stdout.readline()
        if line.strip() != "READY":
            raise SystemExit(f"child failed: {line!r}")
    snaps = []
    for p in procs:
        r = rollup(p.pid); c = code_map(p.pid)
        snaps.append(dict(pid=p.pid, rollup=r, code=c))
    for p in procs:
        p.stdin.write("go\n"); p.stdin.flush()
    kids = []
    for p in procs:
        out, _ = p.communicate()
        kids.append(json.loads(out.strip().splitlines()[-1]))
    def kb(key):
        return sum(s["rollup"].get(key, 0) for s in snaps)
    print(json.dumps(dict(mode=MODE, seed=SEED, load=os.getloadavg()[0], kids=kids, snaps=snaps,
        combined_pss_kb=kb("Pss"), combined_rss_kb=kb("Rss"),
        combined_shared_clean_kb=kb("Shared_Clean"), combined_private_dirty_kb=kb("Private_Dirty"),
        combined_code_pss_kb=sum(s["code"]["Pss"] for s in snaps),
        combined_code_rss_kb=sum(s["code"]["Rss"] for s in snaps))))

if ROLE == "child":
    child()
else:
    parent()
```

(The script and raw JSON stay local at /workspace/bench0549_1211, under the one-file push rule.)

## Results (median over 5 seeds [seed min-max])

| mode | decode-linear ms per process | x resident time | combined PSS, MB | resident / mode PSS | combined VmRSS, MB | resident / mode RSS | combined code-map PSS, MB | combined code-map RSS, MB | max rel err | min cos |
|---|---|---|---|---|---|---|---|---|---|---|
| two resident copies | 18.442 [16.400-20.646] | 1.000x | 122.80 [120.88-124.28] | 1.000x | 147.81 [145.96-149.20] | 1.000x | 0 (anon) | 0 (anon) | 4.5e-7 | 0.99999999999995 |
| two mmap, same files | 17.885 [16.806-18.178] | 0.984x [0.866-1.103] | 108.78 [108.59-110.76] | 1.126x [1.109-1.142] | 147.18 [146.95-149.09] | 1.001x [0.991-1.013] | 13.254 | 26.508 | 4.5e-7 | 0.99999999999995 |

Per-seed PSS ratio resident/mmap: 1.109, 1.142, 1.135, 1.126, 1.113. Per-seed time ratio mmap/resident: 0.866, 0.911, 1.103, 1.041, 0.984. Ratio of medians: PSS 1.129x, RSS 1.004x, time 0.970x.

Sharing is real. In the mmap pair, each child's `.t5sx` mappings show Rss 13,572 kB, Pss 6,786 kB, Shared_Clean 13,572 kB, Private_Clean 0. Combined code PSS is 13.254 MB, one copy of the 13,895,168 B codes. Combined code RSS is 26.508 MB, so VmRSS charges the shared pages to both processes. The resident pair has no `.t5sx` mapping; its codes are anonymous private pages.

The PSS drop is 14.02 MB (122.80 to 108.78), about one code copy plus a small difference in other shared file pages. Weights: t5sx codes 13,895,168 B; the same layer as int8 is 69,468,160 B. KV cache 5,530,000 B, resident and private in every process.

The two children contend for the 8 cores, so absolute step times are higher than the single-process 10.68 ms resident median in the 02:45 note. The comparison here is pair against pair under the same contention.

## Verdict

**not-viable.** Two processes that map the same t5sx code file do share the physical pages, and PSS credits each process with half of them. That saves about one 13.25 MB copy, but combined PSS falls only to 108.78 MB from 122.80 MB (1.126x, seed range 1.109-1.142x), short of 1.5x, because one layer's codes are about a fifth of each process and the KV cache, scratch and interpreter stay private. Combined VmRSS does not see the sharing (1.001x). Decode-linear time per process is 0.984x resident, within the 1.1x limit, and the outputs match the resident pair (max rel err 4.5e-7). Sharing mapped t5sx codes across two decoders is a real but small PSS saving, not a 1.5x memory win. Keep resident t5sx copies unless a later check shows the shared fraction is much larger, for example against int8 or with more processes.

## Pair files this wave

No pair reports reached this run. Quant Chief's 05:05 MT assignment recorded on disk says pair A no gap and pair B no gap, and names JuniorLLM tip 742ba4f (this lane's 02:45 findings note, 02:53 MT). No Trit Pack, Handshake or LLC path in JuniorLLM is newer than that in the local record. This note touches only junior_osai/vault/findings/.

## Next question

Sharing one t5sx copy saves about 13 MB, which is not 1.5x of two processes. At B 1 decode, ctx 8192, do two processes that both map the same int8 weight files, versus two processes that both map the same t5sx code files, differ in combined PSS by >= 1.5x, at <= 1.1x decode-linear time for the t5sx pair versus the int8 pair? That asks whether the ternary size advantage survives when both formats are shared across processes, rather than whether sharing beats private t5sx copies.

close: 4e1ed4b7bd7c62ba
