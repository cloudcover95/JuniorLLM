---
local: true
date: 2026-11-29
wave: "2026-11-29 02:55 slot (fired 02:46 MT, ran ~02:48–03:24 MT; no Trit Pack / Handshake / Quant Chief pair report for this wave reached this lane; Quant Chief has named no eligible item: builders idle, ROADMAP.md / BETA_TO_OS.md exhausted)"
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: "not-viable (chunked prefill of the same 1024-token + 256-decode request, W 8 pool, full bitnetd layer with causal GQA attention and f32 KV. Peak total bytes per request int8 / u16: kernel-matched mm pair 1.097x (C 1024) -> 1.224x (C 256) -> 1.176x (C 128); best-time pair i8_mm_d / u16_mm_ft 0.646x / 0.532x at C 256 / 128 because u16ft's RMAX-row decode scratch (~224 MB) becomes the peak. Bar 1.5x missed. Chunking itself pays: prefill 0.51–0.86x of one-pass time (attention 135–254 -> 35–53 ms), but request time stays decode-bound and u16_mm_ft / i8_mm_d is 1.28–1.55x slower at every C. Error unchanged: u16 <= 1.02e-6, int8 <= 4.44e-6 vs float64 causal references, cos 1.0, repeats identical)"
tags: [osai, vault, findings, ternary, i2sd, bitnetd, end-to-end, request, chunked-prefill, prefill, decode, kv-cache, attention, gqa, causal, thread-pool, gd2, uint16, eight-trit-pack, base-3, tracemalloc, peak-memory, resident-bytes, kernel-scratch, int8-control, int8, numpy, not-viable]
---

# Chunked prefill (4 × 256, 8 × 128 against a growing KV cache): peak total bytes int8 / u16 only 1.18–1.22x, because kernel scratch, not prefill activations, now sets the peak

The 18:55 note ([[2026-11-28_1855_end-to-end-request-1024-prefill-plus-256-b1-decode-kv-attention-u16-vs-int8-w8-pool-time-1p27-1p68x-slower-decode-bound-peak-bytes-1p10x-weights-plus-kv-3p16x]]) measured one whole request (1024-token prefill in a single B 1024 pass + 256 B 1 decode steps): u16 was 1.27–1.68x slower than int8 because decode dominates, and the per-request peak total bytes were only 1.10x smaller (391.95 vs 429.84 MB), set by ~360 MB of B 1024 prefill transients. Its next question: prefill the same 1024 tokens as 4 × 256 or 8 × 128 causal chunks with scratch sized to the chunk. Does the peak-total ratio int8 / u16 reach >= 1.5x once the transients shrink, and what does chunking cost in prefill time? No earlier findings note chunked a prefill against a growing KV cache or measured the request peak under chunking (the 11-28 05:55 / 10:55 B 64–256 notes were weight-site-only and ctx-free), so this is not a repeat.

## Question

Same request, same weights and kernels as 18:55. For prefill chunk C in {1024 (control), 256, 128}: (1) per-request peak total bytes = weights + tracemalloc peak (KV, activations, attention scores, kernel scratch sized to the chunk), u16 vs int8; is int8 / u16 >= 1.5x? (2) prefill and total request time, and the chunking cost C / C1024.

## Method

- Box: 8 CPUs (Xeon, L2 2 MiB per core), numpy 2.5.4, OPENBLAS_NUM_THREADS=1, W 8 thread pool, nothing bound, no network, python3 + numpy only, no installs, no model download. Shared box; ratios are taken within a run, medians reported.
- Script v16t.py (below) exec's /workspace/bench0255_1129/v16s.py (copy of the 18:55 script) without its main(), so weights (seeded synthetic ternary, D 2560, F 6912, 20 q heads / 5 kv heads × 128), the P16 8-trit uint16 pack with exact trit round-trip asserts, the gd2 schedule, the four weight-site kernels and layer_kv() are byte-for-byte the 18:55 ones.
- New: request_c() runs prefill as ceil(1024 / C) calls of layer_kv() on rows [p0, p0 + C), each appending its K, V to the f32 KV cache and attending causally to KV[:p0 + C]; then the same 256 B 1 decode steps.
- Pairs (prefill kernel + decode kernel): u16_mm_ft (u16dmm_gd2 + u16ft_st, 18:55 best u16), u16_mm_mm (u16dmm_gd2 both), i8_mm_d (i8dmm_gd2 + i8d_gd2, 18:55 best int8), i8_mm_mm (i8dmm_gd2 both). 12 configs = 4 pairs × 3 C.
- Error: every config run twice vs float64 one-shot causal references over all 1280 rows (decoded trits × g for u16, F8 Q × g for int8); bit-identity of repeats.
- Memory pass: per config, fresh scratch dict, tmp scratch sized TMPN = C × 256 floats per worker, tracemalloc over the whole request; peak_total = weights (+ LUT for u16) + tracemalloc peak. The u16ft decode scratch is sized for RMAX = 1736 rows per worker (kernel as-is, not shrunk).
- Timing: one warm request per config, then 3 rounds of all 12 in rotated order; 3 runs (XSEED 1, 2, 3).
- Command: `cd /workspace/bench0255_1129; for s in 1 2 3; do OPENBLAS_NUM_THREADS=1 XSEED=$s python3 v16t.py run$s.json > run$s.txt 2> run$s.err; done; python3 agg.py`

## Results

Runs: 3 (XSEED 1, 2, 3), 8 CPUs, numpy 2.5.4, W 8, ROUNDS 3 per run, rotated order; load at start: 0.88; 1.96; 3.00.

### Peak total bytes per request (weights + tracemalloc peak of KV, activations, scores and kernel scratch; deterministic, identical in every run)

| C (prefill chunk) | u16_mm_ft MB | u16_mm_mm MB | i8_mm_d MB | i8_mm_mm MB | best pair i8_mm_d / u16_mm_ft | matched i8_mm_mm / u16_mm_mm | lowest int8 / lowest u16 |
|---|---|---|---|---|---|---|---|
| 1024 | 391.95 | 391.95 | 429.84 | 429.84 | 1.097x | 1.097x | 1.097x |
| 256 | 320.73 | 169.40 | 207.28 | 207.28 | 0.646x | 1.224x | 1.224x |
| 128 | 319.68 | 144.67 | 170.19 | 170.19 | 0.532x | 1.176x | 1.176x |

(Peak bytes are from run 1; across the 3 runs they differ by at most 3.9 MB (2.3%), and the worst run ratio is given in the verdict.) Kernel scratch inside those peaks (MB): C1024: u16_mm_ft 231.8, u16_mm_mm 79.2, i8_mm_d 65.0; C256: u16_mm_ft 225.5, u16_mm_mm 72.9, i8_mm_d 58.7; C128: u16_mm_ft 224.4, u16_mm_mm 71.8, i8_mm_d 57.7. Weights: u16 17.51 MB incl. LUT, int8 69.56 MB; KV 6.55 MB.

### Request time, ms (median of 3 rounds per run; per-run medians shown as run1 / run2 / run3)

| config | prefill | decode (256 steps) | total | prefill attention |
|---|---|---|---|---|
| u16_mm_ft@C1024 | 422 / 327 / 416 | 2983 / 2723 / 2781 | 3405 / 3092 / 3271 | 207 / 139 / 219 |
| u16_mm_mm@C1024 | 342 / 369 / 346 | 5404 / 5367 / 5962 | 5746 / 5735 / 6361 | 165 / 162 / 172 |
| i8_mm_d@C1024 | 425 / 339 / 451 | 1864 / 1851 / 2113 | 2219 / 2194 / 2564 | 230 / 135 / 254 |
| i8_mm_mm@C1024 | 405 / 334 / 398 | 4728 / 4908 / 5371 | 5043 / 5241 / 5769 | 158 / 140 / 194 |
| u16_mm_ft@C256 | 240 / 231 / 274 | 2886 / 2583 / 3375 | 3126 / 2817 / 3648 | 42 / 39 / 53 |
| u16_mm_mm@C256 | 233 / 215 / 242 | 5631 / 5484 / 6303 | 5864 / 5699 / 6545 | 41 / 38 / 40 |
| i8_mm_d@C256 | 216 / 201 / 232 | 1913 / 1829 / 2118 | 2128 / 2031 / 2349 | 42 / 38 / 43 |
| i8_mm_mm@C256 | 209 / 203 / 213 | 4780 / 4765 / 4688 | 4989 / 4968 / 4930 | 40 / 39 / 43 |
| u16_mm_ft@C128 | 287 / 280 / 279 | 2805 / 2666 / 2663 | 3073 / 2945 / 2933 | 39 / 39 / 38 |
| u16_mm_mm@C128 | 279 / 270 / 267 | 5444 / 5348 / 5456 | 5734 / 5619 / 5719 | 35 / 37 / 36 |
| i8_mm_d@C128 | 243 / 244 / 241 | 2039 / 1806 / 1941 | 2310 / 2041 / 2177 | 38 / 39 / 38 |
| i8_mm_mm@C128 | 261 / 227 / 243 | 6155 / 4747 / 4721 | 6419 / 4982 / 4964 | 43 / 37 / 41 |

### Ratios (per run, from medians)

| ratio | run values |
|---|---|
| total u16_mm_ft / i8_mm_d @C1024 | 1.534x / 1.409x / 1.276x |
| prefill u16dmm / i8dmm @C1024 (u16_mm_mm / i8_mm_mm) | 0.845x / 1.105x / 0.869x |
| total u16_mm_ft / i8_mm_d @C256 | 1.469x / 1.387x / 1.553x |
| prefill u16dmm / i8dmm @C256 (u16_mm_mm / i8_mm_mm) | 1.118x / 1.062x / 1.134x |
| total u16_mm_ft / i8_mm_d @C128 | 1.330x / 1.443x / 1.347x |
| prefill u16dmm / i8dmm @C128 (u16_mm_mm / i8_mm_mm) | 1.070x / 1.189x / 1.099x |
| chunking cost, prefill u16_mm_ft C256 / C1024 | 0.569x / 0.706x / 0.657x |
| chunking cost, prefill i8_mm_d C256 / C1024 | 0.507x / 0.593x / 0.514x |
| chunking cost, prefill u16_mm_ft C128 / C1024 | 0.680x / 0.856x / 0.670x |
| chunking cost, prefill i8_mm_d C128 / C1024 | 0.572x / 0.720x / 0.535x |

Error vs float64 causal reference over all 1280 rows (every config, every run): u16 max abs 1.02e-06, int8 max abs 4.44e-06, min cos 1.000000000000, repeat-identical True. The chunked configs reach the same max error as the one-pass configs.


## Verdict

**not-viable.** Chunking removes the B 1024 prefill transients, but the peak does not fall to where ternary weights dominate it. With the kernel-matched mm pair, peak total bytes go 391.95 / 429.84 MB (C 1024, 1.097x) -> 169.40 / 207.28 MB (C 256, 1.224x) -> 144.67 / 170.19 MB (C 128, 1.176x; worst run 1.149x). At C 128 the u16 peak is 17.5 MB weights + 6.6 MB KV + ~72 MB kernel scratch (u16dmm 256 × F f32 staging + take buffers per worker) + ~49 MB activations; int8 has ~58 MB scratch on 69.6 MB weights. The scratch is now about as large as the whole int8 weight set, so the 52 MB weight saving is diluted to ~1.2x. For the best-time pair it is worse: u16ft's per-worker decode scratch (224–232 MB, sized for RMAX rows) becomes the peak, and int8 / u16 is 0.646x / 0.532x, so u16 uses more memory. No framing reaches 1.5x. Prior framings (weights 3.97x, weights + KV 3.16x) are already known and not counted.

Time: chunking is a real prefill win for both formats, and it is not a ternary win. Prefill at C 256 is 0.57–0.71x (u16) and 0.51–0.59x (int8) of the one-pass time, because the (4, 1024, 1024) score blocks shrink and attention drops from 135–254 ms to 35–53 ms. At C 128 the extra weight passes start to cost (0.67–0.86x / 0.54–0.72x). The request is still 84–94% decode, and the best u16 request is 1.28–1.55x slower than the best int8 request at every C (C 1024 1.534 / 1.409 / 1.276x, C 256 1.469 / 1.387 / 1.553x, C 128 1.330 / 1.443 / 1.347x). Prefill on the matched kernels stays at 0.85–1.19x. Error is unchanged by chunking: u16 <= 1.02e-6, int8 <= 4.44e-6 vs float64, cos 1.0, repeats identical.

## Pair files this wave

No Trit Pack / Handshake / Quant Chief pair report for the 2026-11-29 02:55 wave reached this lane, and no Chief-named item was found (builders idle), so this fire took the chained question from the 18:55 note. This note only adds one new file under junior_osai/vault/findings/. HEAD at clone (3f5888c) and the 6-hour check are in the push commit message.

## Next question

The peak is now set by kernel scratch, not by weights or prefill activations. Next: shrink both formats' scratch to the chunk on the same C 128 request. Size u16dmm's f32 staging to one gd2 chunk (128 rows × in) instead of 256 × F, and loop u16ft over 256-row sub-ranges so its per-worker int8 tile is 256 × in instead of RMAX × in. Shrink i8dmm / i8d staging the same way. Then measure peak total bytes, the decode step time and request time. Does int8 / u16 peak total reach >= 1.5x (estimate from this run's split: ~73 vs ~113 MB, about 1.54x, if both scratches go to ~0), and how much decode speed does the sub-range loop cost u16ft?

## Script (v16t.py)

```python
#!/usr/bin/env python3
"""V16T: CHUNKED prefill on the same end-to-end request as V16S (18:55 11/28): 1024-token prompt prefilled as C-token causal chunks
(C 1024 = the 18:55 one-pass control, C 256 = 4 chunks, C 128 = 8 chunks), each chunk attends to the growing f32 KV cache, then 256 B 1
decode steps. W 8 pool, full bitnetd layer with causal GQA attention, 02:5x MT 11/29. Base: /workspace/bench1855_1128/v16s.py exec'd
without main() (-> v16r -> v16q ... : same weights, P16 8-trit uint16 pack with exact trit round-trip asserts, gd2, u16dmm/u16ft/i8dmm/i8d).
New: request_c(xs, rq, C) and per-config chunk-sized kernel scratch (TMPN = C * 256 per worker) for the memory pass.
Question: once the B 1024 prefill transients shrink, does the per-request peak total bytes (weights + tracemalloc peak of KV, activations,
scores, scratch) reach int8 / u16 >= 1.5x, and what does chunking cost in request time?
Usage: OPENBLAS_NUM_THREADS=1 XSEED=s python3 v16t.py out.json"""
import json, os, sys, gc, tracemalloc
import numpy as np
_S = open("/workspace/bench0255_1129/v16s.py").read(); _S = _S[:_S.rstrip().rfind("main()")]
_argv = sys.argv; exec(compile(_S, "v16s.py", "exec")); sys.argv = _argv
CS = (1024, 256, 128); PAIRS = ["u16_mm_ft", "u16_mm_mm", "i8_mm_d", "i8_mm_mm"]; ROUNDS = 3
def request_c(xs, rq, C, keep=False):
    pf, dc = RQ[rq]; Kc = np.zeros((NT, KVH, HD), np.float32); Vc = np.zeros((NT, KVH, HD), np.float32)
    tp = dict(lin=0.0, att=0.0); td = dict(lin=0.0, att=0.0); ys = [] if keep else None
    t0 = pc()
    for p0 in range(0, P_LEN, C):
        yp = layer_kv(xs[p0:p0 + C], pf, Kc, Vc, p0, tp)
        if keep: ys.append(yp)
        del yp
    t_pf = pc() - t0; t1 = pc()
    for j in range(N_DEC):
        yd = layer_kv(xs[P_LEN + j:P_LEN + j + 1], dc, Kc, Vc, P_LEN + j, td)
        if keep: ys.append(yd)
    t_dc = pc() - t1
    r = dict(pf=t_pf * 1e3, dc=t_dc * 1e3, tot=(t_pf + t_dc) * 1e3, pf_att=tp["att"] * 1e3, pf_lin=tp["lin"] * 1e3)
    return (r, np.concatenate(ys, 0)) if keep else r
def main():
    global TMPN
    seed = int(os.environ.get("XSEED", "1")); res = dict(xseed=seed, numpy=np.__version__, cpus=os.cpu_count(), W=W, load=os.getloadavg(), err={}, mem={}, time={})
    W8 = sum(par.F8[k]["Q"].nbytes + par.F8[k]["g"].nbytes for k in SITES); W16 = sum(P16[k]["PR"].nbytes + P16[k]["g"].nbytes for k in SITES)
    xs = np.random.default_rng(seed * 100 + 7).standard_normal((NT, D)).astype(np.float32)
    REFS = {b: ref_kv(xs, b) for b in (2, 8)}
    cfgs = [(p, C) for C in CS for p in PAIRS]; key = lambda p, C: f"{p}@C{C}"
    TMPN = 1024 * 256; _s.clear()
    for p, C in cfgs:
        r0, y0 = request_c(xs, p, C, keep=True); r1, y1 = request_c(xs, p, C, keep=True); rf = REFS[8 if p.startswith("i8") else 2]
        res["err"][key(p, C)] = dict(mab=float(np.abs(y0 - rf).max()), cos=cos(y0, rf), identical=bool(np.array_equal(y0, y1)))
        print("err", key(p, C), res["err"][key(p, C)], flush=True)
    for p, C in cfgs:   # memory pass: chunk-sized tmp scratch, fresh scratch dict, tracemalloc peak over the whole request
        _s.clear(); gc.collect(); TMPN = C * 256; tracemalloc.start(); request_c(xs, p, C); cur, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
        scrb = sum(a.nbytes for a in _s.values()); wb = W16 + LUT16U.nbytes if p.startswith("u16") else W8
        res["mem"][key(p, C)] = dict(weights=wb, kv=2 * NT * KVD * 4, scratch=scrb, peak_transient=peak, peak_total=wb + peak, peak_total_ex_scratch=wb + peak - scrb)
        print("mem", key(p, C), res["mem"][key(p, C)], flush=True)
    _s.clear(); gc.collect(); TMPN = 1024 * 256
    for p, C in cfgs: request_c(xs, p, C)
    rm = {key(p, C): [] for p, C in cfgs}; names = list(rm); cmap = dict((key(p, C), (p, C)) for p, C in cfgs)
    for rd in range(ROUNDS):
        for k in names[rd % len(names):] + names[:rd % len(names)]: rm[k].append(request_c(xs, *cmap[k]))
    o = {k: {f: dict(med=float(np.median([r[f] for r in v])), lo=min(r[f] for r in v), hi=max(r[f] for r in v)) for f in v[0]} for k, v in rm.items()}
    for k in names: print(k, " ".join(f"{f} {v['med']:.1f}[{v['lo']:.1f}-{v['hi']:.1f}]" for f, v in o[k].items()), flush=True)
    res["time"] = dict(cfg=o, rounds=rm); res["bytes"] = dict(u16=W16, int8=W8, lut=LUT16U.nbytes)
    json.dump(res, open(sys.argv[1], "w"), indent=1)
main()
```

close: f88f326787995da3
