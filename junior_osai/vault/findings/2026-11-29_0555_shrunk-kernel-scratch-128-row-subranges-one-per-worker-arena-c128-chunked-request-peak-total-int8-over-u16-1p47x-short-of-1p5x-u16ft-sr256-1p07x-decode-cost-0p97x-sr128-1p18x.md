---
local: true
date: 2026-11-29
wave: "2026-11-29 05:55 slot (fired 05:45 MT, ran ~05:47–06:20 MT; no Trit Pack / Handshake / Quant Chief pair report for this wave reached this lane; Quant Chief has named no eligible item: builders idle, ROADMAP.md / BETA_TO_OS.md exhausted)"
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: "not-viable (same C 128 chunked request as 02:55: 1024-token prefill as 8 × 128 chunks against the growing f32 KV + 256 B 1 decode steps, W 8 pool, full bitnetd layer. Kernel staging cut to 128-row sub-ranges in one per-worker arena shared by the prefill and decode kernel: peak total int8 / u16 goes 1.176x -> 1.466x for the matched mm pair (141.35 vs 96.39 MB) and 1.467x for i8_mm_d_S / u16_mm_ft_S128, the same in all 3 runs (worst 1.466x). That is just under the 1.5x bar. With u16ft at the asked 256-row sub-range, the u16 arena is 256 rows and the best-time pair is only 1.073x. The peak is now prefill activations + KV (~43 MB, the same for both formats) plus the arena. Decode cost of the u16ft sub-range loop: SR 256 0.97x of as-is (median; 0.95–1.24x), SR 128 1.18x. Best-time request u16 / int8 1.33x (SR 256) / 1.58x (SR 128) slower. Error unchanged: u16 <= 1.02e-6, int8 <= 4.44e-6 vs float64, cos 1.0, repeats and shrunk-vs-as-is outputs bit-identical)"
tags: [osai, vault, findings, ternary, i2sd, bitnetd, end-to-end, request, chunked-prefill, prefill, decode, kv-cache, attention, gqa, thread-pool, gd2, uint16, eight-trit-pack, base-3, tracemalloc, peak-memory, kernel-scratch, scratch-arena, sub-range, int8-control, int8, numpy, not-viable]
---

# Shrinking kernel scratch to 128-row sub-ranges in one per-worker arena: peak total int8 / u16 reaches 1.47x on the C 128 request, just short of 1.5x

The 02:55 note ([[2026-11-29_0255_chunked-prefill-c256-c128-growing-kv-end-to-end-request-peak-total-bytes-u16-vs-int8-w8-pool-matched-1p18-1p22x-best-pair-0p53-0p65x-scratch-bound-time-1p28-1p55x-slower]]) found that on the C 128 chunked request the peak is set by kernel scratch, not by weights. u16dmm stages 256 × F f32 per worker, and u16ft's per-worker int8 tile is RMAX (1736) × in. The matched-pair int8 / u16 peak total was only 1.176x, and the best-time pair was below 1x. Its next question: shrink both formats' scratch to the chunk (u16dmm f32 staging to 128 rows × in, u16ft looped over 256-row sub-ranges, i8dmm / i8d the same way). Does int8 / u16 peak total reach >= 1.5x (02:55 estimate ~1.54x), and how much decode speed does the sub-range loop cost u16ft? No earlier note changed the kernel staging size or measured a shared prefill/decode scratch arena, so this is not a repeat.

## Question

On the same C 128 request (same weights, gd2 chunk lists, attention and KV code), with sub-range-staged kernels vs the 02:55 kernels as an as-is control: (1) peak total bytes per request (weights + tracemalloc peak) for the matched pair (u16_mm_mm vs i8_mm_mm) and the best-time pair (u16_mm_ft vs i8_mm_d). Is int8 / u16 >= 1.5x in the median, and what is the worst run? (2) decode step time, prefill time and request time, shrunk vs as-is, and u16 vs int8.

## Method

- Box: 8 CPUs, numpy 2.5.4, OPENBLAS_NUM_THREADS=1, W 8 thread pool, nothing bound, no network, python3 + numpy only, no installs, no model download. Shared box; ratios are taken within a run, medians reported.
- Script v16u.py (below) exec's /workspace/bench0555_1129/v16t.py without its main(). That file is the 02:55 script with only its exec path changed, and it exec's v16s.py (byte-identical copy). So weights (seeded synthetic ternary, D 2560, F 6912, 20 q / 5 kv heads × 128), the P16 8-trit uint16 pack with exact trit round-trip asserts, gd2 chunk lists (kind "8d": 256-row chunks, then 64), layer_kv() and the as-is kernels are the 02:55 ones.
- Shrunk kernels (same math, same chunk lists and worker split; only the staging changes):
  - u16dmmS loops 128-row sub-ranges per gd2 chunk: take -> int8 (128 × in) -> f32 (128 × in) -> x @ s.T -> tmp (B × 128) -> y.
  - u16ftS loops SR-row sub-ranges of its static worker range (up to RMAX 1736 rows), with SR 256 as asked plus SR 128 as an extra point, then per-b np.dot.
  - i8dmmS and i8dS loop 128-row sub-ranges: int8 Q -> f32 (128 × in), then matmul or per-b np.dot. i8dS has no unused u32 buffer and no separate copy per chunk size.
  - All shrunk kernels draw from ONE per-worker arena (Ak take buffer, Af f32 staging, At tmp). The arena is sized for the pair's largest sub-range (256 rows for u16_mm_ft_S256, else 128) and shared by the pair's prefill and decode kernels, because they never run at the same time.
- Configs (all C 128): as-is u16_mm_ft, u16_mm_mm, i8_mm_d, i8_mm_mm; shrunk u16_mm_ft_S256, u16_mm_ft_S128, u16_mm_mm_S, i8_mm_d_S, i8_mm_mm_S.
- Error: every config run twice vs the float64 causal references over all 1280 rows; bit-identity of repeats; shrunk output vs as-is output.
- Memory pass: per config, BOTH scratch dicts are cleared (_s and par._scr), then tracemalloc runs over the whole request, with the peak reset between prefill and decode to get each phase's peak. peak_total = weights (+ LUT for u16) + max phase peak. Correction to 02:55: it cleared only _s, so i8d's par._scr scratch had been allocated before tracemalloc started and was not counted. Corrected as-is i8_mm_d is 222.70 MB, not 170.19, so the 02:55 best-time C 128 ratio is 0.697x, not 0.532x. The matched-pair 1.176x is unchanged.
- Timing: one warm request per config, then 3 rounds of all 9 in rotated order; 3 runs (XSEED 1, 2, 3); ~7 min per run.
- Command: `cd /workspace/bench0555_1129; for s in 1 2 3; do OPENBLAS_NUM_THREADS=1 XSEED=$s python3 v16u.py run$s.json > run$s.txt 2> run$s.err; done; python3 agg.py`

## Results

Runs: 3 (XSEED 1, 2, 3), 8 CPUs, numpy 2.5.4, W 8, C 128, ROUNDS 3 per run, rotated order; load at start: 0.50; 2.97; 2.16.

### Peak total bytes per request (weights + tracemalloc peak; both scratch dicts cleared first; run 1 / 2 / 3, MB)

| config | weights | kernel scratch | prefill peak | decode peak | peak total | peak phase |
|---|---|---|---|---|---|---|
| u16_mm_ft | 17.51 | 224.44 / 224.44 / 224.44 | 127.16 / 127.16 / 127.16 | 302.18 / 302.18 / 302.17 | 319.69 / 319.69 / 319.68 | decode |
| u16_mm_mm | 17.51 | 71.83 / 71.83 / 71.83 | 127.16 / 127.16 / 127.16 | 104.47 / 104.47 / 104.47 | 144.67 / 144.67 / 144.67 | prefill |
| i8_mm_d | 69.56 | 146.15 / 146.15 / 146.15 | 100.63 / 100.63 / 100.63 | 153.14 / 153.14 / 153.14 | 222.70 / 222.70 / 222.70 | decode |
| i8_mm_mm | 69.56 | 57.67 / 57.67 / 57.67 | 100.63 / 100.63 / 100.63 | 64.66 / 64.66 / 64.66 | 170.19 / 170.19 / 170.19 | prefill |
| u16_mm_ft_S256 | 17.51 | 71.30 / 71.30 / 71.30 | 114.27 / 114.27 / 114.27 | 106.60 / 106.60 / 106.60 | 131.78 / 131.78 / 131.78 | prefill |
| u16_mm_ft_S128 | 17.51 | 35.91 / 35.91 / 35.91 | 78.86 / 78.86 / 78.86 | 57.06 / 57.06 / 57.06 | 96.37 / 96.37 / 96.37 | prefill |
| u16_mm_mm_S | 17.51 | 35.91 / 35.91 / 35.91 | 78.88 / 78.88 / 78.88 | 56.17 / 56.17 / 56.17 | 96.39 / 96.39 / 96.39 | prefill |
| i8_mm_d_S | 69.56 | 28.84 / 28.84 / 28.84 | 71.79 / 71.79 / 71.79 | 35.82 / 35.82 / 35.82 | 141.35 / 141.35 / 141.35 | prefill |
| i8_mm_mm_S | 69.56 | 28.84 / 28.84 / 28.84 | 71.79 / 71.79 / 71.79 | 35.82 / 35.82 / 35.82 | 141.35 / 141.35 / 141.35 | prefill |

### Peak total ratio int8 / u16 (higher = ternary uses less)

| pair | run 1 / 2 / 3 | median | worst |
|---|---|---|---|
| matched mm, shrunk: i8_mm_mm_S / u16_mm_mm_S | 1.466x / 1.466x / 1.466x | 1.466x | 1.466x |
| best-time, shrunk (u16ft SR 256): i8_mm_d_S / u16_mm_ft_S256 | 1.073x / 1.073x / 1.073x | 1.073x | 1.073x |
| best-time, shrunk (u16ft SR 128): i8_mm_d_S / u16_mm_ft_S128 | 1.467x / 1.467x / 1.467x | 1.467x | 1.467x |
| matched mm, as-is: i8_mm_mm / u16_mm_mm | 1.176x / 1.176x / 1.176x | 1.176x | 1.176x |
| best-time, as-is: i8_mm_d / u16_mm_ft | 0.697x / 0.697x / 0.697x | 0.697x | 0.697x |

### Time per request (median of 3 rounds per run; run 1 / 2 / 3, ms)

| config | prefill | decode (256 steps) | decode step median | request total |
|---|---|---|---|---|
| u16_mm_ft | 294 / 297 / 267 | 3032 / 2999 / 2732 | 11.25 / 11.60 / 10.19 | 3325 / 3296 / 2999 |
| u16_mm_mm | 277 / 262 / 256 | 5987 / 5522 / 5766 | 23.22 / 21.40 / 22.37 | 6264 / 5784 / 6016 |
| i8_mm_d | 240 / 248 / 253 | 1944 / 1909 / 1950 | 7.53 / 7.18 / 7.44 | 2184 / 2160 / 2212 |
| i8_mm_mm | 252 / 228 / 240 | 5080 / 4789 / 4818 | 19.78 / 18.62 / 18.68 | 5332 / 5016 / 5046 |
| u16_mm_ft_S256 | 289 / 275 / 286 | 2855 / 2859 / 3237 | 10.93 / 10.97 / 12.62 | 3144 / 3126 / 3504 |
| u16_mm_ft_S128 | 279 / 280 / 301 | 3463 / 3546 / 3503 | 13.11 / 13.67 / 13.14 | 3742 / 3826 / 3804 |
| u16_mm_mm_S | 300 / 311 / 298 | 5381 / 6190 / 5106 | 20.60 / 23.54 / 19.46 | 5692 / 6501 / 5405 |
| i8_mm_d_S | 247 / 270 / 254 | 2131 / 2235 / 2111 | 8.17 / 8.62 / 8.12 | 2371 / 2506 / 2365 |
| i8_mm_mm_S | 287 / 264 / 246 | 4055 / 4245 / 3982 | 15.62 / 16.24 / 15.32 | 4364 / 4509 / 4228 |

### Time ratios (per run, from medians; > 1 = first is slower)

| ratio | run 1 / 2 / 3 | median |
|---|---|---|
| decode step, u16ft SR 256 shrunk / as-is | 0.972x / 0.945x / 1.238x | 0.972x |
| decode step, u16ft SR 128 shrunk / as-is | 1.165x / 1.178x / 1.289x | 1.178x |
| decode step, u16dmm shrunk / as-is | 0.887x / 1.100x / 0.870x | 0.887x |
| decode step, i8d shrunk / as-is | 1.085x / 1.201x / 1.091x | 1.091x |
| decode step, i8dmm shrunk / as-is | 0.790x / 0.872x / 0.820x | 0.820x |
| prefill, u16dmm shrunk / as-is (u16_mm_mm) | 1.082x / 1.188x / 1.165x | 1.165x |
| prefill, i8dmm shrunk / as-is (i8_mm_mm) | 1.139x / 1.155x / 1.022x | 1.139x |
| request, u16_mm_ft_S256 / as-is | 0.946x / 0.948x / 1.168x | 0.948x |
| request, i8_mm_d_S / as-is | 1.086x / 1.160x / 1.069x | 1.086x |
| request u16 / int8, best-time shrunk (u16_mm_ft_S256 / i8_mm_d_S) | 1.326x / 1.248x / 1.482x | 1.326x |
| request u16 / int8, best-time shrunk (u16_mm_ft_S128 / i8_mm_d_S) | 1.578x / 1.527x / 1.608x | 1.578x |
| request u16 / int8, matched mm shrunk | 1.304x / 1.442x / 1.278x | 1.304x |
| decode step u16 / int8, best-time shrunk (S256 / i8d_S) | 1.338x / 1.272x / 1.554x | 1.338x |
| request u16 / int8, best-time as-is | 1.522x / 1.526x / 1.356x | 1.522x |

Error vs float64 causal reference over all 1280 rows (every config, every run): u16 max abs 1.02e-06, int8 max abs 4.44e-06, min cos 1.000000000000, repeat-identical True. Shrunk vs as-is outputs: max abs diff 0, bit-identical True.
## Verdict

**not-viable (memory 1.466x, just under the 1.5x bar; no speed win).** Shrinking the staging works. Matched-pair kernel scratch falls 71.83 -> 35.91 MB (u16) and 57.67 -> 28.84 MB (int8). The matched-pair peak total falls 144.67 -> 96.39 MB (u16) and 170.19 -> 141.35 MB (int8), so int8 / u16 goes 1.176x -> **1.466x**. The pair i8_mm_d_S / u16_mm_ft_S128 gives **1.467x**. All memory numbers are deterministic and identical in all 3 runs, so median = worst = 1.466x. The 02:55 estimate of ~1.54x assumed scratch near 0. With 128-row staging, the scratch is still 35.9 MB (u16: 3.54 MB f32 + 0.88 MB take buffer per worker) vs 28.8 MB (int8: f32 only). The u16 take buffer alone (7.1 MB) is the gap to 1.5x: u16 would need <= 94.2 MB. Both peaks now come from prefill. Each is about 43 MB of prefill activations, attention scores and KV (identical code for both formats) plus the arena plus weights: u16 17.5 + 35.9 + 43.0, int8 69.6 + 28.8 + 43.0. The weight saving (52 MB) is now ~54% of the int8 peak, but it is not yet enough.

With u16ft at the asked 256-row sub-range, the shared u16 arena is 256 rows (71.3 MB), and the best-time pair is only **1.073x** (131.78 vs 141.35 MB). That is still much better than as-is (0.697x, with i8d scratch now counted). Prior framings (weights 3.97x, weights + KV 3.16x) are not counted.

Time: the u16ft sub-range loop at SR 256 costs nothing measurable. Its decode step is 0.972x of as-is (median; 0.945 / 0.972 / 1.238x, and run 3 had load ~2–3). At SR 128 it costs 1.178x (1.165–1.289x). u16dmm decode 0.89x, i8dmm decode 0.82x (smaller f32 tiles stay in cache). i8d decode 1.09x. Prefill 1.14–1.17x slower for both formats (more Python loop iterations). The best-time request is still slower on u16 than int8: 1.326x at SR 256 (1.25–1.48x) and 1.578x at SR 128 (1.53–1.61x). The matched mm request is 1.30x slower. Error is unchanged: u16 <= 1.02e-6, int8 <= 4.44e-6 vs float64, cos 1.0, repeats bit-identical, and shrunk outputs bit-identical to as-is outputs.

## Pair files this wave

No Trit Pack / Handshake / Quant Chief pair report for the 2026-11-29 05:55 wave reached this lane, and no Chief-named item was found (builders idle, ROADMAP.md / BETA_TO_OS.md exhausted), so this fire took the chained question from the 02:55 note. This note only adds one new file under junior_osai/vault/findings/. HEAD at clone and the 6-hour check are in the push commit message.

## Next question

At 128-row staging, the u16 take buffer (7.1 MB) and the f32 arena keep the matched pair at 1.466x. Next: on the same C 128 request, cut every kernel's sub-range to 64 rows (u16 f32 1.77 + take 0.44 MB per worker; int8 f32 1.77 MB). Also try u16 with no separate take buffer: take straight into the low bytes of the f32 arena, then cast in place back to front. Separately, try C 64 chunks to shrink the ~43 MB shared prefill activations. Does int8 / u16 peak total cross 1.5x (estimate ~1.6x at SR 64), and what do the extra loop iterations cost in prefill and decode time for each format?

## Script (v16u.py)

```python
#!/usr/bin/env python3
"""V16U: SHRUNK kernel scratch on the 02:55 C 128 chunked request (1024-token prefill as 8 x 128 causal chunks against the growing f32 KV
cache + 256 B 1 decode steps, W 8 pool, full bitnetd layer, D 2560, F 6912, 20 q / 5 kv heads x 128), 05:5x MT 11/29.
Base: /workspace/bench0555_1129/v16t.py (copy of the 02:55 script) exec'd without main() -> v16s -> v16r ...: same weights, P16 8-trit
uint16 pack with exact trit round-trip asserts, gd2 schedule (chunk kind "8d": 256-row chunks, then 64), request_c(), layer_kv().
Shrunk kernels (same math, same chunk lists; only the staging is cut to a row sub-range and kept in ONE per-worker arena that the
prefill and decode kernel of a pair share, since they never run at the same time):
  u16dmmS : per gd2 chunk, loop 128-row sub-ranges: take -> int8 (128 x in) -> f32 (128 x in) -> x @ s.T -> tmp (B x 128) -> y
  u16ftS  : per static worker range (up to RMAX 1736 rows), loop SR-row sub-ranges (SR 256 as asked; SR 128 extra): take -> f32 -> per-b np.dot
  i8dmmS  : per gd2 chunk, loop 128-row sub-ranges: int8 Q -> f32 (128 x in) -> x @ s.T -> tmp -> y
  i8dS    : per gd2 chunk, loop 128-row sub-ranges: int8 Q -> f32 (128 x in) -> per-b np.dot (no unused u32 buffer, no per-T copies)
As-is controls are the 02:55 kernels unchanged. Memory pass clears BOTH scratch dicts (_s and par._scr) so every config's kernel
scratch is allocated inside tracemalloc (02:55 cleared only _s, so rows8d's par._scr scratch was not counted for i8_mm_d).
Usage: OPENBLAS_NUM_THREADS=1 XSEED=s python3 v16u.py out.json"""
import json, os, sys, gc, tracemalloc
import numpy as np
_S = open("/workspace/bench0555_1129/v16t.py").read(); _S = _S[:_S.rstrip().rfind("main()")]
_argv = sys.argv; exec(compile(_S, "v16t.py", "exec")); sys.argv = _argv
C_ = 128; ROUNDS = 3; AR = dict(rows=128)
def ascr(key, n, dt):   # one per-worker arena, sized for the pair's largest sub-range (AR["rows"])
    if key not in _s: _s[key] = np.empty(n, dt)
    return _s[key]
def mk_udS(SR):
    def r(PR, x, y, r0, r1, T, w, i):
        q = PR.shape[1]; n = r1 - r0; B = x.shape[0]; R_ = AR["rows"]
        su = ascr(("Ak", w), R_ * Q8, np.uint64); sb = ascr(("Af", w), R_ * F, np.float32); tmp = ascr(("At", w), C_ * 128, np.float32)
        for a in range(0, n, SR):
            m = min(SR, n - a); u = su[:m * q].reshape(m, q); s = sb[:m * i].reshape(m, i)
            np.take(LUT16U, PR[r0 + a:r0 + a + m], out=u); np.copyto(s, u.view(np.int8).reshape(m, i), casting="unsafe")
            t = tmp[:B * m].reshape(B, m); np.matmul(x, s.T, out=t); y[:, r0 + a:r0 + a + m] = t
    return r
def mk_ftS(SR):
    def r(PR, x, y, r0, r1, T, w, i):
        q = PR.shape[1]; n = r1 - r0; R_ = AR["rows"]
        su = ascr(("Ak", w), R_ * Q8, np.uint64); sb = ascr(("Af", w), R_ * F, np.float32)
        for a in range(0, n, SR):
            m = min(SR, n - a); u = su[:m * q].reshape(m, q); s = sb[:m * i].reshape(m, i)
            np.take(LUT16U, PR[r0 + a:r0 + a + m], out=u); np.copyto(s, u.view(np.int8).reshape(m, i), casting="unsafe")
            for b in range(x.shape[0]): np.dot(s, x[b], out=y[b, r0 + a:r0 + a + m])
    return r
def mk_8mmS(SR):
    def r(Q, x, y, r0, r1, T, w, i):
        B = x.shape[0]; R_ = AR["rows"]; sb = ascr(("Af", w), R_ * F, np.float32); tmp = ascr(("At", w), C_ * 128, np.float32)
        for o0 in range(r0, r1, SR):
            m = min(SR, r1 - o0); s = sb[:m * i].reshape(m, i); np.copyto(s, Q[o0:o0 + m], casting="unsafe")
            t = tmp[:B * m].reshape(B, m); np.matmul(x, s.T, out=t); y[:, o0:o0 + m] = t
    return r
def mk_8dS(SR):
    def r(Q, x, y, r0, r1, T, w, i):
        R_ = AR["rows"]; sb = ascr(("Af", w), R_ * F, np.float32)
        for o0 in range(r0, r1, SR):
            m = min(SR, r1 - o0); s = sb[:m * i].reshape(m, i); np.copyto(s, Q[o0:o0 + m], casting="unsafe")
            for b in range(x.shape[0]): np.dot(s, x[b], out=y[b, o0:o0 + m])
    return r
KU["u16dmmS"] = (mk_udS(128), "8d"); KD["u16ftS256"] = mk_ftS(256); KD["u16ftS128"] = mk_ftS(128); K8["8dmmS"] = mk_8mmS(128); K8["8dS"] = mk_8dS(128)
RQ.update({"u16_mm_ft_S256": (("u16dmmS", 128, "gd2"), ("u16ftS256", 8, "st")), "u16_mm_ft_S128": (("u16dmmS", 128, "gd2"), ("u16ftS128", 8, "st")),
           "u16_mm_mm_S": (("u16dmmS", 128, "gd2"), ("u16dmmS", 128, "gd2")),
           "i8_mm_d_S": (("8dmmS", 128, "gd2"), ("8dS", 128, "gd2")), "i8_mm_mm_S": (("8dmmS", 128, "gd2"), ("8dmmS", 128, "gd2"))})
ARR = {"u16_mm_ft_S256": 256}
CFG = ["u16_mm_ft", "u16_mm_mm", "i8_mm_d", "i8_mm_mm", "u16_mm_ft_S256", "u16_mm_ft_S128", "u16_mm_mm_S", "i8_mm_d_S", "i8_mm_mm_S"]
def request_m(xs, rq, keep=False, mem=False):   # C 128 chunked request; per-step decode times; optional per-phase tracemalloc peaks
    AR["rows"] = ARR.get(rq, 128); pf, dc = RQ[rq]; Kc = np.zeros((NT, KVH, HD), np.float32); Vc = np.zeros((NT, KVH, HD), np.float32)
    tp = dict(lin=0.0, att=0.0); td = dict(lin=0.0, att=0.0); ys = [] if keep else None; steps = []
    t0 = pc()
    for p0 in range(0, P_LEN, C_):
        yp = layer_kv(xs[p0:p0 + C_], pf, Kc, Vc, p0, tp)
        if keep: ys.append(yp)
        del yp
    t_pf = pc() - t0
    if mem: pk_pf = tracemalloc.get_traced_memory()[1]; tracemalloc.reset_peak()
    t1 = pc()
    for j in range(N_DEC):
        ts = pc(); yd = layer_kv(xs[P_LEN + j:P_LEN + j + 1], dc, Kc, Vc, P_LEN + j, td); steps.append(pc() - ts)
        if keep: ys.append(yd)
    t_dc = pc() - t1
    r = dict(pf=t_pf * 1e3, dc=t_dc * 1e3, tot=(t_pf + t_dc) * 1e3, step_med=float(np.median(steps)) * 1e3, dc_lin=td["lin"] * 1e3, dc_att=td["att"] * 1e3)
    if mem: r["pk_pf"] = pk_pf; r["pk_dc"] = tracemalloc.get_traced_memory()[1]
    return (r, np.concatenate(ys, 0)) if keep else r
def clear_scr(): _s.clear(); par._scr.clear(); gc.collect()
def main():
    global TMPN
    seed = int(os.environ.get("XSEED", "1")); res = dict(xseed=seed, numpy=np.__version__, cpus=os.cpu_count(), W=W, RMAX=RMAX, load=os.getloadavg(), err={}, mem={}, time={})
    W8 = sum(par.F8[k]["Q"].nbytes + par.F8[k]["g"].nbytes for k in SITES); W16 = sum(P16[k]["PR"].nbytes + P16[k]["g"].nbytes for k in SITES)
    xs = np.random.default_rng(seed * 100 + 7).standard_normal((NT, D)).astype(np.float32)
    REFS = {b: ref_kv(xs, b) for b in (2, 8)}; TMPN = C_ * 256; OUT = {}
    for p in CFG:
        clear_scr(); r0, y0 = request_m(xs, p, keep=True); r1, y1 = request_m(xs, p, keep=True); rf = REFS[8 if p.startswith("i8") else 2]; OUT[p] = y0
        res["err"][p] = dict(mab=float(np.abs(y0 - rf).max()), cos=cos(y0, rf), identical=bool(np.array_equal(y0, y1)))
        print("err", p, res["err"][p], flush=True)
    for p in CFG:
        if p.endswith(("_S", "_S256", "_S128")):
            b = p.rsplit("_S", 1)[0]; res["err"][p]["vs_asis_mab"] = float(np.abs(OUT[p] - OUT[b]).max()); res["err"][p]["vs_asis_identical"] = bool(np.array_equal(OUT[p], OUT[b]))
    del OUT
    for p in CFG:   # memory pass: both scratch dicts cleared, tracemalloc over the whole request (prefill and decode peaks split)
        clear_scr(); tracemalloc.start(); r = request_m(xs, p, mem=True); tracemalloc.stop()
        scrb = sum(a.nbytes for a in _s.values()) + par.live_scratch_bytes(); wb = W16 + LUT16U.nbytes if p.startswith("u16") else W8; pk = max(r["pk_pf"], r["pk_dc"])
        res["mem"][p] = dict(weights=wb, kv=2 * NT * KVD * 4, scratch=scrb, pk_pf=r["pk_pf"], pk_dc=r["pk_dc"], peak_transient=pk, peak_total=wb + pk,
                             phase="prefill" if r["pk_pf"] >= r["pk_dc"] else "decode")
        print("mem", p, res["mem"][p], flush=True)
    clear_scr()
    for p in CFG: request_m(xs, p)
    rm = {p: [] for p in CFG}
    for rd in range(ROUNDS):
        for p in CFG[rd % len(CFG):] + CFG[:rd % len(CFG)]: rm[p].append(request_m(xs, p))
    o = {k: {f: dict(med=float(np.median([r[f] for r in v])), lo=min(r[f] for r in v), hi=max(r[f] for r in v)) for f in v[0]} for k, v in rm.items()}
    for k in CFG: print(k, " ".join(f"{f} {v['med']:.2f}[{v['lo']:.2f}-{v['hi']:.2f}]" for f, v in o[k].items()), flush=True)
    res["time"] = dict(cfg=o, rounds=rm); res["bytes"] = dict(u16=W16, int8=W8, lut=LUT16U.nbytes)
    json.dump(res, open(sys.argv[1], "w"), indent=1)
main()
```

close: 824f7ef4309be264
