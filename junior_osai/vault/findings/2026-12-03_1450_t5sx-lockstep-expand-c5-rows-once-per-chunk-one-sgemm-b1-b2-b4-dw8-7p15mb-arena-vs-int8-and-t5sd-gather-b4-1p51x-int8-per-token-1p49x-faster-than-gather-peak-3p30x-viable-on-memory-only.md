---
local: true
date: 2026-12-03
wave: "2026-12-03 14:50 fire (ran ~14:50-15:10 MT; no pair reports or Quant Chief item were passed to this run; quant builders idle; question taken from the 1045 next question)"
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: "viable (on memory only vs int8; targets on speed missed). t5sx lockstep decode (expand each chunk's base-3 c5 rows to f32 +-1/0 rows ONCE with take(LUT5F), then ONE sgemm with B columns) at DW 8 and the 893,440 B/worker decode arena: per-token decode linear 7.85 / 4.29 / 2.33 ms at B 1 / 2 / 4 vs matched int8 4.39 / 2.75 / 1.68 ms = 1.77x / 1.63x / 1.51x of int8 (target <=1.2x at B 4 missed); 1.487x [1.463-1.504] faster per token than the 1045 t5sd gather lockstep at B 4 (3.41 ms; target >=1.5x missed by a hair); peak total 24.12 / 25.50 / 28.30 MB vs 89.25 / 90.67 / 93.41 MB for int8 + K8V4 = 3.70x / 3.56x / 3.30x (target >=3.0x at B 4 met; t5sd gather B 4 was 33.53 MB = 2.79x); min cos 0.9999636, repeats bit-identical."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, end-to-end, request, chunked-prefill, decode, decode-linear, decode-arena, lockstep, multi-request, batched-decode, base3, five-trit-per-byte, t5sx, expand-sgemm, 1p6-bit, static-split, kv-cache, k8v4, head-major, tracemalloc, peak-memory, int8-control, matched-baseline, numpy, viable-memory, targets-missed]
---

# t5sx lockstep decode at B 1 / 2 / 4: expand each chunk's 5-trits/byte codes to f32 +-1/0 rows once, then one sgemm with B columns. Per token it runs at 1.51x of matched int8 at B 4 (down from 2.25x for the t5sd gather lockstep) and 1.49x faster than the gather. Peak is 3.30x below int8 + K8V4 at B 4 (gather: 2.79x). Viable on memory only

Previous note: [[2026-12-03_1045_lockstep-b2-b4-t5sd-static-split-decode-dw8-7p15mb-arena-one-table-per-step-b-streams-per-lookup-vs-int8-b-column-matmul-per-token-dec-lin-1p58x-vs-t5sd-b1-floor-flat-b2-b4-2p32x-int8-at-b4-peak-2p79x-viable-on-memory-only]]. It decoded B 2 / 4 requests in lockstep through the t5sd gather path (one 243-entry table per step for all streams, B values per lookup) and found the t5sd per-token floor flat from B 2 to B 4 (4.42 / 4.06 ms) while int8 kept amortizing, so t5sd fell to 1.56x / 2.32x of int8 per token, with peak 3.27x / 2.79x below int8 + K8V4 because the B-wide tables grow with B. Its next question is this note.

Not a repeat: 2026-11-25_0545 ran a void5 expand + matmul in a context-free layer with no requests, KV or bounded arena; the 0306 .. 1045 chunked-request series never used an expand-then-sgemm decode with base-3 codes in lockstep.

## Question

Same workload as 0306 .. 1045: one full bitnetd layer (qkv 3840x2560, o 2560x2560, gate/up 13824x2560, down 2560x6912, GQA 20 q / 5 kv heads x 128), 1024-token prefill in 64-token causal chunks plus 256 single-token decode steps per request, W 8 prefill pool, DW 8 decode workers, head-major K8V4 cache, single-task decode attention with a 1024-key scratch, f64 reference; B independent requests prefilled one after another, then decoded in lockstep.
- Does expanding the c5 rows to f32 once per chunk and doing one sgemm across the B streams (the int8 structure with 1.6-bit codes, no per-step tables) bring per-token decode linear to <=1.2x matched int8 at B 4, and is it >=1.5x faster than the t5sd gather lockstep at B 4?
- Does peak total reach >=3.0x below int8 + K8V4 at B 4 (gather: 2.79x)? Is min cos still >=0.999?

## Method

- Code: rq18.py = rq17.py from the previous note (sha256 prefix f2464ee8d0103575, script printed in full there) with patch.py below applied (rq18.py sha256 prefix 0d343f79ec3ba9d7; patch.py 0e4de52e4dfd1425). Same weights, trits, scales, inputs (XS[b] = rng(seed x 100 + 7 + b)), f64 reference, tracemalloc and timing as 1045.
- t5sx lockstep linear (per site): X^T zero-padded to (5 x groups, B); per chunk np.copyto(c5 rows -> intp index placed at the back of the f32 rows), np.take(LUT5F 256x5, index, axis=0, out=(r, groups, 5) f32, mode clip) (writing element k only overlaps index m <= k), then np.dot(rows (r, 5 x groups), X^T, out=y[a:b] (r, B)). Rows per chunk R = 893,440 // (groups x 20): 87 rows for 2560-wide sites, 32 for down. No tables, no KT / SEL. Prefill is the unchanged t5sd prefill. B 1 t5sx also runs through the lockstep path (n = 1).
- Controls: matched int8 lockstep (i8sd, B 1 / 2 / 4; B 1 is the rq16 request) and the 1045 t5sd gather lockstep at B 4, rerun in the same process for a same-run comparison.
- Main run: XSEED 1/2/3, ROUNDS 3 each, rotated order, one warm-up per config. Per-token decode linear = dc_lin / (B x 256). Values are medians of rounds within a run; ratios are the median [lo-hi] of the 3 per-run ratios. Memory: tracemalloc peak per phase + weights (codes + scales + LUT) + B KV caches.
- A smoke run (XSEED 1, ROUNDS 1, 14:52 MT; i8sd B 4, t5sx B 1 / B 4) checked correctness first (cos 0.9999653 at B 4, identical).
- python3 + numpy 2.5.4 only, 8 CPUs, OPENBLAS_NUM_THREADS=1, no network, nothing bound. Box load from other agents was 3.7-4.5 during the main run (14:53-15:06 MT); run 3 was slower across all configs, so use the within-run ratios.

Command:

```
cd /workspace/bench1450_1203; python3 patch.py; for s in 1 2 3; do CFG="$(cat cfg.txt)" OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s python3 rq18.py run$s.json > run$s.txt 2> run$s.err; done; python3 agg.py
```

cfg.txt:

```
{"i8sd_kv84hs_p64_d1024_C64": ("i8sd", 64, 0, 0), "i8sd_kv84hs_p64_d1024_C64_B2": ("i8sd", 64, 0, 0), "i8sd_kv84hs_p64_d1024_C64_B4": ("i8sd", 64, 0, 0), "t5sd_kv84hs_p64_d1024_pf56x512_a893k_w8_C64_B4": ("t5sd", 64, 56, 512, 893440, 8, 1, "dot"), "t5sx_kv84hs_p64_d1024_pf56x512_a893k_w8_C64_B1": ("t5sx", 64, 56, 512, 893440, 8, 1, "dot"), "t5sx_kv84hs_p64_d1024_pf56x512_a893k_w8_C64_B2": ("t5sx", 64, 56, 512, 893440, 8, 1, "dot"), "t5sx_kv84hs_p64_d1024_pf56x512_a893k_w8_C64_B4": ("t5sx", 64, 56, 512, 893440, 8, 1, "dot")}
```

## Results (main run, 3 seeds x 3 rounds)

| config | B | weights MB | KV MB | peak total MB (med) | peak phase | pk_pf / pk_dc MB | peak x vs matched int8+K8V4 (same B) | request ms med | request x matched int8 | decode lin ms med [lo-hi] | dec lin per token ms | per-token dec lin x matched int8 | per-token speedup vs t5sd-gather B4 | decode att ms med | min cos (all streams) | min per-stream cos | max rel | identical |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i8sd_kv84hs_p64_d1024_C64 | 1 | 69.56 | 1.38 | 89.25 | prefill | 19.69 / 16.67 | 1.000x [1.000-1.000] | 1866 | 1.000x [1.000-1.000] | 1124 [1102-1352] | 4.390 | 1.000x [1.000-1.000] | - | 395 | 0.9999636 | 0.9999636 | 0.0819 | True |
| t5sx_kv84hs_p64_d1024_pf56x512_a893k_w8_C64_B1 | 1 | 13.99 | 1.38 | 24.12 | prefill | 10.13 / 9.66 | 3.700x [3.698-3.700] | 2834 | 1.527x [1.505-1.551] | 2009 [1985-2364] | 7.848 | 1.766x [1.749-1.823] | - | 379 | 0.9999636 | 0.9999636 | 0.0819 | True |
| i8sd_kv84hs_p64_d1024_C64_B2 | 2 | 69.56 | 2.76 | 90.67 | prefill | 21.11 / 18.08 | 1.000x [1.000-1.000] | 2958 | 1.000x [1.000-1.000] | 1407 [1254-1525] | 2.747 | 1.000x [1.000-1.000] | - | 736 | 0.9999642 | 0.9999636 | 0.0819 | True |
| t5sx_kv84hs_p64_d1024_pf56x512_a893k_w8_C64_B2 | 2 | 13.99 | 2.76 | 25.50 | prefill | 11.51 / 11.08 | 3.555x [3.553-3.557] | 3830 | 1.388x [1.295-1.413] | 2197 [2191-2478] | 4.292 | 1.625x [1.562-1.747] | - | 724 | 0.9999642 | 0.9999636 | 0.0819 | True |
| i8sd_kv84hs_p64_d1024_C64_B4 | 4 | 69.56 | 5.53 | 93.41 | prefill | 23.86 / 20.92 | 1.000x [1.000-1.000] | 4582 | 1.000x [1.000-1.000] | 1724 [1536-1880] | 1.683 | 1.000x [1.000-1.000] | - | 1374 | 0.9999643 | 0.9999636 | 0.0811 | True |
| t5sd_kv84hs_p64_d1024_pf56x512_a893k_w8_C64_B4 | 4 | 13.99 | 5.53 | 33.53 | decode | 14.50 / 19.54 | 2.786x [2.786-2.788] | 6913 | 1.573x [1.509-1.578] | 3495 [3461-4271] | 3.413 | 2.253x [2.028-2.272] | 1.000x [1.000-1.000] | 1422 | 0.9999643 | 0.9999636 | 0.0811 | True |
| t5sx_kv84hs_p64_d1024_pf56x512_a893k_w8_C64_B4 | 4 | 13.99 | 5.53 | 28.30 | prefill | 14.31 / 13.92 | 3.300x [3.295-3.307] | 5661 | 1.273x [1.235-1.301] | 2389 [2328-2840] | 2.333 | 1.510x [1.386-1.516] | 1.487x [1.463-1.504] | 1411 | 0.9999643 | 0.9999636 | 0.0811 | True |

Per-run decode linear ms (median of 3 rounds per run):

| run (XSEED) | i8sd B1 | t5sx B1 | i8sd B2 | t5sx B2 | i8sd B4 | t5sd B4 | t5sx B4 | load0 | load1 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1124 | 1985 | 1407 | 2197 | 1724 | 3495 | 2389 | 3.70 | 4.49 |
| 2 | 1102 | 2009 | 1254 | 2191 | 1536 | 3461 | 2328 | 4.21 | 3.98 |
| 3 | 1352 | 2364 | 1525 | 2478 | 1880 | 4271 | 2840 | 3.68 | 4.04 |

numpy 2.5.4 cpus 8

Marginal decode linear per added stream (medians, run 1 = typical): t5sx +188 ms (B 1 -> 2) and +96 ms per stream (B 2 -> 4); int8 +283 ms and +159 ms per stream. t5sx now adds a stream more cheaply than int8 does. What keeps it at 1.5x is the fixed per-step expand cost (~1.8 s of the 2.0 s at B 1), which falls per token as B grows.

## Verdict

**Viable on memory only (vs int8). t5sx is the better lockstep path for base-3 codes at B >= 2, but both speed targets are missed.**
- **Per-token decode linear vs matched int8 (target <=1.2x at B 4):** B 1 **1.766x** [1.749-1.823] (7.85 vs 4.39 ms), B 2 **1.625x** [1.562-1.747] (4.29 vs 2.75 ms), B 4 **1.510x** [1.386-1.516] (2.33 vs 1.68 ms). **Missed**, but the gap now shrinks as B grows (the gather path's gap widened, 1.30x -> 2.32x).
- **vs t5sd gather lockstep at B 4 (target >=1.5x):** **1.487x** [1.463-1.504] faster per token (2.33 vs 3.41 ms same run). **Missed by a hair.** At B 1, t5sx (7.85 ms) is slower than the 1045 t5sd B 1 gather (6.65 ms, a different run), so the expand path only pays off once it is shared across streams.
- **Speedup vs own B 1:** t5sx 1.83x at B 2, 3.36x at B 4; int8 1.60x and 2.61x.
- **Request vs matched int8:** 1.527x / 1.388x / 1.273x at B 1 / 2 / 4 (gather B 4: 1.573x).
- **Memory (target >=3.0x at B 4):** peak total t5sx **24.12 / 25.50 / 28.30 MB** vs int8 + K8V4 89.25 / 90.67 / 93.41 MB = **3.700x / 3.555x / 3.300x**. **Met.** Without per-step tables, decode is no longer the peak phase (pk_dc 9.66 / 11.08 / 13.92 MB vs prefill 10.13 / 11.51 / 14.31 MB); t5sx B 4 is 5.23 MB (1.18x) below the gather path's 33.53 MB.
- **Error:** min cos **0.9999636** at every B, min per-stream cos 0.9999636, max rel 0.0811-0.0819 (K8V4 quantization), repeats bit-identical. **Met.**
- **New gain?** Yes, over the previous ternary lockstep path (1.49x speed, 1.18x memory at B 4) and on memory vs int8 at B 4 (2.79x -> 3.30x). There is still no speed win over int8. Not pinged: both speed targets missed and the ternary-vs-int8 speed ratio is still above 1.

## Pair files this wave

No Trit Pack or Winsor pair reports and no Quant Chief item were passed to this run. The quant builders have been idle, and there are no new pair files to link. The question is the 1045 next question, and roadmap_item is reused from 1045.

## Next question

t5sx's marginal cost per stream (~96 ms per 256 steps from B 2 to B 4) is now below int8's (~159 ms), so the per-token gap should keep closing with B. Run t5sx and matched int8 lockstep at B 8 and B 16 (same DW 8, 893,440 B/worker arena, same workload; K8V4 caches grow to 11.1 / 22.1 MB). Targets: per-token decode linear <=1.2x int8 at B 8 or B 16, with peak total >=2.5x below int8 + K8V4 at the same B, min cos >=0.999. If neither B gets under 1.2x, record where the t5sx/int8 ratio levels off and retire the lockstep series.

## patch.py (rq17.py -> rq18.py)

```python
import re
s = open('/workspace/bench1045_1203/rq17.py').read()
doc = '''#!/usr/bin/env python3
"""RQ18 (bench1450_1203, derived from bench1045_1203 rq17.py; everything identical except a new lockstep decode format "t5sx"):
  - t5sx lockstep ("t5sx" + _Bn, n = 1 / 2 / 4; B 1 also runs through the lockstep path): same c5 base-3 5-trits/byte weights, same t5sd prefill,
    same DW 8 static split and 893,440 B/worker decode arena; per chunk take(LUT5F, c5 rows -> intp index aliased in the back of the f32 rows, axis 0,
    out=(r, groups, 5) f32 +-1/0 rows) ONCE, then ONE np.dot(rows (r, 5*groups), X^T zero-padded (5*groups, n), out=y[a:b] (r, n)).
    No per-step tables, no KT / SEL. Rows per chunk R = dbytes // (groups * 20).
"""
'''
s = s.replace('#!/usr/bin/env python3\n', doc, 1)
s = s.replace('WK = dict(', 'WK = dict(t5sx=["c5"], ', 1)
s = s.replace('LB = dict(', 'LB = dict(t5sx=LUT5F.nbytes, ', 1)
old = '''    else:
        Q = m["Q"]; R = RT * F // i; XT = np.ascontiguousarray(X.T)'''
new = '''    elif fmt == "t5sx":   # RQ18: expand c5 rows to f32 +-1/0 once per chunk, one sgemm with n columns
        n5 = -(-i // 5); XT = np.zeros((n5 * 5, n), np.float32); XT[:i] = X.T; c5 = m["c5"]; R = LEAN["dbytes"] // (n5 * 20); AD = LEAN["AD"]
        def job(w):
            A = AD[w]
            for a, b in sd_plan(o, DW, R)[w]:
                r = b - a; N = r * n5; key = (id(A), "X", r, n5); v = _SV.get(key)
                if v is None: o8 = (12 * N) // 8 * 8; v = _SV[key] = (A[o8:o8 + 8 * N].view(np.intp).reshape(r, n5), A[:20 * N].view(np.float32).reshape(r, n5, 5))
                ib, s3 = v
                np.copyto(ib, c5[a:b]); np.take(LUT5F, ib, axis=0, out=s3, mode="clip"); np.dot(s3.reshape(r, n5 * 5), XT, out=y[a:b])
    else:
        Q = m["Q"]; R = RT * F // i; XT = np.ascontiguousarray(X.T)'''
assert old in s; s = s.replace(old, new, 1)
old = '''    if B == 1: return request1(xs[0] if isinstance(xs, list) else xs, cfg, keep, mem)
    fmt, C = CF[cfg][:2]; assert fmt in ("t5sd", "i8sd") and "_kv84hs" in cfg'''
new = '''    fmt, C = CF[cfg][:2]
    if B == 1 and fmt != "t5sx": return request1(xs[0] if isinstance(xs, list) else xs, cfg, keep, mem)
    assert fmt in ("t5sd", "t5sx", "i8sd") and "_kv84hs" in cfg; T5 = ("t5sd", "t5sx"); pfmt = "t5sd" if fmt == "t5sx" else fmt'''
assert old in s; s = s.replace(old, new, 1)
old = '''    if fmt == "t5sd":
        _VW.clear(); P_, GP_, DB_, DW_, SP_, RD_ = CF[cfg][2:8]; nb = P_ * GP_ * 20; assert SP_'''
new = '''    if fmt in T5:
        _VW.clear(); P_, GP_, DB_, DW_, SP_, RD_ = CF[cfg][2:8]; nb = P_ * GP_ * 20; assert SP_'''
assert old in s; s = s.replace(old, new, 1)
old = '''        LEAN["KT"] = np.ascontiguousarray('''
new = '''        if fmt == "t5sd": LEAN["KT"] = np.ascontiguousarray('''
assert old in s; s = s.replace(old, new, 1)
old = '''        LEAN["SEL"] = {g_:'''
new = '''        if fmt == "t5sd": LEAN["SEL"] = {g_:'''
assert old in s; s = s.replace(old, new, 1)
s = s.replace('yp = layer84(xs[b][p0:p0 + C], fmt, lp, Cs[b], None, p0, tp)', 'yp = layer84(xs[b][p0:p0 + C], pfmt, lp, Cs[b], None, p0, tp)', 1)
old = '''    if fmt == "t5sd": LEAN["A"] = None; _VW.clear(); _SV.clear()
    if mem: tracemalloc.reset_peak()
    if fmt == "t5sd": LEAN["AD"]'''
new = '''    if fmt in T5: LEAN["A"] = None; _VW.clear(); _SV.clear()
    if mem: tracemalloc.reset_peak()
    if fmt in T5: LEAN["AD"]'''
assert old in s; s = s.replace(old, new, 1)
open('/workspace/bench1450_1203/rq18.py', 'w').write(s); print('ok', len(s))
```

## agg.py

```python
import json,statistics as st
d='/workspace/bench1450_1203/'
R=[json.load(open(f'{d}run{s}.json')) for s in (1,2,3)]
I={1:'i8sd_kv84hs_p64_d1024_C64',2:'i8sd_kv84hs_p64_d1024_C64_B2',4:'i8sd_kv84hs_p64_d1024_C64_B4'}
X={B:f't5sx_kv84hs_p64_d1024_pf56x512_a893k_w8_C64_B{B}' for B in (1,2,4)}
G4='t5sd_kv84hs_p64_d1024_pf56x512_a893k_w8_C64_B4'
def md(f): v=[f(r) for r in R]; return st.median(v),min(v),max(v)
fx=lambda t:f"{t[0]:.3f}x [{t[1]:.3f}-{t[2]:.3f}]"
N=256
print('| config | B | weights MB | KV MB | peak total MB (med) | peak phase | pk_pf / pk_dc MB | peak x vs matched int8+K8V4 (same B) | request ms med | request x matched int8 | decode lin ms med [lo-hi] | dec lin per token ms | per-token dec lin x matched int8 | per-token speedup vs t5sd-gather B4 | decode att ms med | min cos (all streams) | min per-stream cos | max rel | identical |')
print('|---|'+'---|'*18)
rows=[(1,I[1]),(1,X[1]),(2,I[2]),(2,X[2]),(4,I[4]),(4,G4),(4,X[4])]
for B,k in rows:
    m0=R[0]['mem'][k]; pk=md(lambda r:r['mem'][k]['peak_total']/1e6); pp=md(lambda r:r['mem'][k]['pk_pf']/1e6); pd=md(lambda r:r['mem'][k]['pk_dc']/1e6)
    rm=md(lambda r:r['mem'][I[B]]['peak_total']/r['mem'][k]['peak_total'])
    tt=md(lambda r:r['time'][k]['tot']['med']); rq=md(lambda r:r['time'][k]['tot']['med']/r['time'][I[B]]['tot']['med'])
    dl=md(lambda r:r['time'][k]['dc_lin']['med']); pt=md(lambda r:r['time'][k]['dc_lin']['med']/(B*N))
    dr=md(lambda r:r['time'][k]['dc_lin']['med']/r['time'][I[B]]['dc_lin']['med'])
    sg=fx(md(lambda r:r['time'][G4]['dc_lin']['med']/r['time'][k]['dc_lin']['med'])) if B==4 else '-'
    da=md(lambda r:r['time'][k]['dc_att']['med']); cs=min(r['err'][k]['cos'] for r in R); cm=min(r['err'][k]['cos_min_stream'] for r in R); rl=max(r['err'][k]['rel'] for r in R); idn=all(r['err'][k]['identical'] for r in R)
    ph='/'.join(sorted(set(r['mem'][k]['phase'] for r in R)))
    print(f"| {k} | {B} | {m0['weights']/1e6:.2f} | {m0['kv']/1e6:.2f} | {pk[0]:.2f} | {ph} | {pp[0]:.2f} / {pd[0]:.2f} | {fx(rm)} | {tt[0]:.0f} | {fx(rq)} | {dl[0]:.0f} [{dl[1]:.0f}-{dl[2]:.0f}] | {pt[0]:.3f} | {fx(dr)} | {sg} | {da[0]:.0f} | {cs:.7f} | {cm:.7f} | {rl:.4f} | {idn} |")
print()
print('Per-run decode linear ms (median of 3 rounds per run):')
print()
print('| run (XSEED) | '+' | '.join(k.split('_')[0]+(' B'+str(B)) for B,k in rows)+' | load0 | load1 |')
print('|---|'+'---|'*(len(rows)+2))
for s,r in zip((1,2,3),R):
    print(f'| {s} | '+' | '.join(f"{r['time'][k]['dc_lin']['med']:.0f}" for B,k in rows)+f" | {r['load0'][0]:.2f} | {r['load1'][0]:.2f} |")
print()
print('numpy',R[0]['numpy'],'cpus',R[0]['cpus'])
```

close: 7ca8a45ac7dd7319
