---
local: true
date: 2026-12-05
wave: "2026-12-05 02:43 fire (ran ~02:45-02:51 MT; no pair reports or Quant Chief item were passed to this run; quant builders idle; question taken from the 12-04 18:45 next question)"
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: "viable (on memory vs int8, with all three speed targets met). Hybrid t5ph = t5px chunked prefill (PW 8 x 893,440 B) + t5sd 243-entry table decode at B 1: decode linear 1.343x of int8 (vs 1.840x for t5px + t5sx decode in the same runs, 0.731x of its time), request 1.265x of int8 (was 1.573x), peak 3.041x below int8 + K8V4 (30.65 vs 93.21 MB). At a 1.4 MB decode arena: 1.311x / 1.259x at the same 3.041x peak. Targets decode lin <=1.35x, request <=1.3x, peak >=3.0x, min cos >=0.999: all met. Still slower than int8 in time; the win is memory."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, decode, base3, five-trit-per-byte, t5sd, t5sx, t5px, t5ph, hybrid, table-decode, k8v4, head-major, tracemalloc, peak-memory, int8-control, matched-baseline, numpy, viable-memory, targets-met]
---

# Hybrid t5px prefill + t5sd table decode: decode drops from 1.84x to 1.34x of int8 and the whole request from 1.57x to 1.27x, at the same ~3.04x lower peak. All targets met. Viable on memory

Previous note: [[2026-12-04_1845_t5sx-decode-arena-and-worker-sweep-b1-893k-1p4m-1p77m-2p2m-dw6-dw8-decode-lin-flat-1p77-1p85x-int8-arena-not-the-lever-dw6-worse-peak-free-to-1p77m-decode-arena-lever-retired-viable-on-memory-only]]. It retired the decode-arena lever (t5sx decode flat at ~1.8x of int8 at any arena size) and named this question: swap the decode kernel to the t5sd per-step table + gather, which the 12-03 lockstep notes measured at about 1.30x of int8 at B 1.

Not a repeat: no earlier note ran t5px prefill together with t5sd table decode in one request. The 12-03 t5sd notes used t5sd prefill (slower) and the 12-04 notes used t5sx decode.

## Question

One full bitnetd layer, B 1, 1024-token chunked prefill at C 128 (t5px, PW 8 x 893,440 B), then 256 decode steps, head-major K8V4, f64 reference.
- With t5sd table decode in place of t5sx expand decode, what are decode linear x int8, request x int8 and peak x int8 + K8V4?
- Does a larger t5sd decode arena (1.4M / 1.77M per worker) help?
- Target: decode linear <=1.35x int8, request <=1.3x int8, peak >=3.0x, min cos >=0.999.

## Method

- Code: rq23.py = bench1845_1204 rq22.py plus patch.py (sha256 prefix 46001af84263b712). The only change is a new cfg format "t5ph": setup runs as t5px (same prefill path, arenas and weights), and the decode format is set to "t5sd" (the existing layerB t5sd path with its KT table-build matrix and SEL selector built for B 1). rq23.py sha256 prefix c32054cb70c16436, agg23.py 78d10981eda05784 (unchanged), cfg.txt 301876f6c3dec087.
- Matched controls in the same runs: int8 (i8sd) and t5px + t5sx decode at 893k.
- 3 runs (XSEED 1/2/3) x ROUNDS 3, round-robin config order. Table = median across runs of each run's median, [min-max] across runs; ratios matched within each run. Peak via tracemalloc (weights + max(prefill phase, decode phase)). Shared box, load average 1.1-4.6.
- python3 + numpy 2.5.4 only, OPENBLAS_NUM_THREADS=1, 8 CPUs, no network, nothing bound, no installs, no downloads.

Command (in /workspace/bench0245_1205):

```
cp /workspace/bench1845_1204/rq22.py /workspace/bench1845_1204/agg23.py .
python3 patch.py && mv rq22.py rq23.py
for s in 1 2 3; do CFG="$(cat cfg.txt)" OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s python3 rq23.py run$s.json > run$s.txt 2> run$s.err; done
python3 agg23.py > agg.txt
```

patch.py (inline):

```
rep('    fmt, C = CF[cfg][:2]\n    LEAN["PW"]', '    fmt, C = CF[cfg][:2]\n    HY = fmt == "t5ph"; fmt = "t5px" if HY else fmt\n    LEAN["PW"]')
rep('LEAN["c5k"] = "c5s" if fmt == "t5ps" else "c5"\n    _SV.clear()', '... else "c5"\n    dfmt = "t5sd" if HY else dfmt\n    _SV.clear()')
rep('if fmt == "t5sd": LEAN["KT"]', 'if fmt == "t5sd" or HY: LEAN["KT"]'); same for LEAN["SEL"]
WK / LB dicts: add t5ph=["c5"], t5ph=LUT5F.nbytes
```

cfg.txt (tuple: fmt, C, P, GP, decode arena B/worker, DW, split, red, PW, prefill arena B/worker):

```
{"i8sd_kv84hs_p64_d1024_C128": ("i8sd", 128, 0, 0), "t5px_kv84hs_p64_d1024_da893k_dw8_pa893k_pw8_C128_B1": ("t5px", 128, 56, 512, 893440, 8, 1, "dot", 8, 893440), "t5ph_kv84hs_p64_d1024_da893k_dw8_pa893k_pw8_C128_B1": ("t5ph", 128, 56, 512, 893440, 8, 1, "dot", 8, 893440), "t5ph_kv84hs_p64_d1024_da1400k_dw8_pa893k_pw8_C128_B1": ("t5ph", 128, 56, 512, 1400000, 8, 1, "dot", 8, 893440), "t5ph_kv84hs_p64_d1024_da1787k_dw8_pa893k_pw8_C128_B1": ("t5ph", 128, 56, 512, 1786880, 8, 1, "dot", 8, 893440)}
```

## Results

Full layer, B 1, C 128, 1024-token prefill + 256 decode steps (3 runs x 3 rounds). Weights: t5 formats 13.99 MB vs int8 69.56 MB. The int8 row's arena is its per-thread f32 expand arena (8 x 1,769,472 B). The "x t5px-da893k-dw8" column is relative to the t5sx-decode control.

| config | DW | decode arena B/worker | total decode arena MB | peak total MB | pk_pf / pk_dc MB | peak x int8+K8V4 | decode ms med [lo-hi] | decode lin ms med [lo-hi] | decode lin x int8 [lo-hi] | decode lin x t5px-da893k-dw8 [lo-hi] | prefill lin x int8 | request x int8 | min cos | identical |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i8sd_kv84hs_p64_d1024_C128 | 8 | 1,769,472 | 14.16 | 93.21 | 23.65 / 16.67 | 1.000x | 1563.4 [1560.8-1744.0] | 1170.1 [1169.1-1341.5] | 1.000x [1.000-1.000] | 0.543x [0.542-0.558] | 1.000x | 1.000x | 0.9999636 | True |
| t5px_kv84hs_p64_d1024_da893k_dw8_pa893k_pw8_C128_B1 | 8 | 893,440 | 7.15 | 30.50 | 16.51 / 9.66 | 3.055x | 2552.5 [2487.8-2866.5] | 2153.1 [2096.3-2474.9] | 1.840x [1.793-1.845] | 1.000x [1.000-1.000] | 1.212x | 1.573x | 0.9999636 | True |
| t5ph_kv84hs_p64_d1024_da893k_dw8_pa893k_pw8_C128_B1 | 8 | 893,440 | 7.15 | 30.65 | 16.66 / 10.90 | 3.041x | 1988.1 [1984.1-2235.4] | 1569.8 [1565.4-1810.2] | 1.343x [1.338-1.349] | 0.731x [0.727-0.749] | 1.237x | 1.265x | 0.9999636 | True |
| t5ph_kv84hs_p64_d1024_da1400k_dw8_pa893k_pw8_C128_B1 | 8 | 1,400,000 | 11.20 | 30.65 | 16.66 / 14.96 | 3.041x | 1950.7 [1914.7-2347.9] | 1533.0 [1492.3-1926.7] | 1.311x [1.275-1.436] | 0.731x [0.693-0.779] | 1.250x | 1.259x | 0.9999636 | True |
| t5ph_kv84hs_p64_d1024_da1787k_dw8_pa893k_pw8_C128_B1 | 8 | 1,786,880 | 14.30 | 32.05 | 16.66 / 18.06 | 2.908x | 1894.4 [1875.8-2184.2] | 1495.4 [1485.3-1763.9] | 1.278x [1.270-1.315] | 0.709x [0.695-0.713] | 1.268x | 1.204x | 0.9999636 | True |

load0/load1 per run: [(1.15, 3.47), (2.93, 4.41), (3.88, 4.56)], numpy 2.5.4, cpus 8

| point | decode lin x int8 | request x int8 | peak x int8+K8V4 | decode <=1.35x | request <=1.3x | peak >=3.0x |
|---|---|---|---|---|---|---|
| t5px + t5sx, 893k (control) | 1.840x | 1.573x | 3.055x | no | no | yes |
| t5ph, 893k | 1.343x | 1.265x | 3.041x | yes | yes | yes |
| t5ph, 1.4M | 1.311x | 1.259x | 3.041x | yes | yes | yes |
| t5ph, 1.77M | 1.278x | 1.204x | 2.908x | yes | yes | no |

## Verdict

**Viable on memory, with all targets met.** Moving decode from the t5sx full-row f32 expand to the t5sd 243-entry group table + gather makes decode linear 0.731x of the t5sx time (1.840x -> 1.343x of int8) and the whole request 1.573x -> 1.265x of int8. Peak barely moves (30.65 vs 30.50 MB, 3.041x below int8 + K8V4's 93.21 MB), because peak is still set by the prefill phase (16.66 MB) and the t5sd decode phase is 10.9 MB. Same cos as int8 (0.9999636), repeats bit-identical. The best point that keeps peak >=3.0x is a 1.4 MB t5sd decode arena: 1.311x decode, 1.259x request, 3.041x peak. At 1.77 MB the decode phase (18.06 MB) passes prefill and peak drops to 2.908x.

Caveat: this is still slower than int8 in time (1.26x for the request). The ternary win is the 3.04x lower peak memory and 4.97x smaller weights, now at a much smaller time cost than with t5sx decode.

Recommended B 1 request path: t5px prefill PW 8 x 893k + t5sd table decode DW 8 x 1.4M.

## Pair files this wave

None. No Trit Pack / Handshake pair reports or Quant Chief item reached this run; builders idle.

## Next question

t5ph at B 2 / 4 multi-stream decode (t5px prefill per stream + t5sd lockstep table decode, 1.4M arena) vs t5px + t5sx lockstep and int8 at the same B. The 12-03 lockstep notes showed t5sd losing ground as B grows (1.30x / 1.56x / 2.32x of int8 at B 1/2/4) while t5sx held up better. Find the crossover B where the hybrid should switch decode kernels. Report decode lin x int8, request x int8 and peak x int8 + K8V4 per B. Target: at least one B >= 2 with request <=1.3x int8 and peak >=3.0x.

close: 15cbbe757c168af6
