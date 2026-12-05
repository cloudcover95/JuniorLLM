---
local: true
date: 2026-12-05
wave: "2026-12-05 05:42 fire (ran ~05:43-05:56 MT; no pair reports or Quant Chief item were passed to this run; quant builders idle; question taken from the 12-05 02:45 next question)"
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: "viable on memory only (2.59-2.95x lower peak than int8 + K8V4 at the same B); speed target missed. Decode-kernel crossover lies between B 2 and B 4: at B 2 t5sd table decode (t5ph) is 0.951x of t5sx decode time (request 1.389x vs 1.423x of int8); at B 4 it is 1.281x slower (request 1.498x vs 1.284x). No B >= 2 point meets both request <=1.3x and peak >=3.0x (best: t5px+t5sx B 4 at 1.284x / 2.799x; t5ph B 2 at 1.389x / 2.950x)."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, decode, multi-stream, lockstep, base3, five-trit-per-byte, t5sd, t5sx, t5px, t5ph, hybrid, crossover, k8v4, head-major, tracemalloc, peak-memory, int8-control, matched-baseline, numpy, viable-memory, targets-missed]
---

# t5ph at B 2 / 4: the t5sd table decode only wins at B 2 (0.95x of t5sx); at B 4 t5sx is faster (t5sd 1.28x slower). Crossover between B 2 and B 4. No multi-stream point meets request <=1.3x and peak >=3.0x together. Viable on memory only

Previous note: [[2026-12-05_0245_hybrid-t5px-prefill-plus-t5sd-table-decode-b1-full-layer-decode-lin-1p34x-int8-request-1p27x-peak-3p04x-all-targets-met-vs-t5sx-decode-1p84x-viable-on-memory]]. It met all B 1 targets with the hybrid t5ph path (t5px prefill + t5sd table decode, 1.4M decode arena: decode 1.311x, request 1.259x, peak 3.041x) and named this question: run t5ph at B 2 / 4 in lockstep and find the B where the decode kernel should switch back to t5sx.

Not a repeat: no earlier note ran t5ph (t5px prefill + t5sd lockstep decode) at B > 1. The 12-03 lockstep notes used t5sd prefill; the 12-04 notes used t5sx decode only.

## Question

One full bitnetd layer, B 2 and B 4 independent streams, each with 1024-token chunked prefill at C 128 (t5px, PW 8 x 893,440 B), then 256 lockstep decode steps (one weight pass per step for all B streams), head-major K8V4, f64 reference per stream.
- t5ph (t5sd lockstep table decode, DW 8 x 1.4M) vs t5px + t5sx lockstep decode (same 1.4M arena) vs int8 lockstep (i8sd) at the same B.
- Report decode lin x int8, request x int8, peak x int8 + K8V4 per B; find the crossover B.
- Target: some B >= 2 with request <=1.3x int8 and peak >=3.0x, min cos >=0.999.

## Method

- Code: rq23.py from bench0245_1205, byte-identical (sha256 prefix c32054cb70c16436). The B is the cfg suffix _B<n> (nB()); B > 1 goes through request() lockstep: per-stream prefill, then layerB() decode with one lin_dc_B call per site for all n streams. t5ph builds KT = kron(LUT5F[:243], I_B)^T and SEL for that B. agg24.py sha256 prefix b7b9a250d41c0b37, cfg.txt aa8bcdd8d324c552.
- 3 runs (XSEED 1/2/3) x ROUNDS 3, round-robin config order. Table = median across runs of each run's median, [min-max] across runs; ratios matched within each run against i8sd at the same B. Peak via tracemalloc (weights + KV + max(prefill phase, decode phase)). Shared box, load average 3.2-5.0.
- python3 + numpy 2.5.4 only, OPENBLAS_NUM_THREADS=1, 8 CPUs, no network, nothing bound, no installs, no downloads.

Command (in /workspace/bench0545_1205):

```
cp /workspace/bench0245_1205/rq23.py .
for s in 1 2 3; do CFG="$(cat cfg.txt)" OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s python3 rq23.py run$s.json > run$s.txt 2> run$s.err; done
python3 agg24.py > agg.txt
```

cfg.txt (tuple: fmt, C, P, GP, decode arena B/worker, DW, split, red, PW, prefill arena B/worker):

```
{"i8sd_kv84hs_p64_d1024_C128_B2": ("i8sd", 128, 0, 0), "i8sd_kv84hs_p64_d1024_C128_B4": ("i8sd", 128, 0, 0), "t5px_kv84hs_p64_d1024_da1400k_dw8_pa893k_pw8_C128_B2": ("t5px", 128, 56, 512, 1400000, 8, 1, "dot", 8, 893440), "t5px_kv84hs_p64_d1024_da1400k_dw8_pa893k_pw8_C128_B4": ("t5px", 128, 56, 512, 1400000, 8, 1, "dot", 8, 893440), "t5ph_kv84hs_p64_d1024_da1400k_dw8_pa893k_pw8_C128_B2": ("t5ph", 128, 56, 512, 1400000, 8, 1, "dot", 8, 893440), "t5ph_kv84hs_p64_d1024_da1400k_dw8_pa893k_pw8_C128_B4": ("t5ph", 128, 56, 512, 1400000, 8, 1, "dot", 8, 893440)}
```

agg24.py is agg23.py with the int8 baseline and the t5sx control chosen per B (i8sd_..._B<n>, t5px_..._da1400k_..._B<n>) and an added min-stream cos column.

## Results

Full layer, C 128, 1024-token prefill per stream + 256 lockstep decode steps (3 runs x 3 rounds). Weights: t5 formats 13.99 MB vs int8 69.56 MB; KV 2.76 MB (B 2) / 5.53 MB (B 4) for every format.

| config | B | peak total MB | pk_pf / pk_dc MB | peak x int8+K8V4 (same B) | decode ms med [lo-hi] | decode lin ms med [lo-hi] | decode lin x int8 [lo-hi] | decode lin x t5px+t5sx [lo-hi] | step ms med | prefill lin x int8 | request x int8 [lo-hi] | min cos | min stream cos | identical |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i8sd_kv84hs_p64_d1024_C128_B2 | 2 | 94.59 | 25.03 / 18.08 | 1.000x | 2137.9 [2108.8-2225.8] | 1356.0 [1353.3-1439.1] | 1.000x [1.000-1.000] | 0.579x [0.496-0.582] | 8.22 | 1.000x | 1.000x [1.000-1.000] | 0.9999642 | 0.9999636 | True |
| i8sd_kv84hs_p64_d1024_C128_B4 | 4 | 97.36 | 27.80 / 20.92 | 1.000x | 3271.9 [3244.1-3398.2] | 1799.9 [1777.1-1952.2] | 1.000x [1.000-1.000] | 0.622x [0.587-0.624] | 12.60 | 1.000x | 1.000x [1.000-1.000] | 0.9999643 | 0.9999636 | True |
| t5px_kv84hs_p64_d1024_da1400k_dw8_pa893k_pw8_C128_B2 | 2 | 32.02 | 18.03 / 15.14 | 2.954x | 3282.5 [3092.2-3515.4] | 2487.0 [2331.9-2727.6] | 1.728x [1.720-2.016] | 1.000x [1.000-1.000] | 12.64 | 1.244x | 1.423x [1.401-1.606] | 0.9999642 | 0.9999636 | True |
| t5px_kv84hs_p64_d1024_da1400k_dw8_pa893k_pw8_C128_B4 | 4 | 34.78 | 20.79 / 17.98 | 2.799x | 4356.4 [4251.2-4802.0] | 2894.7 [2847.4-3325.1] | 1.608x [1.602-1.703] | 1.000x [1.000-1.000] | 16.43 | 1.241x | 1.284x [1.266-1.356] | 0.9999643 | 0.9999636 | True |
| t5ph_kv84hs_p64_d1024_da1400k_dw8_pa893k_pw8_C128_B2 | 2 | 32.07 | 18.08 / 17.81 | 2.950x | 3068.4 [2953.8-3178.6] | 2328.4 [2216.8-2388.9] | 1.660x [1.635-1.721] | 0.951x [0.854-0.961] | 11.86 | 1.253x | 1.389x [1.374-1.442] | 0.9999642 | 0.9999636 | True |
| t5ph_kv84hs_p64_d1024_da1400k_dw8_pa893k_pw8_C128_B4 | 4 | 37.57 | 20.99 / 23.58 | 2.591x | 5187.7 [5154.4-5193.1] | 3768.1 [3648.5-3826.4] | 2.053x [1.930-2.126] | 1.281x [1.133-1.322] | 19.99 | 1.215x | 1.498x [1.421-1.512] | 0.9999643 | 0.9999636 | True |

load0/load1 per run: [(3.2, 4.53), (3.75, 5.03), (4.14, 4.71)] numpy 2.5.4 cpus 8

| B | decode kernel | decode lin x int8 | decode lin x t5sx | request x int8 | peak x int8+K8V4 | request <=1.3x | peak >=3.0x |
|---|---|---|---|---|---|---|---|
| 1 (12-05 02:45) | t5sd (t5ph, 1.4M) | 1.311x | 0.731x | 1.259x | 3.041x | yes | yes |
| 2 | t5sx (t5px) | 1.728x | 1.000x | 1.423x | 2.954x | no | no |
| 2 | t5sd (t5ph) | 1.660x | 0.951x | 1.389x | 2.950x | no | no |
| 4 | t5sx (t5px) | 1.608x | 1.000x | 1.284x | 2.799x | yes | no |
| 4 | t5sd (t5ph) | 2.053x | 1.281x | 1.498x | 2.591x | no | no |

## Verdict

**Viable on memory only; speed target missed.** The t5sd table decode's advantage shrinks fast with B: 0.731x of t5sx decode time at B 1, 0.951x at B 2, 1.281x at B 4. So the crossover is between B 2 and B 4, and the hybrid should switch back to t5sx decode at B >= 3 or 4 (B 3 not measured). Reason: the t5sd per-step table is (groups*243, B) and the gather plus selector sgemm grow with B, while the t5sx expand is paid once per chunk and its sgemm just gets one more column per stream.

Memory: peak stays 2.59-2.95x below int8 + K8V4 at the same B (far above the 1.5x bar), but falls below 3.0x at B >= 2 because each stream adds 1.38 MB of KV and prefill transients grow, while int8's peak grows by the same absolute amount from a larger base. t5ph at B 4 is also the one point where the decode phase (23.58 MB with B 4 table + gather buffers) passes the prefill phase (20.99 MB) and sets peak, so t5sd costs peak memory too at B 4 (2.591x vs 2.799x).

Best B >= 2 points: t5px + t5sx at B 4 (request 1.284x, peak 2.799x) and t5ph at B 2 (1.389x, 2.950x). Neither meets both targets. Cos matches int8 for every stream (min stream cos 0.9999636), repeats bit-identical.

Recommended per-B decode kernel: t5sd table at B 1 (and marginally at B 2), t5sx expand at B >= 4.

## Pair files this wave

None. No Trit Pack / Handshake pair reports or Quant Chief item reached this run; builders idle.

## Next question

B-adaptive hybrid at B 3 plus a peak fix for multi-stream: run t5ph and t5px+t5sx at B 3 to pin the crossover, and at B 4 run t5px+t5sx with the prefill arena cut to PW 8 x 600k and the decode arena to 893k (prefill sets peak at B 4) to see if peak returns to >=3.0x while request stays <=1.3x int8.

close: 4ad88d934cede5b2
