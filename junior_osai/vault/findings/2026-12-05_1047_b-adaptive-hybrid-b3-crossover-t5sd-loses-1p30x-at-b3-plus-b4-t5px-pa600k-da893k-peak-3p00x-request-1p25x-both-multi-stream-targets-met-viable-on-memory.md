---
local: true
date: 2026-12-05
wave: "2026-12-05 10:47 fire (ran ~10:48-11:02 MT; no pair reports or Quant Chief item were passed to this run; quant builders idle; question taken from the 12-05 05:45 next question)"
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: "viable on memory (3.001x lower peak than int8 + K8V4 at B 4 with request 1.249x of int8); speed still slower than int8. First multi-stream point that meets both request <=1.3x and peak >=3.0x: t5px + t5sx at B 4 with prefill arena PW 8 x 600k and decode arena DW 8 x 893k. Decode-kernel crossover pinned between B 2 and B 3: at B 3 t5sd table decode (t5ph) is already 1.304x slower than t5sx (request 1.452x vs 1.198x of int8)."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, decode, multi-stream, lockstep, base3, five-trit-per-byte, t5sd, t5sx, t5px, t5ph, hybrid, crossover, b-adaptive, arena, k8v4, head-major, tracemalloc, peak-memory, int8-control, matched-baseline, numpy, viable-memory, targets-met]
---

# B-adaptive hybrid: t5sd table decode already loses at B 3 (1.30x of t5sx), so switch to t5sx at B >= 3. At B 4, cutting the t5px prefill arena to 600k and the decode arena to 893k brings peak back to 3.00x with request 1.25x of int8: both multi-stream targets met. Viable on memory

Previous note: [[2026-12-05_0545_t5ph-vs-t5px-t5sx-lockstep-b2-b4-decode-kernel-crossover-between-b2-and-b4-t5sd-wins-b2-0p95x-loses-b4-1p28x-no-b-meets-request-1p3x-and-peak-3x-viable-on-memory-only]]. It found the t5sd/t5sx decode crossover between B 2 and B 4 (t5sd 0.951x of t5sx at B 2, 1.281x at B 4) and no B >= 2 point meeting request <=1.3x and peak >=3.0x together (best: t5px + t5sx at B 4, 1.284x / 2.799x). It named this question: pin the crossover at B 3, and at B 4 shrink the prefill arena (prefill sets peak) to see if peak returns to >= 3.0x at request <= 1.3x.

Not a repeat: no earlier note ran B 3, and no earlier note ran t5px at B > 1 with a prefill arena below 893k or a decode arena below 1.4M.

## Question

One full bitnetd layer, B independent streams, each with 1024-token chunked prefill at C 128 (t5px), then 256 lockstep decode steps (one weight pass per step for all B streams), head-major K8V4, f64 reference per stream.
1. B 3: t5ph (t5sd lockstep table decode, DW 8 x 1.4M) vs t5px + t5sx (same 1.4M arena) vs int8 lockstep (i8sd). Which decode kernel wins at B 3?
2. B 4: t5px + t5sx with prefill arena PW 8 x 600,000 B (was 893,440) and decode arena DW 8 x 893,440 B (was 1.4M), vs i8sd at B 4.
- Target: some B >= 2 with request <=1.3x int8 and peak >=3.0x, min cos >=0.999.

## Method

- Code: rq23.py from bench0545_1205 (originally bench0245_1205), byte-identical (sha256 prefix c32054cb70c16436). Only the cfg changed. agg25.py (sha256 prefix ba7feb38e5a2de41) is agg24.py with the t5sx control falling back to the row itself when no 1.4M t5px config exists at that B (so the B 4 rows show 1.000x in that column). cfg.txt sha256 prefix 59f8bb9a658e6be6.
- 3 runs (XSEED 1/2/3) x ROUNDS 3, round-robin config order. Table = median across runs of each run's median, [min-max] across runs; ratios matched within each run against i8sd at the same B. Peak via tracemalloc (weights + KV + max(prefill phase, decode phase)). Shared box, load average 3.9-5.5.
- python3 + numpy 2.5.4 only, OPENBLAS_NUM_THREADS=1, 8 CPUs, no network, nothing bound, no installs, no downloads.

Command (in /workspace/bench1047_1205):

```
cp /workspace/bench0545_1205/rq23.py .
for s in 1 2 3; do CFG="$(cat cfg.txt)" OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s python3 rq23.py run$s.json > run$s.txt 2> run$s.err; done
python3 agg25.py > agg.txt
```

cfg.txt (tuple: fmt, C, P, GP, decode arena B/worker, DW, split, red, PW, prefill arena B/worker):

```
{"i8sd_kv84hs_p64_d1024_C128_B3": ("i8sd", 128, 0, 0), "i8sd_kv84hs_p64_d1024_C128_B4": ("i8sd", 128, 0, 0), "t5px_kv84hs_p64_d1024_da1400k_dw8_pa893k_pw8_C128_B3": ("t5px", 128, 56, 512, 1400000, 8, 1, "dot", 8, 893440), "t5ph_kv84hs_p64_d1024_da1400k_dw8_pa893k_pw8_C128_B3": ("t5ph", 128, 56, 512, 1400000, 8, 1, "dot", 8, 893440), "t5px_kv84hs_p64_d1024_da893k_dw8_pa600k_pw8_C128_B4": ("t5px", 128, 56, 512, 893440, 8, 1, "dot", 8, 600000)}
```

## Results

Full layer, C 128, 1024-token prefill per stream + 256 lockstep decode steps (3 runs x 3 rounds). Weights: t5 formats 13.99 MB vs int8 69.56 MB; KV 1.38 MB per stream for every format.

| config | B | peak total MB | pk_pf / pk_dc MB | peak x int8+K8V4 (same B) | decode ms med [lo-hi] | decode lin ms med [lo-hi] | decode lin x int8 [lo-hi] | decode lin x t5px+t5sx 1.4M (same B) [lo-hi] | step ms med | prefill lin x int8 | request x int8 [lo-hi] | min cos | min stream cos | identical |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i8sd_kv84hs_p64_d1024_C128_B3 | 3 | 95.97 | 26.41 / 19.50 | 1.000x | 3860.3 [3420.9-3869.5] | 2396.4 [2144.1-2521.1] | 1.000x [1.000-1.000] | 0.702x [0.611-0.773] | 14.90 | 1.000x | 1.000x [1.000-1.000] | 0.9999640 | 0.9999636 | True |
| i8sd_kv84hs_p64_d1024_C128_B4 | 4 | 97.35 | 27.79 / 20.92 | 1.000x | 3929.3 [3882.1-4007.3] | 2199.2 [2180.2-2286.9] | 1.000x [1.000-1.000] | 1.000x [1.000-1.000] | 15.33 | 1.000x | 1.000x [1.000-1.000] | 0.9999643 | 0.9999636 | True |
| t5px_kv84hs_p64_d1024_da1400k_dw8_pa893k_pw8_C128_B3 | 3 | 33.40 | 19.41 / 16.56 | 2.873x | 4742.0 [4420.3-4911.7] | 3412.8 [3261.2-3511.3] | 1.424x [1.294-1.638] | 1.000x [1.000-1.000] | 18.26 | 1.111x | 1.198x [1.130-1.417] | 0.9999640 | 0.9999636 | True |
| t5ph_kv84hs_p64_d1024_da1400k_dw8_pa893k_pw8_C128_B3 | 3 | 34.67 | 19.52 / 20.68 | 2.768x | 5715.6 [5449.0-6029.8] | 4466.9 [4252.8-4734.6] | 1.976x [1.687-2.083] | 1.304x [1.272-1.387] | 22.43 | 1.100x | 1.452x [1.331-1.586] | 0.9999640 | 0.9999636 | True |
| t5px_kv84hs_p64_d1024_da893k_dw8_pa600k_pw8_C128_B4 | 4 | 32.44 | 18.45 / 13.92 | 3.001x | 4950.2 [4885.5-5109.3] | 3269.9 [3196.1-3309.7] | 1.500x [1.398-1.505] | 1.000x [1.000-1.000] | 19.11 | 1.382x | 1.249x [1.230-1.307] | 0.9999643 | 0.9999636 | True |

load0/load1 per run: [(4.57, 4.99), (4.1, 4.3), (3.87, 5.52)] numpy 2.5.4 cpus 8

| B | decode kernel | arenas (prefill / decode per worker) | decode lin x int8 | decode lin x t5sx (same B) | request x int8 | peak x int8+K8V4 | request <=1.3x | peak >=3.0x |
|---|---|---|---|---|---|---|---|---|
| 1 (12-05 02:45) | t5sd (t5ph) | 893k / 1.4M | 1.311x | 0.731x | 1.259x | 3.041x | yes | yes |
| 2 (12-05 05:45) | t5sd (t5ph) | 893k / 1.4M | 1.660x | 0.951x | 1.389x | 2.950x | no | no |
| 3 | t5sx (t5px) | 893k / 1.4M | 1.424x | 1.000x | 1.198x | 2.873x | yes | no |
| 3 | t5sd (t5ph) | 893k / 1.4M | 1.976x | 1.304x | 1.452x | 2.768x | no | no |
| 4 (12-05 05:45) | t5sx (t5px) | 893k / 1.4M | 1.608x | 1.000x | 1.284x | 2.799x | yes | no |
| 4 | t5sx (t5px) | 600k / 893k | 1.500x | n/a (not co-run) | 1.249x | 3.001x | yes | yes |

## Verdict

**Viable on memory; speed still behind int8.** Two answers:

1. Crossover: t5sd table decode is already 1.304x [1.272-1.387] slower than t5sx at B 3, so the t5sd edge ends between B 2 (0.951x) and B 3. The B-adaptive rule is: t5sd table decode at B 1-2, t5sx expand decode at B >= 3. At B 3 t5ph also costs peak (decode phase 20.68 MB passes prefill 19.52 MB), as at B 4 last run.
2. Peak fix: at B 4, t5px + t5sx with PW 8 x 600k prefill arena and DW 8 x 893k decode arena drops peak from 34.78 to 32.44 MB (prefill phase 20.79 -> 18.45 MB, decode phase 17.98 -> 13.92 MB) = 3.001x below int8 + K8V4 (97.35 MB), with request 1.249x [1.230-1.307] of int8. This is the first B >= 2 point that meets both request <=1.3x and peak >=3.0x. The 3.0x margin is thin (3.001x), and the worst run's request is 1.307x, so treat it as at the gate, not well past it.

Cost of the smaller prefill arena: prefill lin rises to 1.382x of int8 (B 4 t5px at 893k was 1.241x last run), but the smaller decode arena gets decode lin to 1.500x of int8 (was 1.608x at 1.4M last run; not co-run, so this cross-run comparison is indicative only). Cos matches int8 for every stream (min stream cos 0.9999636), repeats bit-identical.

This is a memory win (3.0x vs int8 + K8V4, far above the 1.5x bar), not a speed win: every ternary config is still 1.2-1.5x slower per request than int8 in numpy. It does not beat the 3.66x B 1 peak already reported (a1d6644).

## Pair files this wave

None. No Trit Pack / Handshake pair reports or Quant Chief item reached this run; builders idle.

## Next question

Arena sweep at B 3 / 4 / 8 for t5px + t5sx: PW 8 x {450k, 600k, 750k} with DW 8 x {600k, 893k}, co-run with the 1.4M / 893k control at the same B, to map peak-vs-request and see whether a 3.2x peak at <=1.3x request holds as B grows to 8.

close: 57e30a16964ea17a
