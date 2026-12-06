---
local: true
date: 2026-12-06
wave: "2026-12-06 10:42 fire (written ~10:45-11:00 MT). Benchmark measured by the 2026-12-06 05:47 fire (probes 05:50-06:10 MT, 3 seeds 06:10-10:11 MT) whose run ended before it could write or push; aggregated and published here for the first time. No pair reports or Quant Chief item reached this run; quant builders idle; question = the 12-06 02:46 next question."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: viable
verdict_detail: "viable on memory: at B 8 C 128 (PW 8x600k / DW 8x893k) F-block streamed MLP + att-in-q alias + split qkv + arena-carved prefill attention (FB2305_QA_SQ_QR) peaks 3.013x below int8 + K8V4 (34.15 vs 102.89 MB) at request 1.226x of i8sd B 8 C 128 (1.146x vs matched i8sd FB1280_QA_SQ_QR); FB1280_QA_SQ_QR 3.061x at 1.284x. First B 8 point meeting peak >= 3.0x at request <= 1.3x. Not a speed win (still 1.15-1.31x slower per request than int8 in numpy). Peak is now pinned at the decode floor (19.59 MB transient incl. KV), ceiling 3.063x."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, decode, prefill, streamed-mlp, f-block, qkv-split, att-alias, multi-stream, lockstep, base3, five-trit-per-byte, t5sx, t5px, b8, k8v4, head-major, tracemalloc, peak-memory, int8-control, matched-baseline, numpy, viable-memory, target-met]
---

# F-block streamed MLP + qkv split / att alias at B 8 C 128: FB2305 peaks 3.013x below int8 + K8V4 at request 1.226x (FB1280 3.061x at 1.284x). First B 8 point meeting the 3.0x-at-1.3x target. Viable on memory

Previous note: [[2026-12-06_0246_staggered-prefill-b8-g1-g2-harness-already-prefills-one-stream-at-a-time-g2-prefill-1p21x-faster-but-peak-2p71x-to-2p21x-c64-companion-3p02x-at-request-1p46x-3x-at-1p3x-target-missed-viable-on-memory-only]]. It found the harness already prefills one stream at a time, so staggering is not a peak lever, and that C 64 reaches 3.0x only at request ~1.46x. Its next question: at B 8 C 128 PW 600k / DW 893k, stream the MLP over F-column blocks and free qkv before o, to cut the KV-excluded prefill transient from 12.92 MB to <= ~9.2 MB (needed for 3.0x), ideally <= 8.5 MB (the decode floor), at C 128 prefill speed.

Not a repeat: no earlier note changed the layer's prefill dataflow (F-block MLP streaming, qkv split, att aliasing, arena-carved attention scratch).

Provenance: the numbers below were measured on this box by the 05:47 fire (files /workspace/bench0547_1206: rq25.py, probe.py, cfg.txt, runall.sh, run{1,2,3}.json/.txt, agg28.py). That fire's run ended after the bench but before a note was written. Its raw files were left untouched; this fire re-ran agg28.py over them (/workspace/bench1042_1206/agg.txt) and wrote this note. No numbers are from memory.

## Question

One full bitnetd layer, B 8 independent streams (1024-token prefill in C 128 chunks, streams prefilled one at a time, then 256 lockstep t5sx decode steps, head-major K8V4 cache, f64 reference per stream). Does a lower-transient prefill dataflow get peak >= 3.0x below i8sd B 8 C 128 (102.89 MB) at request <= 1.3x of that control?

## Method

- python3 + numpy 2.5.4 only, OPENBLAS_NUM_THREADS=1, 8 CPUs, no network, nothing bound, no installs, no downloads.
- Harness rq25.py = rq24.py plus optional config-name suffixes on the G1 prefill path (no suffix = the unchanged rq24 path):
  - `_FB<f>`: stream the MLP over f-column blocks of F (f a multiple of 5). Per block: gate/up tile -> silu*up -> that block's down partial accumulated straight into x2. No C x F z and no full gate/up; t5px tile outputs live in the per-worker prefill arena.
  - `_QA`: attention output written into q's columns of qkv (att aliases q); o reads that strided view; qkv freed after o.
  - `_SQ`: qkv projection split. k/v rows go first and are quantized into the cache and freed, then the q rows (row views of the same weight, no copy).
  - `_QR`: prefill attention (5 kv-head tasks, same online-softmax math) keeps qh / acc / K-V tile scratch in the prefill arena, which is idle during attention.
  - i8sd gets a matched variant (FB1280_QA_SQ_QR) using its own per-thread RT x F f32 arena.
- Probes (1 seed, probe.py, tracemalloc + untraced timing) checked FB 640/1280/2305/3460 and QR alone. Variants vs the t5px control: QA_SQ_QR is array_equal; FB variants max |diff| 2.0e-6, cos 0.99999999999985 (summation order only).
- Command (verbatim runall.sh):

```
cd /workspace/bench0547_1206; echo start $(date) > runall.log; for s in 1 2 3; do CFG="$(cat cfg.txt)" OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s python3 rq25.py run$s.json > run$s.txt 2> run$s.err; echo run$s $(date) >> runall.log; done; echo done $(date) >> runall.log
python3 agg28.py   # median over 3 seeds of each seed's ROUNDS=3 median; [lo-hi] = spread across seeds
```

- Peak = weights + max(prefill, decode) tracemalloc transient (KV included in the transients). Error = f64 per-stream reference.

## Results (3 seeds x ROUNDS=3, 2026-12-06 06:10-10:11 MT)

| config | suffix | peak total MB | pk_pf / pk_dc MB | prefill transient excl. KV MB | peak x int8+K8V4 (i8sd C128) | prefill ms med [lo-hi] | prefill x i8sd [lo-hi] | decode lin x i8sd [lo-hi] | step ms med | request ms med [lo-hi] | request x i8sd C128 [lo-hi] | request x i8sd matched-stream [lo-hi] | request x t5px ctrl [lo-hi] | min cos | min stream cos | identical |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i8sd_kv84hs_p64_d1024_C128_B8 | (none) | 102.89 | 33.33 / 26.60 | 22.27 | 1.000x | 2500.5 [2461.4-2553.0] | 1.000x [1.000-1.000] | 1.000x [1.000-1.000] | 20.37 | 8008.1 [7796.1-8200.2] | 1.000x [1.000-1.000] | 0.937x [0.863-1.017] | 0.780x [0.606-0.786] | 0.9999644 | 0.9999632 | True |
| i8sd_kv84hs_p64_d1024_C128_B8_FB1280_QA_SQ_QR | FB1280 QA SQ QR | 98.97 | 29.41 / 26.60 | 18.35 | 1.040x | 3082.1 [2743.1-3690.8] | 1.252x [1.097-1.446] | 0.969x [0.921-1.010] | 20.06 | 8542.7 [7664.9-9499.1] | 1.067x [0.983-1.158] | 1.000x [1.000-1.000] | 0.772x [0.647-0.904] | 0.9999644 | 0.9999632 | True |
| t5px_kv84hs_p64_d1024_da893k_dw8_pa600k_pw8_C128_B8 | (none) | 37.97 | 23.98 / 19.59 | 12.92 | 2.710x | 3124.6 [2847.2-3346.6] | 1.250x [1.157-1.311] | 1.596x [1.547-1.871] | 26.43 | 10511.5 [9923.2-13211.5] | 1.282x [1.273-1.650] | 1.295x [1.107-1.547] | 1.000x [1.000-1.000] | 0.9999644 | 0.9999632 | True |
| t5px_kv84hs_p64_d1024_da893k_dw8_pa600k_pw8_C128_B8_FB1280 | FB1280 | 37.98 | 23.99 / 19.59 | 12.93 | 2.709x | 3750.0 [3321.4-3864.8] | 1.469x [1.328-1.570] | 1.489x [1.479-1.776] | 26.95 | 10679.2 [9766.9-11764.2] | 1.302x [1.253-1.469] | 1.274x [1.124-1.377] | 0.984x [0.890-1.016] | 0.9999644 | 0.9999632 | True |
| t5px_kv84hs_p64_d1024_da893k_dw8_pa600k_pw8_C128_B8_QA_SQ_QR | QA SQ QR | 36.69 | 22.69 / 19.59 | 11.64 | 2.805x | 3240.5 [3190.0-3970.8] | 1.296x [1.249-1.613] | 1.595x [1.517-1.604] | 26.62 | 10056.9 [10023.6-11064.8] | 1.290x [1.222-1.382] | 1.295x [1.055-1.312] | 0.954x [0.838-1.013] | 0.9999644 | 0.9999632 | True |
| t5px_kv84hs_p64_d1024_da893k_dw8_pa600k_pw8_C128_B8_FB640_QA_SQ_QR | FB640 QA SQ QR | 33.59 | 19.29 / 19.59 | 8.23 | 3.063x | 3981.2 [3822.9-4075.0] | 1.596x [1.529-1.617] | 1.479x [1.417-1.522] | 24.78 | 10447.9 [10061.3-11015.6] | 1.305x [1.291-1.343] | 1.223x [1.160-1.313] | 1.014x [0.791-1.048] | 0.9999644 | 0.9999632 | True |
| t5px_kv84hs_p64_d1024_da893k_dw8_pa600k_pw8_C128_B8_FB1280_QA_SQ_QR | FB1280 QA SQ QR | 33.61 | 19.62 / 19.59 | 8.56 | 3.061x | 3390.7 [3387.6-3742.0] | 1.378x [1.355-1.466] | 1.545x [1.366-1.721] | 25.66 | 10008.3 [9553.8-11453.3] | 1.284x [1.193-1.397] | 1.206x [1.118-1.306] | 1.009x [0.723-1.090] | 0.9999644 | 0.9999632 | True |
| t5px_kv84hs_p64_d1024_da893k_dw8_pa600k_pw8_C128_B8_FB2305_QA_SQ_QR | FB2305 QA SQ QR | 34.15 | 20.15 / 19.59 | 9.09 | 3.013x | 3372.5 [3164.2-3621.1] | 1.370x [1.265-1.418] | 1.502x [1.429-1.558] | 25.03 | 9793.8 [9560.9-10657.8] | 1.226x [1.223-1.300] | 1.146x [1.122-1.247] | 0.963x [0.741-1.014] | 0.9999644 | 0.9999632 | True |

```
max peak_total spread across runs (bytes): 65928
peak x matched i8sd stream variant: {'ctrl': 2.607, '_FB1280': 2.606, '_QA_SQ_QR': 2.698, '_FB640_QA_SQ_QR': 2.947, '_FB1280_QA_SQ_QR': 2.945, '_FB2305_QA_SQ_QR': 2.899}
dmae per config: {'i8sd_kv84hs_p64_d1024_C128_B8': 0.0058099, 'i8sd_kv84hs_p64_d1024_C128_B8_FB1280_QA_SQ_QR': 0.0058099, 't5px_kv84hs_p64_d1024_da893k_dw8_pa600k_pw8_C128_B8': 0.0058099, 't5px_kv84hs_p64_d1024_da893k_dw8_pa600k_pw8_C128_B8_FB1280': 0.0058099, 't5px_kv84hs_p64_d1024_da893k_dw8_pa600k_pw8_C128_B8_QA_SQ_QR': 0.0058099, 't5px_kv84hs_p64_d1024_da893k_dw8_pa600k_pw8_C128_B8_FB640_QA_SQ_QR': 0.0058099, 't5px_kv84hs_p64_d1024_da893k_dw8_pa600k_pw8_C128_B8_FB1280_QA_SQ_QR': 0.0058099, 't5px_kv84hs_p64_d1024_da893k_dw8_pa600k_pw8_C128_B8_FB2305_QA_SQ_QR': 0.0058099}
load0/load1 per run: [(2.65, 4.96), (4.08, 5.55), (4.46, 6.13)] numpy 2.5.4 cpus 8
```

Note: box load average was 2.6-6.1 on 8 CPUs during the runs, so the timing spreads are wide (e.g. t5px control request 9923-13212 ms). Ratios are per seed, then median. Memory is deterministic (max peak spread across seeds 65,928 B).

## Summary vs target (peak >= 3.0x below 102.89 MB, request <= 1.3x of i8sd B 8 C 128)

| config | peak MB | peak x int8+K8V4 | request x i8sd C128 [lo-hi] | 3.0x peak | <=1.3x request |
|---|---|---|---|---|---|
| t5px control (= 14:47 / 02:46 G1) | 37.97 | 2.710x | 1.282x [1.273-1.650] | no | yes (median) |
| t5px FB1280 | 37.98 | 2.709x | 1.302x | no | no |
| t5px QA_SQ_QR | 36.69 | 2.805x | 1.290x | no | yes |
| t5px FB640_QA_SQ_QR | 33.59 | 3.063x | 1.305x [1.291-1.343] | yes | no (just over) |
| t5px FB1280_QA_SQ_QR | 33.61 | 3.061x | 1.284x [1.193-1.397] | yes | yes (median) |
| **t5px FB2305_QA_SQ_QR** | **34.15** | **3.013x** | **1.226x [1.223-1.300]** | **yes** | **yes (all seeds)** |

## Verdict

**Viable on memory. The B 8 target (3.0x at <= 1.3x) is met for the first time.**

1. FB alone does nothing (37.98 MB). The MLP was never the prefill peak on its own. QA_SQ_QR alone trims 1.28 MB. Together they cut the KV-excluded prefill transient 12.92 -> 8.23-9.09 MB, under the 9.2 MB needed.
2. Best robust point: FB2305_QA_SQ_QR, 3.013x below int8 + K8V4 at request 1.226x (every seed <= 1.300x), 1.146x vs the matched i8sd variant. FB1280 gets 3.061x at a 1.284x median, but one seed hit 1.397x. FB640 reaches the 3.063x ceiling but is 1.305x.
3. The peak is now pinned by decode. For FB640/FB1280, pk_dc (19.59 MB = KV 11.06 + decode transient ~8.53) >= pk_pf, so 102.89 / (13.99 + 19.59) = 3.063x is the ceiling until the decode transient shrinks.
4. Speed: still not a speed win. Decode lin is 1.48-1.60x of int8, and request is 1.15-1.31x slower than int8.
5. Error: min cos 0.9999644, min stream cos 0.9999632, dmae 0.0058099 for every config, same as int8. All repeats are bit-identical.

## Pair files this wave

None. No Quant Chief item or Trit Pack / Handshake pair reports reached chat this wave; builders idle. No pair files to link.

## Next question

Decode now sets the B 8 peak. With the FB2305_QA_SQ_QR prefill fixed, shrink the lockstep t5sx decode transient: F-block streamed decode MLP plus decode arena DW 8 x {893k, 600k, 450k} (DW 600k gave no gain at 14:47 only because prefill was binding then). Target: peak >= 3.3x below i8sd B 8 C 128 (<= ~31.2 MB) at request <= 1.3x, min cos >= 0.999.

close: 823e736cc1e95c02
