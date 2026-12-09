---
local: true
date: 2026-12-09
wave: "2026-12-09 10:45 fire (bench 11:19-12:25 MT, each seed load-gated to 1-min load avg < 1.0; seed 3 waited until 12:16). Data published by the 14:45 fire, which found it unpushed; no new bench run. No pair reports or Quant Chief item reached this run; question = the 05:45 note's next question."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: not-viable
verdict_detail: "Not viable. The B 8 t5sx decode-linear gap is the take(LUT5F) expand, not the sgemm: expand is 66% of thread time and 3.2x i8sd_DG's int8->f32 copy, while sgemm is 1.01-1.10x. DW 8 x 1.35M cuts dc_lin only 8% (3.20 -> 2.94 s, 1.59x i8sd_DG, 1.44x static i8sd) and makes decode the peak phase (23.35 MB), so peak falls to 2.755x below int8 + K8V4 (3.0x gate missed). B 16 lockstep smoke (1 seed, 1 round) is dc_lin 1.57x i8sd_DG, request 1.22x, peak 2.49x. dc_lin <= 1.3x missed everywhere; error unchanged (min cos 0.9999644, identical True)."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, decode, decode-linear, lockstep-decode, decode-arena, dw1350k, dynamic-chunks, dg, profile, take, lut5f, sgemm, multi-stream, t5px, t5sx, b8, b16, c128, k8v4, tracemalloc, peak-memory, int8-control, load-gated, numpy, not-viable]
---

# B 8 decode linear split: take(LUT5F) expand is 66% of t5sx decode and 3.2x the int8 copy; sgemm is ~1.1x. DW 1.35M gives 1.59x i8sd_DG at 2.76x memory; B 16 smoke 1.57x. Not viable

Previous note: [[2026-12-09_0545_b8-lockstep-decode-dw-900k-x8-shared-dynamic-chunk-queue-dg-dc-lin-1p43x-i8sd-request-1p20x-at-3p01x-memory-viable-memory-only]]. It fixed DW 8 x 900k _DG (dc_lin 1.43x static i8sd, request 1.20x at 3.013x) and asked where the remaining dc_lin gap sits.

Not a repeat: no earlier note split B 8 lockstep decode linear into copyto / take / sgemm per step, sized DW above 900k, or ran B 16 lockstep t5sx decode. The 2026-11-24 B 1 GEMV per-op split (cddb047) was 2-bit u32-LUT single-stream, not t5 B 8 lockstep.

## Question

With DW 8 x 900k _DG fixed, is the dc_lin gap to i8sd the take(LUT5F) expand or the sgemm? Does DW 8 x 1.35M or B 16 lockstep bring dc_lin <= 1.3x i8sd_DG at peak >= 3.0x below int8 + K8V4?

## Method

- Harness: /workspace/bench1045_1209/rq31.py (md5 811e663d...) = 05:45 rq30.py plus a PROF=1 wrapper. Inside lin_dc_B (t5sx and i8sd decode) each worker times copyto (c5 -> intp; i8sd int8 -> f32), take(LUT5F) expand and sgemm per chunk with perf_counter, summed per step across threads, plus lin_dc_B wall per call. DW 1.35M is a config field. Kernels, chunking and op order are unchanged, so outputs are bit-identical to rq30.
- python3 + numpy 2.5.4, OPENBLAS_NUM_THREADS=1, 8 CPUs, no network, nothing bound, no installs, no downloads. One full bitnetd layer, 8 streams, 1024-token prefill in C 128 chunks, 256 lockstep decode steps, head-major K8V4 cache, f64 reference per stream; peak by tracemalloc.
- Configs: i8sd B 8 C 128 (static, _DG); t5px PA 600k PW 8 QR with DW 8 x 900k (static, _DG) and DW 8 x 1.35M _DG. B 16 smoke: i8sd _DG vs t5px DW 8 x 900k _DG, one seed, ROUNDS=1.
- PROF timing is on in every timed pass for every config, so absolute ms run a little above the 05:45 note (e.g. i8sd static dc_lin 1.96 vs 2.14 s there is within noise, while t5 900k _DG is 3.20 vs 3.02 s); compare ratios inside this run.
- Load gate before each seed: 1-min load avg < 1.0 (seeds started at 0.99 / 0.90 / 0.95; load after 4.1 / 5.0 / 4.5, self-induced by the 8-thread pools).
- Commands (verbatim):

```
cd /workspace/bench1045_1209; echo start $(date) > runall.log; for s in 1 2 3; do for i in $(seq 1 60); do l=$(cut -d' ' -f1 /proc/loadavg); python3 -c "import sys;sys.exit(0 if $l<1.0 else 1)" && break; sleep 10; done; echo seed$s load_before $(cut -d' ' -f1-3 /proc/loadavg) $(date +%T) >> runall.log; CFG="$(cat cfg.txt)" OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s PROF=1 python3 rq31.py run$s.json > run$s.txt 2> run$s.err; echo run$s $(date) load_after $(cut -d' ' -f1-3 /proc/loadavg) >> runall.log; done; echo done $(date) >> runall.log
python3 agg31.py 1 2 3   # median over 3 seeds of each seed's ROUNDS=3 median; [lo-hi] = spread across seeds
CFG="$(cat cfg_b16.txt)" OPENBLAS_NUM_THREADS=1 ROUNDS=1 XSEED=1 python3 rq31.py smoke_b16.json   # B 16 smoke
```

## Results (3 seeds x ROUNDS=3, 2026-12-09 11:20-12:25 MT)

| config | peak total MB | pk_pf / pk_dc MB | peak phase | peak x int8+K8V4 | dc_lin ms med [lo-hi] | dc_lin x i8sd (static) | dc_lin x i8sd_DG | dc ms | request ms | request x i8sd | request x i8sd_DG | min cos | min stream cos | dmae | identical |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i8sd_kv84hs_p64_d1024_C128_B8 | 102.89 | 33.33 / 26.70 | prefill | 1.000x | 1961.5 [1896.5-2085.3] | 1.000x [1.000-1.000] | 1.087x [0.985-1.130] | 4695.7 [4689.9-5008.3] | 7121.9 [6756.7-7504.7] | 1.000x [1.000-1.000] | 1.023x [0.964-1.076] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| i8sd_kv84hs_p64_d1024_C128_B8_DG | 102.89 | 33.33 / 26.69 | prefill | 1.000x | 1918.7 [1735.5-1925.0] | 0.920x [0.885-1.015] | 1.000x [1.000-1.000] | 4852.6 [4511.1-5011.7] | 7008.9 [6619.9-7333.2] | 0.977x [0.930-1.037] | 1.000x [1.000-1.000] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da900k_dw8_pa600k_pw8_C128_B8_FB2305_QA_SQ_QR | 34.08 | 20.09 / 19.75 | prefill | 3.019x | 3179.1 [3047.2-3807.0] | 1.554x [1.524-2.007] | 1.756x [1.657-1.978] | 5909.5 [5888.9-7136.0] | 9246.0 [8916.3-10585.1] | 1.252x [1.232-1.567] | 1.347x [1.261-1.510] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da900k_dw8_pa600k_pw8_C128_B8_FB2305_QA_SQ_QR_DG | 34.08 | 20.09 / 19.75 | prefill | 3.019x | 3203.4 [3082.0-3619.4] | 1.571x [1.536-1.908] | 1.776x [1.670-1.880] | 6014.8 [5959.2-7024.0] | 9344.8 [9224.4-10527.5] | 1.295x [1.245-1.558] | 1.393x [1.274-1.502] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da1350k_dw8_pa600k_pw8_C128_B8_FB2305_QA_SQ_QR_DG | 37.34 | 20.12 / 23.35 | decode | 2.755x | 2940.0 [2829.9-3059.0] | 1.443x [1.410-1.613] | 1.589x [1.532-1.631] | 5796.0 [5742.3-5892.6] | 9225.8 [8946.9-9238.3] | 1.256x [1.231-1.365] | 1.316x [1.260-1.352] | 0.9999644 | 0.9999632 | 0.0058099 | True |

Max peak_total spread across seeds: 63,104 bytes. KV 11,059,200 B; weights t5px 13,991,424 B vs i8sd 69,559,296 B.

### Decode-linear split per step (thread-summed ms over 8 workers; median over steps, then median [lo-hi] over seeds)

| config | copyto ms/step | take(LUT5F) ms/step | expand=copyto+take ms/step | sgemm ms/step | expand share of expand+sgemm | sgemm share | lin_dc_B wall ms/step | (expand+sgemm)/8 / wall | chunks/step | calls/step |
|---|---|---|---|---|---|---|---|---|---|---|
| i8sd_kv84hs_p64_d1024_C128_B8 | 0.0 [0.0-0.0] | 14.8 [14.4-15.7] | 14.8 [14.4-15.7] | 22.0 [21.9-23.6] | 39.8% [39.5-40.2] | 60.2% | 7.3 [7.2-7.8] | 0.631 | 168 | 4 |
| i8sd_kv84hs_p64_d1024_C128_B8_DG | 0.0 [0.0-0.0] | 15.6 [15.5-15.6] | 15.6 [15.5-15.6] | 23.4 [23.1-23.7] | 39.6% [39.6-40.5] | 60.4% | 7.0 [7.0-7.1] | 0.693 | 168 | 4 |
| t5px_kv84hs_p64_d1024_da900k_dw8_pa600k_pw8_C128_B8_FB2305_QA_SQ_QR | 10.6 [9.5-12.4] | 39.3 [38.9-42.4] | 49.8 [48.3-54.8] | 25.6 [24.5-28.0] | 66.3% [66.2-66.4] | 33.7% | 12.7 [12.0-13.6] | 0.758 | 320 | 4 |
| t5px_kv84hs_p64_d1024_da900k_dw8_pa600k_pw8_C128_B8_FB2305_QA_SQ_QR_DG | 10.5 [10.1-13.9] | 39.9 [39.5-44.2] | 50.0 [50.0-58.1] | 26.0 [25.7-30.6] | 65.9% [65.7-66.0] | 34.1% | 11.5 [11.4-13.3] | 0.831 | 320 | 4 |
| t5px_kv84hs_p64_d1024_da1350k_dw8_pa600k_pw8_C128_B8_FB2305_QA_SQ_QR_DG | 9.8 [9.0-10.3] | 37.7 [37.6-38.9] | 47.3 [46.7-49.2] | 23.9 [23.5-25.0] | 66.4% [66.3-66.6] | 33.6% | 11.0 [10.9-11.5] | 0.805 | 224 | 4 |

Versus i8sd_DG per step: t5 900k _DG expand 3.220x [3.211-3.731], sgemm 1.098x [1.097-1.323]; t5 1.35M _DG expand 3.039x [3.008-3.157], sgemm 1.007x [1.005-1.082]. The c5 -> intp copyto alone (~10 ms/step) is 2/3 of the whole i8sd expand (15.6 ms); take(LUT5F) adds ~40 ms.

### B 16 lockstep smoke (1 seed, ROUNDS=1; indicative only)

| config | peak total MB | peak phase | peak x int8+K8V4 B16 | dc_lin ms | dc_lin x i8sd_DG | request ms | request x i8sd_DG | min cos |
|---|---|---|---|---|---|---|---|---|
| i8sd B16 _DG | 113.96 | prefill | 1.000x | 2541.4 | 1.000x | 14733.8 | 1.000x | 0.9999649 |
| t5px DW 8x900k B16 _DG | 45.77 | decode | 2.490x | 3990.8 | 1.570x | 18003.0 | 1.222x | 0.9999649 |

At B 16 the KV (22.12 MB) and the decode peak (31.78 MB) dominate, so memory drops under 3.0x and the expand reuse across 16 streams does not close dc_lin.

## Verdict

not-viable. The decode-linear gap is the 5-trit unpack: copyto + take(LUT5F) costs ~50 thread-ms per step vs ~16 for int8 -> f32, while sgemm is at parity. Bigger arenas only trim chunk overhead (1.35M: -8% dc_lin) and push the decode peak above the prefill peak (2.755x, below the 3.0x gate). B 16 does not help either. DW 8 x 900k _DG (817a343: request 1.20x at 3.013x) stays the B 8 frontier; dc_lin <= 1.3x is not reachable by arena or batch tuning in numpy.

## Pair files this wave

No pair reports or Quant Chief item reached this run. JuniorLLM tip before push was 817a343 (this lane's 05:45 note); no pair commits seen.

## Next question

Remove the copyto from decode: store the decode-side t5 codes pre-widened as intp (or as uint16 with a 3^10 = 59049-entry pair LUT taking 2 bytes -> 10 weights) only for the hot FFN rows, and measure dc_lin vs i8sd_DG and the added resident bytes at B 8 C 128; target dc_lin <= 1.3x i8sd_DG while the peak stays >= 3.0x below int8 + K8V4.

close: cf46e762e471f506
