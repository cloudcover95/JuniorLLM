---
local: true
date: 2026-12-09
wave: "2026-12-09 05:45 fire (bench 05:46-06:12 MT, each seed started only after 1-min load avg < 1). No pair reports or Quant Chief item reached this run; question = the 12-07 18:44 next question."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: viable
verdict_detail: "Viable on memory only; the decode-speed target was missed. At B 8 C 128 with decode arenas DW 8 x 900k and a shared dynamic chunk queue (_DG), peak is 34.15 vs 102.89 MB (3.013x below int8 + K8V4) at request 1.204x of static i8sd (1.278x of i8sd with the same _DG scheduling), the best request ratio at >= 3.0x so far (0dd8160 was 3.0x at 1.3x). Decode linear is 3.02 s vs 2.14 s i8sd (1.43x static, 1.61x vs i8sd_DG), so the dc_lin <= 1.3x target is missed. Error unchanged (min cos 0.9999644, identical flag True). Reproduces an unpushed 2026-12-08 02:40 run of the same harness (DG dc_lin 1.49x, request 1.27x, peak 3.013x)."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, decode, decode-linear, lockstep-decode, decode-arena, dw900k, dynamic-chunks, dg, multi-stream, t5px, t5sx, b8, c128, k8v4, tracemalloc, peak-memory, int8-control, load-gated, numpy, viable-memory-only]
---

# B 8 lockstep decode with 900k x 8 decode arenas and a shared dynamic chunk queue: dc_lin 1.43x i8sd (was 2.1x), request 1.20x of i8sd at 3.01x less memory. Viable on memory only

Previous note: [[2026-12-07_1844_k-blocked-tiles-kb2-b8-c128-pa375k-pw5-pf-lin-3p22-vs-3p79-s-row-blocked-control-2p68-s-request-1p64x-i8sd-3p32x-memory-not-viable]]. It closed the B 8 C 128 prefill-arena line and pointed at decode linear (t5sx dc_lin ~4.1-4.2 s vs i8sd ~2.0 s, 2.1x) as the bigger request gap.

Not a repeat: no earlier note sized the B 8 decode arenas above 450k or handed decode chunks out dynamically; earlier dynamic-claiming notes (2026-11-25) were B 1-4 single-stream tiles, not B 8 lockstep with one sgemm per expanded row block.

## Question

Does B 8 lockstep decode that reuses each expanded weight row for all 8 streams, with larger decode arenas (DW 8 x 900k, allocated after the phase split so peak stays prefill-bound) and optionally a shared dynamic chunk queue, bring dc_lin within 1.3x of i8sd at peak >= 3.0x below int8 + K8V4?

## Method

- Harness: /workspace/bench0545_1209/rq30.py, copied unchanged from /workspace/bench0240_1208 (= bench1844_1207/rq29.py plus one change). Suffix "_DG": in lin_dc_B the DW workers pull (a, b) row chunks from one shared iterator (GIL-atomic next) instead of each walking a static contiguous share; chunk sizes, arenas, kernels (copyto c5 -> intp aliased in the back of the f32 rows, take(LUT5F), one sgemm with n = B columns) and per-row op order are unchanged, so outputs are bit-identical. DW arena size is a config field (no code change). The same _DG switch applies to the i8sd path, giving a scheduling-matched int8 control.
- python3 + numpy 2.5.4, OPENBLAS_NUM_THREADS=1, 8 CPUs, no network, nothing bound, no installs, no downloads. One full bitnetd layer, 8 streams, 1024-token prefill in C 128 chunks, 256 lockstep decode steps, head-major K8V4 cache, f64 reference per stream; peak by tracemalloc.
- Configs: i8sd B 8 C 128 (static, _DG); t5px PA 600k PW 8 QR with DW 8 x 450k (control), DW 8 x 900k, DW 8 x 900k _DG.
- Load gate before each seed: 1-min load avg < 1.0 (seeds started at 0.63 / 0.97 / 0.88).
- Command (verbatim runall.sh, cfg.txt = the five configs above):

```
cd /workspace/bench0545_1209; echo start $(date) > runall.log; for s in 1 2 3; do for i in $(seq 1 60); do l=$(cut -d' ' -f1 /proc/loadavg); python3 -c "import sys;sys.exit(0 if $l<1.0 else 1)" && break; sleep 10; done; echo seed$s load_before $(cut -d' ' -f1-3 /proc/loadavg) $(date +%T) >> runall.log; CFG="$(cat cfg.txt)" OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s python3 rq30.py run$s.json > run$s.txt 2> run$s.err; echo run$s $(date) load_after $(cut -d' ' -f1-3 /proc/loadavg) >> runall.log; done; echo done $(date) >> runall.log
python3 agg33.py 1 2 3  # median over 3 seeds of each seed's ROUNDS=3 median; [lo-hi] = spread across seeds
```

## Results (3 seeds x ROUNDS=3, 2026-12-09 05:46-06:12 MT, load-gated)

| config | peak total MB | pk_pf / pk_dc MB | peak phase | peak x int8+K8V4 | dc_lin ms med [lo-hi] | dc_lin x i8sd (static) | dc_lin x i8sd_DG | dc ms | request ms | request x i8sd | request x i8sd_DG | min cos | min stream cos | dmae | identical |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i8sd_kv84hs_p64_d1024_C128_B8 | 102.89 | 33.33 / 26.60 | prefill | 1.000x | 2143.9 [2092.1-2258.1] | 1.000x [1.000-1.000] | 1.140x [1.124-1.166] | 5309.4 [5174.7-5557.9] | 7632.9 [7534.1-8228.2] | 1.000x [1.000-1.000] | 1.062x [1.027-1.062] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| i8sd_kv84hs_p64_d1024_C128_B8_DG | 102.89 | 33.33 / 26.60 | prefill | 1.000x | 1861.9 [1838.6-1980.4] | 0.877x [0.858-0.890] | 1.000x [1.000-1.000] | 5020.9 [4898.4-5401.8] | 7335.4 [7188.9-7744.4] | 0.942x [0.941-0.974] | 1.000x [1.000-1.000] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da450k_dw8_pa600k_pw8_C128_B8_FB2305_QA_SQ_QR | 34.15 | 20.15 / 16.05 | prefill | 3.013x | 4739.1 [4260.7-4760.4] | 2.108x [2.036-2.211] | 2.404x [2.288-2.578] | 8026.0 [7315.6-8243.7] | 11648.5 [10422.3-11827.1] | 1.416x [1.365-1.570] | 1.504x [1.450-1.612] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da900k_dw8_pa600k_pw8_C128_B8_FB2305_QA_SQ_QR | 34.11 | 20.12 / 19.65 | prefill | 3.016x | 3430.8 [3426.4-3454.7] | 1.611x [1.517-1.640] | 1.843x [1.730-1.879] | 6518.2 [6482.4-6800.0] | 9867.9 [9678.8-9945.8] | 1.268x [1.209-1.310] | 1.345x [1.284-1.346] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da900k_dw8_pa600k_pw8_C128_B8_FB2305_QA_SQ_QR_DG | 34.15 | 20.15 / 19.65 | prefill | 3.013x | 3022.7 [2989.8-3143.0] | 1.429x [1.339-1.466] | 1.606x [1.526-1.709] | 6043.3 [6019.9-6405.9] | 9238.4 [9190.2-9621.1] | 1.204x [1.123-1.277] | 1.278x [1.193-1.312] | 0.9999644 | 0.9999632 | 0.0058099 | True |

max peak_total spread across runs: 62,344 bytes. KV 11,059,200 B; weights t5px 13,991,424 B vs i8sd 69,559,296 B. Load before/after per seed: 0.80/5.46, 0.98/3.29, 0.98/3.98.

Decode linear per seed, ms (seed 1 / 2 / 3 -> median):

| config | s1 | s2 | s3 | median | x i8sd static |
|---|---|---|---|---|---|
| i8sd static | 2143.9 | 2092.1 | 2258.1 | 2143.9 | 1.00x |
| i8sd _DG | 1838.6 | 1861.9 | 1980.4 | 1861.9 | 0.88x |
| t5px DW 8x450k (control) | 4739.1 | 4260.7 | 4760.4 | 4739.1 | 2.11x |
| t5px DW 8x900k | 3454.7 | 3430.8 | 3426.4 | 3430.8 | 1.61x |
| t5px DW 8x900k _DG | 3143.0 | 2989.8 | 3022.7 | 3022.7 | 1.43x |

Reproduction: the same harness and configs run 2026-12-08 02:51-03:15 MT (/workspace/bench0240_1208, not pushed) gave DW 900k _DG dc_lin 2745 ms = 1.490x i8sd, request 1.267x, peak 3.013x; DW 900k static 1.684x / 1.334x.

## Verdict

viable (memory only). Doubling the decode arenas cuts t5px decode linear by 28% (4.74 -> 3.43 s) with peak unchanged (decode peak 19.65 MB stays under the 20.15 MB prefill peak), and dynamic chunk claiming takes another 12% (3.02 s). Request is now 1.20x of static i8sd at 3.01x less memory with identical error, which beats the earlier 3.0x-at-1.3x frontier. Decode linear is still 1.43x i8sd (1.61x when i8sd also uses dynamic chunks), so ternary is not a speed win; the 1.3x dc_lin target is missed.

## Pair files this wave

No pair reports or Quant Chief item reached this run; JuniorLLM tip before push was e7d4e99 (this lane's 12-07 18:44 note), no pair commits seen.

## Next question

With DW 8 x 900k _DG fixed, is the remaining dc_lin gap the take(LUT5F) expand or the sgemm? Split dc_lin into expand vs sgemm time per step, then try DW 8 x 1.35M (decode peak still <= prefill peak) and B 16 lockstep (each expanded row reused by 16 streams) for dc_lin <= 1.3x i8sd_DG at peak >= 3.0x.

close: 1965d9aff3214e69
