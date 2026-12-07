---
local: true
date: 2026-12-07
wave: "2026-12-07 14:45 fire (bench 14:47-15:19 MT, each seed started only after 1-min load avg < 1). No pair reports or Quant Chief item reached this run; quant builders idle; question = the 12-07 10:43 next question."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: not-viable
verdict_detail: "Not viable for the question asked. Using all 8 workers does not recover prefill-linear time at a ~1.9 MB arena budget. PA 375k x 5 arenas with 8 workers pulling tiles dynamically (_AP) gives pf_lin 5.19 s (seed med) vs 4.55 s for the static PW 5 pool and 2.83 s for the control; 8 workers on narrower 234k tiles (PW 8 QR4) give 4.94 s. Request is 1.708x (AP) and 1.753x (PA 234k PW 8) of i8sd vs 1.646x for PW 5 QR2 and 1.323x for the control. Peak memory is unchanged at 3.31-3.32x below int8 + K8V4, which is not new. Target (pf_lin <= 1.1x control and request <= 1.3x i8sd at >= 3.3x) missed. Error identical to int8 (min cos 0.9999644)."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, prefill, prefill-arena, arena-pool, dynamic-tiles, narrow-tiles, pw8, qr4, load-gated, multi-stream, t5px, t5sx, b8, c128, k8v4, tracemalloc, peak-memory, int8-control, numpy, not-viable]
---

# All 8 workers on narrow tiles at B 8 C 128: an arena pool (PA 375k x 5, dynamic tiles) and PA 234k x 8 (QR4) both keep 3.31-3.32x memory but leave prefill linear at 4.9-5.2 s (control 2.8 s). Prefill-linear time follows rows per tile, not worker count. Not viable

Previous note: [[2026-12-07_1043_quiet-box-rerun-b8-c128-dw450k-pa375k-pw4-5-6-qr2-qr4-load-gated-seeds-request-gap-is-intrinsic-pw5-3p32x-at-1p75x-i8sd-control-1p47x-3p3x-at-1p3x-missed-viable-on-memory-only]]. It showed on a quiet box that PA 375k PW 4/5/6 holds 3.28-3.37x below int8 + K8V4 but request stays 1.60-1.91x of i8sd, and blamed fewer prefill workers. Its next question: decouple prefill-linear workers from arena count by running all 8 workers on narrow tiles over a pool of 5 arenas.

Not a repeat: no earlier note ran prefill linear on more workers than arenas, and no earlier note ran PW 8 on a 234k arena.

## Question

At the PA 375k x 5 arena budget (~1.9 MB of prefill arenas), does putting all 8 workers on prefill linear bring pf_lin within 1.1x of the control (~2.9 s) and request to <= 1.3x of i8sd B 8 C 128, at peak >= 3.3x below int8 + K8V4? Tested two ways: (a) "_AP": 8 workers on the main pool take 36-row tiles dynamically, and each holds one of 5 free 375k arenas while it computes; (b) the same total arena bytes split 8 ways (PA 234k PW 8, 22-row tiles; QR4 so the attention scratch fits 234k).

## Method

- Harness: /workspace/bench1445_1207/rq28.py = bench1043_1207/rq27.py plus one change. When the config name has "_AP", run_w2 sends every prefill-linear tile to the main 8-thread pool, and each tile takes a free arena index from a queue of len(LEAN["A"]) arenas, giving it back when the tile is done. Without "_AP", the code path is the same as rq27. Patch: patch.py; configs: mkcfg.py -> cfg.txt.
- python3 + numpy 2.5.4, OPENBLAS_NUM_THREADS=1, 8 CPUs, no network, nothing bound, no installs, no downloads. One full bitnetd layer, 8 streams, 1024-token prefill in C 128 chunks, 256 lockstep decode steps, head-major K8V4 cache, f64 reference per stream. All t5px configs use DW 8 x 450,000 B decode arenas.
- Configs: i8sd B 8 C 128; t5px control PA 600k PW 8 QR; PA 375k PW 5 QR2 (rq27 path, re-measured); PA 375k PW 5 QR2 _AP (5 arenas, 8 workers); PA 234k PW 8 QR4.
- Load gate before each seed: the 1-min load avg must be < 1.0. Seeds started at 0.95 / 0.92 / 0.93 (harness load0 1.12 / 1.02 / 0.95).
- Command (verbatim runall.sh):

```
cd /workspace/bench1445_1207; echo start $(date) > runall.log; for s in 1 2 3; do for i in $(seq 1 60); do l=$(cut -d' ' -f1 /proc/loadavg); python3 -c "import sys;sys.exit(0 if $l<1.0 else 1)" && break; sleep 10; done; echo seed$s load_before $(cut -d' ' -f1-3 /proc/loadavg) $(date +%T) >> runall.log; CFG="$(cat cfg.txt)" OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s python3 rq28.py run$s.json > run$s.txt 2> run$s.err; echo run$s $(date) load_after $(cut -d' ' -f1-3 /proc/loadavg) >> runall.log; done; echo done $(date) >> runall.log
python3 agg31.py 1 2 3  # = agg30.py; median over 3 seeds of each seed's ROUNDS=3 median; [lo-hi] = spread across seeds
```

## Results (3 seeds x ROUNDS=3, 2026-12-07 14:47-15:19 MT, load-gated)

| config | prefill arena / suffix | peak total MB | pk_pf / pk_dc MB | prefill transient excl. KV MB | peak phase | peak x int8+K8V4 | prefill ms med [lo-hi] | request ms med [lo-hi] | request x i8sd C128 [lo-hi] | request x t5px PW8x600k QR ctrl [lo-hi] | min cos | min stream cos | dmae | identical |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i8sd_kv84hs_p64_d1024_C128_B8 | (none) | 102.89 | 33.33 / 26.60 | 22.27 | prefill | 1.000x | 2509.2 [2399.4-2591.4] | 8331.4 [7672.7-8585.1] | 1.000x [1.000-1.000] | 0.756x [0.693-0.767] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da450k_dw8_pa600k_pw8_C128_B8_FB2305_QA_SQ_QR | pa600k pw8 FB2305 QA SQ QR | 34.11 | 20.12 / 16.05 | 9.06 | prefill | 3.016x | 3220.3 [3121.8-3438.2] | 11065.8 [10858.3-11355.3] | 1.323x [1.303-1.442] | 1.000x [1.000-1.000] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da450k_dw8_pa375k_pw5_C128_B8_FB2305_QA_SQ_QR2 | pa375k pw5 FB2305 QA SQ QR2 | 30.97 | 16.98 / 16.05 | 5.92 | prefill | 3.322x | 5248.5 [5188.9-5360.2] | 13786.5 [12626.4-13940.3] | 1.646x [1.606-1.673] | 1.214x [1.141-1.284] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da450k_dw8_pa375k_pw5_C128_B8_FB2305_QA_SQ_QR2_AP | pa375k pw5 FB2305 QA SQ QR2 AP | 31.08 | 17.09 / 16.05 | 6.03 | prefill | 3.310x | 5862.8 [5683.3-6049.9] | 14192.1 [13652.1-14664.2] | 1.708x [1.703-1.779] | 1.291x [1.234-1.307] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da450k_dw8_pa234k_pw8_C128_B8_FB2305_QA_SQ_QR4 | pa234k pw8 FB2305 QA SQ QR4 | 30.96 | 16.97 / 16.05 | 5.91 | prefill | 3.324x | 6206.9 [5670.1-6286.4] | 14391.1 [13447.0-14650.3] | 1.753x [1.676-1.758] | 1.267x [1.215-1.349] | 0.9999644 | 0.9999632 | 0.0058099 | True |

max peak_total spread across runs (bytes): 93784
KV bytes 11059200 weights t5px 13991424 i8sd 69559296
load0/load1 per run: [(1.12, 4.13), (1.02, 3.88), (0.95, 3.91)] numpy 2.5.4 cpus 8

Per-seed medians in ms (pf_lin / pf_att / decode):

| config | rows per tile (qkv) | seed 1 | seed 2 | seed 3 |
|---|---|---|---|---|
| i8sd | 64 | 1970 / 418 / 5273 | 2147 / 444 / 5974 | 2064 / 445 / 6008 |
| control PA 600k PW 8 QR | 58 | 2826 / 397 / 7760 | 3014 / 424 / 7990 | 2732 / 389 / 7737 |
| PA 375k PW 5 QR2 | 36 | 4550 / 698 / 7754 | 4661 / 698 / 8531 | 4489 / 699 / 8735 |
| PA 375k x5 QR2 _AP (8 workers) | 36 | 5024 / 659 / 7969 | 5373 / 678 / 8614 | 5189 / 673 / 8276 |
| PA 234k PW 8 QR4 | 22 | 4481 / 1189 / 7651 | 5018 / 1268 / 8105 | 4937 / 1269 / 8443 |

## Verdict

**Not viable. The 3.3x-at-1.3x target is missed again, and more workers is not the fix.**

1. With _AP, 8 workers share 5 arenas, so at most 5 tiles are in flight. The other 3 workers only add queue hand-off, and pf_lin gets worse: 5.19 s vs 4.55 s for the static PW 5 pool (+14%). Request is 1.708x of i8sd vs 1.646x.
2. PA 234k PW 8 runs 8 tiles in flight, but each tile is 22 rows instead of 36, and pf_lin stays at 4.94 s (1.75x the control). QR4 attention also costs about 1.2 s more in pf_att vs 0.70 s for QR2. Request is 1.753x of i8sd.
3. So pf_lin follows the rows held per tile, not the number of workers: about 58 rows -> 2.8 s, 36 rows x 5 -> 4.5 s, 22 rows x 8 -> 4.9 s. Total rows in flight are 464 / 180 / 176. Each tile's 128 x 2560 @ 2560 x R sgemm plus the LUT expand is too narrow to use the cores well.
4. Memory is unchanged: 30.96-31.08 MB = 3.31-3.32x below int8 + K8V4 (102.89 MB). That repeats the earlier point, so it is not a new memory win. Peak spread across seeds is <= 93,784 B.
5. Error: min cos 0.9999644, min stream cos 0.9999632, dmae 0.0058099 for every config, the same as int8. Rounds are bit-identical.
6. In this run the control's request ratio was 1.323x (1.47x at 10:43). i8sd was slower in seeds 2 and 3 (decode 6.0 s vs 5.3 s), so the ratios move by ~0.1x across runs. The ranking does not change.

## Pair files this wave

None. No Quant Chief item and no Trit Pack / Handshake pair reports reached this run; builders idle. JuniorLLM tip before this push was b93c617 (this lane, 10:43), and no other bot touched findings/ in the last 6 h.

## Next question

Keep about 58 output rows per tile, but cut arena bytes by blocking K instead of rows. Split each 375k tile into two K halves (58 rows x 1280 cols f32 + intp index ~ 300-370k), and run two accumulating sgemms per tile on PW 5. Does pf_lin come back within 1.1x of the control at peak >= 3.3x, with request <= 1.3x of i8sd? If K-blocking costs as much as the narrow rows, then the 3.0x-at-1.3x point (0dd8160) is the practical frontier for B 8 C 128.

close: cf74f943d4e74087
