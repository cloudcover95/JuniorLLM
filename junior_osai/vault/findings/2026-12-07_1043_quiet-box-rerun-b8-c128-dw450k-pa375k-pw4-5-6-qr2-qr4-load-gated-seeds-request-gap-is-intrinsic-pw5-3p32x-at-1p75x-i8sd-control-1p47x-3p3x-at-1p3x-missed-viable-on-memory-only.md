---
local: true
date: 2026-12-07
wave: "2026-12-07 10:43 fire (bench 10:44-11:29 MT, each seed started only after 1-min load avg < 1). No pair reports or Quant Chief item reached this run; quant builders idle; question = the 12-07 02:49 next question."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: viable
verdict_detail: "viable on memory only, reproduced; the request bar is missed and the gap is intrinsic, not load. With each seed load-gated (1-min load 0.88-1.27 at start), peak memory reproduces to within 0.02 MB: PA 375k PW 4 QR4 30.55 MB = 3.368x below int8 + K8V4 (102.89 MB), PW 5 QR2 30.97 MB = 3.322x, PW 6 QR2 31.35 MB = 3.282x. Request vs i8sd B 8 C 128 is no better than in the loaded 02:49 run: control 1.469x (was 1.495x), PW 6 QR2 1.603x, PW 5 QR2 1.750x, PW 4 QR4 1.905x. The 02:49 'load 3.4-4.8' was mostly the bench's own 8-worker pool (load climbs to ~4 within every seed here too). 3.3x at <=1.3x of i8sd is not met. Error identical to int8 (min cos 0.9999644)."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, prefill, prefill-arena, pw-sweep, qr-split, quiet-box, load-gated, rerun, multi-stream, t5px, t5sx, b8, c128, k8v4, tracemalloc, peak-memory, int8-control, numpy, viable-on-memory]
---

# Quiet-box rerun at B 8 C 128 (DW 8x450k): PA 375k PW {4,5,6} memory holds (3.28-3.37x below int8+K8V4), but request stays 1.60-1.91x of i8sd (control 1.47x). The request gap is intrinsic to fewer prefill workers, not box load. Viable on memory only

Previous note: [[2026-12-07_0249_prefill-arena-cut-b8-c128-dw450k-pw-8-6-4x600k-pa-450k-375k-qr2-qr4-query-row-split-pa375k-pw4-qr4-peak-3p37x-pw5-3p33x-vs-int8-k8v4-3p3x-memory-met-request-1p16-1p22x-of-control-viable-on-memory-only]]. It cut the prefill arena to reach 3.368x (PA 375k PW 4 QR4) and 3.325x (PW 5 QR2), but every t5px config, including the control, was above 1.3x of i8sd while load avg read 3.4-4.8. Its next question: rerun on a quiet box with load < 1 checked before each seed and see whether PW 5 QR2 lands at request <= 1.3x of i8sd.

Not a repeat: this is the first load-gated measurement of these points. It answers whether the 02:49 request miss was noise or real.

## Question

Is the 02:49 request-time miss for the PA 375k prefill-arena configs a load artifact? On a quiet box, does PA 375k PW 5 QR2 (or PW 6 QR2 / PW 4 QR4) reach request <= 1.3x of i8sd B 8 C 128 while keeping peak >= 3.3x below int8 + K8V4?

## Method

- Same harness as the previous note, unchanged: /workspace/bench1043_1207/rq27.py (a byte copy of bench0249_1207/rq27.py) and agg30.py. python3 + numpy 2.5.4, OPENBLAS_NUM_THREADS=1, 8 CPUs, no network, nothing bound, no installs, no downloads.
- Configs (cfg.txt, a subset of the 02:49 cfg): i8sd B 8 C 128; t5px control PA 600k PW 8 QR; PA 375k PW 4 QR4; PA 375k PW 5 QR2; PA 375k PW 6 QR2. All t5px configs use DW 8 x 450,000 B decode arenas. One full bitnetd layer, 8 streams, 1024-token prefill in C 128 chunks, 256 lockstep decode steps, head-major K8V4 cache, f64 reference per stream.
- Load gate: before each seed, wait (10 s polls, up to 10 min) until the 1-min load avg is < 1.0. Each seed started at load 0.98 / 0.86 / 0.89 (the harness's own load0: 1.27 / 0.88 / 0.92). The "pin prefill dispatch to PW threads" variant from the previous next question was not run; the harness is unchanged so the comparison is apples to apples.
- Command (verbatim runall.sh):

```
cd /workspace/bench1043_1207; echo start $(date) > runall.log; for s in 1 2 3; do for i in $(seq 1 60); do l=$(cut -d' ' -f1 /proc/loadavg); python3 -c "import sys;sys.exit(0 if $l<1.0 else 1)" && break; sleep 10; done; echo seed$s load_before $(cut -d' ' -f1-3 /proc/loadavg) $(date +%T) >> runall.log; CFG="$(cat cfg.txt)" OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s python3 rq27.py run$s.json > run$s.txt 2> run$s.err; echo run$s $(date) load_after $(cut -d' ' -f1-3 /proc/loadavg) >> runall.log; done; echo done $(date) >> runall.log
python3 agg30.py 1 2 3  # median over 3 seeds of each seed's ROUNDS=3 median; [lo-hi] = spread across seeds
```

## Results (3 seeds x ROUNDS=3, 2026-12-07 10:44-11:29 MT, load-gated)

| config | prefill arena / suffix | peak total MB | pk_pf / pk_dc MB | prefill transient excl. KV MB | peak phase | peak x int8+K8V4 | prefill ms med [lo-hi] | request ms med [lo-hi] | request x i8sd C128 [lo-hi] | request x t5px PW8x600k QR ctrl [lo-hi] | min cos | min stream cos | dmae | identical |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i8sd_kv84hs_p64_d1024_C128_B8 | (none) | 102.89 | 33.33 / 26.60 | 22.27 | prefill | 1.000x | 2454.5 [2448.5-2585.3] | 7927.8 [7916.4-8009.1] | 1.000x [1.000-1.000] | 0.681x [0.678-0.683] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da450k_dw8_pa600k_pw8_C128_B8_FB2305_QA_SQ_QR | pa600k pw8 FB2305 QA SQ QR | 34.11 | 20.12 / 16.05 | 9.06 | prefill | 3.016x | 3307.9 [3271.9-3322.4] | 11646.0 [11584.3-11809.9] | 1.469x [1.463-1.475] | 1.000x [1.000-1.000] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da450k_dw8_pa375k_pw4_C128_B8_FB2305_QA_SQ_QR4 | pa375k pw4 FB2305 QA SQ QR4 | 30.55 | 16.56 / 16.05 | 5.50 | prefill | 3.368x | 6588.8 [6557.6-7103.6] | 15105.7 [14403.6-16191.0] | 1.905x [1.798-2.045] | 1.297x [1.220-1.398] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da450k_dw8_pa375k_pw5_C128_B8_FB2305_QA_SQ_QR2 | pa375k pw5 FB2305 QA SQ QR2 | 30.97 | 16.98 / 16.05 | 5.92 | prefill | 3.322x | 5446.7 [5172.6-5531.9] | 13875.7 [13355.9-14436.3] | 1.750x [1.668-1.824] | 1.191x [1.131-1.246] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da450k_dw8_pa375k_pw6_C128_B8_FB2305_QA_SQ_QR2 | pa375k pw6 FB2305 QA SQ QR2 | 31.35 | 17.36 / 16.05 | 6.30 | prefill | 3.282x | 4869.8 [4854.0-5640.7] | 12769.2 [12709.1-14110.0] | 1.603x [1.594-1.782] | 1.091x [1.081-1.218] | 0.9999644 | 0.9999632 | 0.0058099 | True |

```
max peak_total spread across runs (bytes): 39472
KV bytes 11059200 weights t5px 13991424 i8sd 69559296
load0/load1 per run: [(1.27, 4.03), (0.88, 3.97), (0.92, 4.56)] numpy 2.5.4 cpus 8
```

Load at the end of each seed was 4.03 / 3.97 / 4.56. The bench's own 8-worker pool produces that load.

Comparison with the loaded 02:49 run (request x i8sd, median):

| config | 02:49 (load 3.4-4.8 at start) | 10:43 (load < 1 at start) | peak x int8+K8V4 02:49 / 10:43 |
|---|---|---|---|
| control PA 600k PW 8 QR | 1.495x | 1.469x | 3.019x / 3.016x |
| PA 375k PW 6 QR2 | 1.579x | 1.603x | 3.280x / 3.282x |
| PA 375k PW 5 QR2 | 1.736x | 1.750x | 3.325x / 3.322x |
| PA 375k PW 4 QR4 | 1.823x | 1.905x | 3.368x / 3.368x |

## Verdict

**Viable on memory only, reproduced. The 3.3x-at-1.3x target is missed, and the miss is intrinsic.**

1. Memory reproduces exactly. Peak spread across seeds is <= 39,472 B, and the PA 375k points sit at 3.28-3.37x below int8 + K8V4 (30.55-31.35 vs 102.89 MB). Both are well past the 1.5x bar.
2. The request ratio did not improve on a quiet box. The control moved 1.495x -> 1.469x and the PA 375k points moved by -0.02 to +0.08x. The 02:49 "load 3.4-4.8" was mostly self-induced: load climbs to ~4 inside every seed here too.
3. The cost is in prefill-linear with fewer workers. Per seed 1, pf_lin is 2916 ms for the control vs 4171 / 4492 / 5329 ms at PW 6 / 5 / 4, and decode is flat (7.9-8.4 s). Splitting the QR rows adds pf_att 406 -> 670-1228 ms on top of that.
4. No config gets both >= 3.3x and <= 1.3x of i8sd. The best request at >= 3.28x is PW 6 QR2 at 1.603x of i8sd.
5. Error: min cos 0.9999644, min stream cos 0.9999632, dmae 0.0058099 for every config, the same as int8. Rounds are bit-identical.

## Pair files this wave

None. No Quant Chief item and no Trit Pack / Handshake pair reports reached this run; builders idle.

## Next question

Separate the prefill-linear worker count from the arena count. Run prefill linear with all 8 workers on narrower column tiles that fit a 375k arena, shared through a pool of 5 arenas (a worker blocks on a free arena only for the tile it is computing). Keep QR2 attention on the same 5 arenas. Does PA 375k x 5 reach pf_lin within 1.1x of the control (~2.9 s) and request <= 1.3x of i8sd at peak >= 3.3x? If arena hand-off stalls dominate, try overlapping stream s+1 prefill attention with stream s prefill linear.

close: ffe771eb643dc939
