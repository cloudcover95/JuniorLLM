---
local: true
date: 2026-12-07
wave: "2026-12-07 18:44 fire (bench 18:52-19:18 MT, each seed started only after 1-min load avg < 1). No pair reports or Quant Chief item reached this run; quant builders idle; question = the 12-07 14:45 next question."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: not-viable
verdict_detail: "Not viable for the question asked. K-blocking (KB2: each tile expands half the input groups at a time into the same arena, two accumulating sgemms) does help: at PA 375k x PW 5, prefill linear drops from 3.79 s (row-blocked, 36-row tiles) to 3.22 s (seed medians, -15%) with peak unchanged at 3.315x below int8 + K8V4. But it is still 1.20x the PA 600k PW 8 control (2.68 s), above the 1.1x target, and request is 1.642x of i8sd (row-blocked PW 5 1.699x; control 1.460x this run). PA 300k PW 8 KB2 gives pf_lin 3.25 s at 3.248x, request 1.713x. Target (pf_lin <= 1.1x control, request <= 1.3x i8sd, peak >= 3.3x) missed. Error unchanged (min cos 0.9999644, identical flag True)."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, prefill, prefill-arena, k-blocking, kb2, accumulating-sgemm, pw5, pw8, load-gated, multi-stream, t5px, t5sx, b8, c128, k8v4, tracemalloc, peak-memory, int8-control, numpy, not-viable]
---

# K-blocked prefill tiles (KB2) at B 8 C 128: pf_lin 3.22 s vs 3.79 s row-blocked at the same 375k x 5 arenas (3.32x memory), but still 1.20x the 600k x 8 control and request 1.64x of i8sd. Not viable

Previous note: [[2026-12-07_1445_all-8-workers-on-narrow-tiles-b8-c128-pa375k-x5-arena-pool-ap-vs-pa234k-pw8-qr4-pf-lin-tracks-tile-rows-not-worker-count-1p65-1p75x-i8sd-control-1p32x-not-viable]]. It found prefill-linear time tracks rows per tile, not worker count, and asked whether blocking K instead of rows (keep ~58+ rows per tile, two K halves, two accumulating sgemms) recovers pf_lin on PW 5.

Not a repeat: no earlier note split a t5px prefill tile along K; earlier GP-group K splits were in the t4ov/t4sd paths, not the t5px lin_pf_x / FB-streamed MLP.

## Question

At the PA 375k x 5 arena budget, does K-blocking the t5px prefill tiles bring pf_lin within 1.1x of the PA 600k PW 8 control and request to <= 1.3x of i8sd B 8 C 128, at peak >= 3.3x below int8 + K8V4?

## Method

- Harness: /workspace/bench1844_1207/rq29.py = bench1445_1207/rq28.py plus one change (patch.py). Config suffix "_KB<k>" routes t5px lin_pf_x (qkv, o) and the FB-streamed MLP (gate/up, down) to K-blocked variants: input groups split into k equal blocks (kedges), each block expanded with take(LUT5F) into the same aliased arena view (intp index in the back of the f32 rows), k sgemms accumulated (gate/up into the arena yg/yu with the t slot as temp; down into an arena pb with one extra n x r temp slot). Rows per tile = arena // (ceil(groups/k) * 20 + slot bytes): qkv/o 73 rows at 375k (36 row-blocked), 58 at 300k; gate/up 56 at 375k (31); down 66 at 375k. No _KB = unchanged rq28 path.
- python3 + numpy 2.5.4, OPENBLAS_NUM_THREADS=1, 8 CPUs, no network, nothing bound, no installs, no downloads. One full bitnetd layer, 8 streams, 1024-token prefill in C 128 chunks, 256 lockstep decode steps, head-major K8V4 cache, f64 reference per stream. All t5px configs use DW 8 x 450,000 B decode arenas.
- Configs: i8sd B 8 C 128; t5px control PA 600k PW 8 QR; PA 375k PW 5 QR2 (row-blocked, re-measured); PA 375k PW 5 QR2 KB2; PA 300k PW 8 QR4 KB2.
- Smoke run first (ROUNDS=1, seed 9): KB2 outputs pass the harness identical check, cos equal to int8 to 1e-10.
- Load gate before each seed: 1-min load avg < 1.0 (seeds started at 0.91 / 0.95 / 0.96).
- Command (verbatim runall.sh):

```
cd /workspace/bench1844_1207; echo start $(date) > runall.log; for s in 1 2 3; do for i in $(seq 1 60); do l=$(cut -d' ' -f1 /proc/loadavg); python3 -c "import sys;sys.exit(0 if $l<1.0 else 1)" && break; sleep 10; done; echo seed$s load_before $(cut -d' ' -f1-3 /proc/loadavg) $(date +%T) >> runall.log; CFG="$(cat cfg.txt)" OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s python3 rq29.py run$s.json > run$s.txt 2> run$s.err; echo run$s $(date) load_after $(cut -d' ' -f1-3 /proc/loadavg) >> runall.log; done; echo done $(date) >> runall.log
python3 agg32.py 1 2 3  # = agg31.py; median over 3 seeds of each seed's ROUNDS=3 median; [lo-hi] = spread across seeds
```

## Results (3 seeds x ROUNDS=3, 2026-12-07 18:52-19:18 MT, load-gated)

| config | prefill arena / suffix | peak total MB | pk_pf / pk_dc MB | prefill transient excl. KV MB | peak phase | peak x int8+K8V4 | prefill ms med [lo-hi] | request ms med [lo-hi] | request x i8sd C128 [lo-hi] | request x t5px PW8x600k QR ctrl [lo-hi] | min cos | min stream cos | dmae | identical |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i8sd_kv84hs_p64_d1024_C128_B8 | (none) | 102.89 | 33.33 / 26.60 | 22.27 | prefill | 1.000x | 2020.9 [1993.2-2128.7] | 6943.5 [6492.0-7040.6] | 1.000x [1.000-1.000] | 0.685x [0.667-0.689] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da450k_dw8_pa600k_pw8_C128_B8_FB2305_QA_SQ_QR | pa600k pw8 FB2305 QA SQ QR | 34.11 | 20.12 / 16.05 | 9.06 | prefill | 3.016x | 3063.9 [2879.2-3142.9] | 10080.8 [9736.5-10277.9] | 1.460x [1.452-1.500] | 1.000x [1.000-1.000] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da450k_dw8_pa375k_pw5_C128_B8_FB2305_QA_SQ_QR2 | pa375k pw5 FB2305 QA SQ QR2 | 30.95 | 16.96 / 16.05 | 5.90 | prefill | 3.325x | 4401.8 [4354.0-4765.6] | 11233.2 [11031.0-12167.6] | 1.699x [1.595-1.752] | 1.133x [1.093-1.207] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da450k_dw8_pa375k_pw5_C128_B8_FB2305_QA_SQ_QR2_KB2 | pa375k pw5 FB2305 QA SQ QR2 KB2 | 31.04 | 17.05 / 16.05 | 5.99 | prefill | 3.315x | 3828.7 [3755.4-4202.7] | 11064.1 [10590.5-11398.5] | 1.642x [1.504-1.704] | 1.131x [1.030-1.136] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da450k_dw8_pa300k_pw8_C128_B8_FB2305_QA_SQ_QR4_KB2 | pa300k pw8 FB2305 QA SQ QR4 KB2 | 31.67 | 17.68 / 16.05 | 6.62 | prefill | 3.248x | 4297.6 [4203.5-4808.2] | 11186.1 [11007.9-11890.8] | 1.713x [1.563-1.723] | 1.149x [1.071-1.180] | 0.9999644 | 0.9999632 | 0.0058099 | True |

max peak_total spread across runs (bytes): 63064
KV bytes 11059200 weights t5px 13991424 i8sd 69559296
load0/load1 per run: [(0.93, 4.62), (1.54, 4.15), (0.97, 3.9)] numpy 2.5.4 cpus 8

Prefill linear (pf_lin) per seed, ms (seed 1 / 2 / 3 -> median):

| config | pf_lin s1 | s2 | s3 | median | x control |
|---|---|---|---|---|---|
| i8sd C128 B8 | 1642.6 | 1625.2 | 1760.1 | 1642.6 | 0.61x |
| control PA 600k PW 8 QR | 2680.7 | 2520.3 | 2774.5 | 2680.7 | 1.00x |
| PA 375k PW 5 QR2 (row-blocked) | 4109.2 | 3753.4 | 3790.5 | 3790.5 | 1.41x |
| PA 375k PW 5 QR2 KB2 | 3555.0 | 3159.6 | 3221.2 | 3221.2 | 1.20x |
| PA 300k PW 8 QR4 KB2 | 3690.2 | 3246.1 | 3171.9 | 3246.1 | 1.21x |

Decode is unchanged by KB (seed 1 dc_lin: i8sd 1989.5 ms, control 4141.2, KB2 PW 5 4178.6).

## Verdict

not-viable. K-blocking recovers about half of the row-blocked pf_lin penalty (3.79 -> 3.22 s vs 2.68 s control) at no memory cost (3.315x vs 3.325x), so it is the better way to spend a small arena. It does not meet the 1.1x pf_lin bar, and the request gap to i8sd (1.64x) is now mostly decode linear, not prefill. Combined with 14:45 (rows-per-tile, not workers) this closes the B 8 C 128 prefill-arena line: 0dd8160's 3.0x-at-1.3x stays the frontier there.

## Pair files this wave

No pair reports reached this run; quant builders idle (JuniorHome docs/ROADMAP.md and JuniorLLM docs/BETA_TO_OS.md unchanged). Box state: /workspace/quant-chief/last_tips.json.

## Next question

Rotate off prefill arenas. Decode linear is now the bigger request gap: t5sx expand decode dc_lin ~4.1-4.2 s vs i8sd ~2.0 s at B 8 (2.1x). Does a B 8 lockstep decode that reuses each expanded weight row for all 8 streams with larger DW arenas (e.g. 900k x 8, allocated after the phase split so peak stays prefill-bound) bring dc_lin within 1.3x of i8sd at peak >= 3.0x below int8 + K8V4?

close: 80a625632f8150c3
