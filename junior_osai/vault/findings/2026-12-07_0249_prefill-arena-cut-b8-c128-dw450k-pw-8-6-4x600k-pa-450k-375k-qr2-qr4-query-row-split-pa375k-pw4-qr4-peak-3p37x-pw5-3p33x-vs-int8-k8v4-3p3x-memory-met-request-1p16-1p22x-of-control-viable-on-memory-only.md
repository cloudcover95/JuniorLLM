---
local: true
date: 2026-12-07
wave: "2026-12-07 02:49 fire (bench 02:57-03:41 MT, 3 seeds done after that fire ended, so the 05:45 fire aggregated and pushed this note). No pair reports or Quant Chief item reached this run; quant builders idle; question = the 12-06 14:42 next question."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: viable
verdict_detail: "viable on memory only (not a speed win): with DW 8x450k decode and FB2305_QA_SQ_QR prefill at B 8 C 128, shrinking the prefill arena lowers pk_pf from 20.09 MB (PW 8x600k control) to 16.56 MB (PA 375k, PW 4, QR4), so peak falls 34.08 -> 30.55 MB = 3.368x below int8 + K8V4 (102.89 MB); PA 375k PW 5 QR2 gives 3.325x. Both clear the 3.3x memory target, but at request 1.22x / 1.16x of the in-run t5px control (1.82x / 1.74x of i8sd B 8 C 128). The <=1.3x-of-i8sd request bar is missed by every t5px config in this run, including the unchanged control (1.495x here vs 1.307x on 12-06 14:47; load avg 3.4-4.8 during the runs). Error identical to int8 (min cos 0.9999644)."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, prefill, prefill-arena, pw-sweep, pa-sweep, qr-split, query-row-blocks, multi-stream, lockstep, base3, five-trit-per-byte, t5sx, t5px, b8, c128, k8v4, head-major, tracemalloc, peak-memory, int8-control, numpy, viable-on-memory]
---

# Prefill-arena cut at B 8 C 128 (DW 8x450k): PW {8,6,4}x600k and PA {450k,375k} with QR attention split into 2/4 query-row blocks. PA 375k PW 4 QR4 peaks 30.55 MB = 3.368x below int8+K8V4 (PW 5 QR2: 3.325x); 3.3x memory target met, but only at request 1.16-1.22x of the t5px control (1.74-1.82x of i8sd). Viable on memory only

Previous note: [[2026-12-06_1442_decode-mlp-streaming-dm1385-plus-dw-893k-600k-450k-b8-c128-dw450k-cuts-decode-floor-to-16p05-mb-but-prefill-binds-peak-3p02x-fb640-3p09x-at-request-1p7x-3p3x-target-missed-not-viable]]. It found that DW 8x450k drops the decode floor to 16.05 MB, which leaves the prefill floor (pk_pf 20.12 MB, with PW 8 x 600k arenas the largest non-KV term) binding the peak at 3.016x. Its next question: with DW 8x450k, cut the prefill arena (PW {6,4}x600k, or PA 8x{450k,375k} with the QR attention scratch split by query rows so it fits) to a KV-excluded prefill transient <= 6.13 MB, i.e. peak <= 31.18 MB (>= 3.3x), at request <= 1.3x of i8sd B 8 C 128 and min cos >= 0.999.

Not a repeat: no earlier note shrank the prefill arena below 8x600k together with the 450k decode arena, and no earlier note split prefill attention by query rows.

## Question

One full bitnetd layer, B 8 independent streams (1024-token prefill in C 128 chunks, streams prefilled one at a time with FB2305_QA_SQ_QR, then 256 lockstep t5sx decode steps at DW 8x450k, head-major K8V4 cache, f64 reference per stream). How far does cutting the prefill arena (fewer prefill workers, smaller per-worker arenas, QR attention split into k query-row blocks) lower peak memory, and what does it cost in request time?

## Method

- python3 + numpy 2.5.4 only, OPENBLAS_NUM_THREADS=1, 8 CPUs, no network, nothing bound, no installs, no downloads.
- Harness /workspace/bench0249_1207/rq27.py = bench1445_1206/rq26.py (built by mk27.py) plus one change: a `_QR<k>` suffix (k >= 2) splits the QR prefill attention into k query-row blocks per kv head. Each task (h, rows r0:r1) uses qh/acc scratch of (r1-r0)*G rows, stops K/V tiles at p0 + r1 (causal), and uses the same online-softmax math. Tasks take a free prefill arena from a pool of len(LEAN["A"]) arenas, so PW < KVH works. Plain `_QR` with PW >= KVH is the unchanged rq26 path. Key code:

```python
def att_qrk(q, C, att, p0, n, fmt, k):   # (kv head, query-row block) tasks; each holds one free arena while it runs
    NA = len(LEAN["A"]) if fmt == "t5px" else W; fq = queue.Queue()
    for i_ in range(NA): fq.put(i_)
    bs = -(-n // k); tasks = [(h, r0, min(r0 + bs, n)) for r0 in range(0, n, bs) for h in range(KVH)]
    def run_(t):
        a = fq.get()
        try: att84hm_rk(q, C, att, t[0], p0, t[1], t[2], fmt, a)
        finally: fq.put(a)
    list(pool.map(run_, tasks))
```

- Sweep (cfg.txt): control PA 600k PW 8 QR (the 12-06 best prefill); PA 600k with PW 6 and PW 4 (QR); PA 450k with PW 8 and PW 6 (QR2); PA 375k with PW 8, 6 and 5 (QR2) and PW 4 (QR4). Every t5px config uses DW 8 x 450,000 B decode arenas. The int8 control is i8sd B 8 C 128.
- A 1-seed probe (probe.py, 02:55 MT) checked that QR2/QR4 vs plain QR differ only in summation order: max |diff| 4.8e-7, cos 0.9999999999999947.
- Command (verbatim runall.sh):

```
cd /workspace/bench0249_1207; echo start $(date) > runall.log; for s in 1 2 3; do CFG="$(cat cfg.txt)" OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s python3 rq27.py run$s.json > run$s.txt 2> run$s.err; echo run$s $(date) >> runall.log; done; echo done $(date) >> runall.log
python3 agg30.py 1 2 3  # median over 3 seeds of each seed's ROUNDS=3 median; [lo-hi] = spread across seeds
```

- Peak = weights + max(prefill, decode) tracemalloc transient, with KV included in the transients. Error is measured against the f64 per-stream reference.

## Results (3 seeds x ROUNDS=3, 2026-12-07 02:57-03:41 MT)

| config | prefill arena / suffix | peak total MB | pk_pf / pk_dc MB | prefill transient excl. KV MB | peak phase | peak x int8+K8V4 | prefill ms med [lo-hi] | request ms med [lo-hi] | request x i8sd C128 [lo-hi] | request x t5px PW8x600k QR ctrl [lo-hi] | min cos | min stream cos | dmae | identical |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i8sd_kv84hs_p64_d1024_C128_B8 | (none) | 102.89 | 33.33 / 26.60 | 22.27 | prefill | 1.000x | 2052.4 [1913.3-2072.5] | 6742.9 [6500.9-6916.5] | 1.000x [1.000-1.000] | 0.669x [0.656-0.698] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da450k_dw8_pa600k_pw8_C128_B8_FB2305_QA_SQ_QR | pa600k pw8 FB2305 QA SQ QR | 34.08 | 20.09 / 16.05 | 9.03 | prefill | 3.019x | 2816.2 [2759.7-2977.4] | 9912.9 [9666.2-10338.0] | 1.495x [1.434-1.525] | 1.000x [1.000-1.000] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da450k_dw8_pa600k_pw6_C128_B8_FB2305_QA_SQ_QR | pa600k pw6 FB2305 QA SQ QR | 32.84 | 18.85 / 16.05 | 7.79 | prefill | 3.133x | 3164.9 [3077.0-3171.3] | 9858.5 [9592.9-9938.8] | 1.474x [1.425-1.476] | 0.968x [0.954-1.028] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da450k_dw8_pa600k_pw4_C128_B8_FB2305_QA_SQ_QR | pa600k pw4 FB2305 QA SQ QR | 31.54 | 17.55 / 16.05 | 6.49 | prefill | 3.262x | 4028.1 [3982.4-4058.8] | 10821.6 [10796.5-10927.2] | 1.605x [1.580-1.661] | 1.089x [1.057-1.120] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da450k_dw8_pa450k_pw8_C128_B8_FB2305_QA_SQ_QR2 | pa450k pw8 FB2305 QA SQ QR2 | 32.79 | 18.80 / 16.05 | 7.74 | prefill | 3.138x | 3337.6 [3317.3-3369.6] | 10039.7 [9976.8-10382.4] | 1.540x [1.442-1.544] | 1.013x [0.965-1.074] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da450k_dw8_pa375k_pw8_C128_B8_FB2305_QA_SQ_QR2 | pa375k pw8 FB2305 QA SQ QR2 | 32.14 | 18.15 / 16.05 | 7.09 | prefill | 3.201x | 3610.5 [3574.1-4205.4] | 10533.3 [10170.1-11227.6] | 1.620x [1.470-1.665] | 1.063x [0.984-1.162] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da450k_dw8_pa450k_pw6_C128_B8_FB2305_QA_SQ_QR2 | pa450k pw6 FB2305 QA SQ QR2 | 31.86 | 17.87 / 16.05 | 6.81 | prefill | 3.229x | 3688.6 [3626.3-3766.1] | 10363.1 [10320.4-10534.2] | 1.562x [1.498-1.588] | 1.041x [1.002-1.090] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da450k_dw8_pa375k_pw4_C128_B8_FB2305_QA_SQ_QR4 | pa375k pw4 FB2305 QA SQ QR4 | 30.55 | 16.56 / 16.05 | 5.50 | prefill | 3.368x | 5517.7 [5454.0-5532.1] | 12292.3 [12137.0-12397.9] | 1.823x [1.793-1.867] | 1.224x [1.199-1.272] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da450k_dw8_pa375k_pw5_C128_B8_FB2305_QA_SQ_QR2 | pa375k pw5 FB2305 QA SQ QR2 | 30.95 | 16.96 / 16.05 | 5.90 | prefill | 3.325x | 4421.1 [4314.8-4549.6] | 11558.3 [11374.5-12010.2] | 1.736x [1.714-1.750] | 1.162x [1.147-1.196] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da450k_dw8_pa375k_pw6_C128_B8_FB2305_QA_SQ_QR2 | pa375k pw6 FB2305 QA SQ QR2 | 31.37 | 17.38 / 16.05 | 6.32 | prefill | 3.280x | 4050.1 [4029.4-4087.2] | 10753.4 [10645.5-10776.2] | 1.579x [1.558-1.654] | 1.085x [1.042-1.101] | 0.9999644 | 0.9999632 | 0.0058099 | True |

```
max peak_total spread across runs (bytes): 61848
KV bytes 11059200 weights t5px 13991424 i8sd 69559296
load0/load1 per run: [(1.88, 4.77), (4.0, 4.01), (3.42, 3.39)] numpy 2.5.4 cpus 8
```

## Verdict

**Viable on memory only. The 3.3x memory target is met, but no config meets the request bar in this run.**

1. The prefill arena is the lever. pk_pf tracks the arena bytes: 20.09 MB at PW 8x600k, then 18.85 / 17.55 MB at PW 6 / 4, and down to 16.56 MB at PA 375k PW 4 (QR4). That is now within 0.51 MB of the decode floor (pk_dc 16.05 MB). The decode-only ceiling at DW 450k is 3.425x.
2. Two points clear 3.3x: PA 375k PW 4 QR4 at 30.55 MB = **3.368x** below int8 + K8V4, request 12292 ms (1.224x of the t5px control, 1.823x of i8sd), and PA 375k PW 5 QR2 at 30.95 MB = **3.325x**, request 1.162x of control (1.736x of i8sd). The KV-excluded prefill transients are 5.50 / 5.90 MB, under the 6.13 MB target.
3. The cheapest memory step is PA 450k PW 8 QR2: 3.138x at request 1.013x of the control. Splitting query rows costs almost nothing while all 8 workers are kept. Dropping prefill workers (PW 4) is what costs prefill time: prefill takes 1.43x (PA 600k PW 4) to 1.96x (PA 375k PW 4 QR4) of the control.
4. Request bar: every t5px config, including the unchanged control, is above 1.3x of i8sd in this run. The control is at 1.495x [1.434-1.525] here, versus 1.307x on 12-06 14:47 and 1.226x on 12-06 10:42. Load average was 3.4-4.8 on 8 CPUs during the runs, so the vs-i8sd request ratios are likely inflated. The vs-control column is the fairer comparison within the run. A quiet-box rerun of the PA 375k PW 5/6 QR2 points is needed before calling 3.3x-at-1.3x met or missed.
5. Error: min cos 0.9999644, min stream cos 0.9999632, dmae 0.0058099 for every config, the same as int8. All repeats are bit-identical across rounds. Peak spread across seeds is <= 61,848 B.

## Pair files this wave

None. No Quant Chief item and no Trit Pack / Handshake pair reports reached this run; builders idle.

## Next question

On a quiet box (load avg < 1, checked before each seed), rerun i8sd B 8 C 128, the PA 600k PW 8 QR control, and PA 375k PW {5, 6} QR2 / PW 4 QR4 at DW 8x450k, with prefill pool dispatch pinned to PW threads. Does PA 375k PW 5 QR2 (3.325x) land at request <= 1.3x of i8sd? If not, overlap stream s+1 prefill-attention with stream s prefill-linear inside the same PW pool to win back the prefill time lost to fewer workers.

close: 46a98e668814e956
