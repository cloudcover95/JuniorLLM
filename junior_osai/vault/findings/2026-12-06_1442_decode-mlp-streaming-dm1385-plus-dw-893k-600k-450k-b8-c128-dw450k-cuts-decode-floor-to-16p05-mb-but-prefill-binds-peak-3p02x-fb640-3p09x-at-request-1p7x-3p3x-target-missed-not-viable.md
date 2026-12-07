---
local: true
date: 2026-12-06
wave: "2026-12-06 14:42 fire (bench 14:47-18:12 MT; seed 3 finished after that fire ended, so the 18:42 fire aggregated all 3 seeds and pushed this note). No pair reports or Quant Chief item reached this run; quant builders idle; question = the 12-06 10:42 next question."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: not-viable
verdict_detail: "not viable: at B 8 C 128 (PW 8x600k, FB2305_QA_SQ_QR prefill) the F-block streamed decode MLP (DM1385) saves no peak bytes (pk_dc 19.59 -> 19.60 MB at DW 893k) and slows decode lin 1.57x -> 2.12x of int8. The DW sweep does lower the decode floor (pk_dc 19.60 / 17.26 / 16.05 MB at DW 8x893k / 600k / 450k), but the prefill floor (pk_pf 20.12 MB) then binds, so peak stays 34.11 MB = 3.016x below int8 + K8V4 (102.89 MB) for every DW. The best memory point, DW 450k + FB640 prefill, reaches 33.28 MB = 3.091x at request 1.702x [1.567-1.880] of i8sd B 8 C 128. The 3.3x target (<= 31.18 MB) is missed. A decode-only ceiling at DW 450k would be 3.425x, but only if prefill drops to <= 16.05 MB. Not a speed win either."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, decode, streamed-mlp, f-block, decode-arena, dw-sweep, multi-stream, lockstep, base3, five-trit-per-byte, t5sx, t5px, b8, k8v4, head-major, tracemalloc, peak-memory, int8-control, matched-baseline, numpy, not-viable, prefill-floor]
---

# Decode-MLP streaming (DM1385) + DW 8x{893k, 600k, 450k} at B 8 C 128: DM saves 0 bytes; DW 450k cuts the decode floor to 16.05 MB, but the prefill floor (20.12 MB) binds. Peak stays 3.016x (FB640: 3.091x at request 1.70x). 3.3x target missed. Not viable

Previous note: [[2026-12-06_1042_f-block-streamed-mlp-qa-sq-qr-b8-c128-pa600k-fb2305-peak-3p01x-at-request-1p23x-fb1280-3p06x-at-1p28x-3x-at-1p3x-target-met-viable-on-memory]]. It met the B 8 3.0x-at-1.3x target with FB2305_QA_SQ_QR (3.013x at 1.226x) and found the decode floor (pk_dc 19.59 MB incl. KV) pinning the peak for FB640/FB1280 (ceiling 3.063x). Its next question: with that prefill fixed, add an F-block streamed decode MLP and sweep the decode arena DW 8x{893k, 600k, 450k}. Target: peak >= 3.3x below i8sd B 8 C 128 (<= ~31.2 MB) at request <= 1.3x, min cos >= 0.999.

Not a repeat: no earlier note changed the lockstep decode MLP dataflow, and no earlier note swept DW with the 10:42 lowered prefill. (At 14:47 on 12-05 DW 600k showed no gain only because prefill was binding.)

## Question

One full bitnetd layer, B 8 independent streams (1024-token prefill in C 128 chunks, streams prefilled one at a time with FB2305_QA_SQ_QR, then 256 lockstep t5sx decode steps, head-major K8V4 cache, f64 reference per stream). Does streaming the decode MLP over F blocks, together with a smaller decode arena, get peak >= 3.3x below int8 + K8V4 (102.89 MB) at request <= 1.3x of i8sd B 8 C 128?

## Method

- python3 + numpy 2.5.4 only, OPENBLAS_NUM_THREADS=1, 8 CPUs, no network, nothing bound, no installs, no downloads.
- Harness /workspace/bench1445_1206/rq26.py = bench0547_1206/rq25.py plus one optional config-name suffix `_DM<f>` (no suffix = the unchanged rq25 decode path). Key changed code (layerB tail + new function):

```python
    x2 = lin_dc_B(fmt, M["o"], att); del att; x2 += X; h = rms_ip(x2)
    if DMB["fb"]: mlp_stream_dc(fmt, h, x2, DMB["fb"]); del h; tm["lin"] += pc() - t0; return x2   # RQ26 "_DM<f>"
    ...
def dm_views(fb):   # row views of gate/up and column views of down per F block (views only, built once per fb, no weight copies)
    ...  gt = dict(o=wd, i=D, Q=m["Q"][f0:f1], c5=m["c5"][f0:f1], g=m["g"][f0:f1]); up = (same, rows F+f0:F+f1)
         dn = dict(o=D, i=wd, Q=md["Q"][:, f0:f1], c5=md["c5"][:, g0:g1], g=md["g"])        # g0 = f0//5, g1 = ceil(f1/5)
def mlp_stream_dc(fmt, h, x2, fb):   # lockstep decode MLP over f-column blocks of F
    for gt, up, dn in dm_views(fb):
        yg = lin_dc_B(fmt, gt, h); yu = lin_dc_B(fmt, up, h); z = silu_mul(yg, yu); del yu
        lin_dc_B(fmt, dn, z, acc=x2); del z, yg
```

  DM1385 means 5 blocks (4 x 1385 + 1372 columns of F 6912), with no (B, 2F) gu buffer, no transposed copy and no (B, F) z. The t5sx block kernels reuse the same per-worker decode arena (DW x da bytes). i8sd gets the same DM1385 on its matched variant (FB1280_QA_SQ_QR_DM1385), which uses its own per-thread RT x F f32 arena.
- DW sweep: decode arena per worker da = 893,440 / 600,000 / 450,000 B (DW 8), with PW 8 x 600k prefill arena for every config. A probe (1 seed, probe.py, 14:44 MT) checked DM1385 vs no DM: max |diff| 1.9e-6, cos 0.99999999999996 for both t5px and i8sd (summation order only).
- Command (verbatim runall.sh):

```
cd /workspace/bench1445_1206; echo start $(date) > runall.log; for s in 1 2 3; do CFG="$(cat cfg.txt)" OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s python3 rq26.py run$s.json > run$s.txt 2> run$s.err; echo run$s $(date) >> runall.log; done; echo done $(date) >> runall.log
python3 agg29.py 1 2 3  # median over 3 seeds of each seed's ROUNDS=3 median; [lo-hi] = spread across seeds
```

- Peak = weights + max(prefill, decode) tracemalloc transient, with KV included in the transients. Error is measured against the f64 per-stream reference. KV = 11,059,200 B; weights are 13,991,424 B (t5px) and 69,559,296 B (i8sd).

## Results (3 seeds x ROUNDS=3, 2026-12-06 14:47-18:12 MT)

| config | DW arena / suffix | peak total MB | pk_pf / pk_dc MB | decode transient excl. KV MB | peak phase | peak x int8+K8V4 (i8sd C128) | peak x matched i8sd (FB1280 QA SQ QR DM1385) | decode lin x i8sd [lo-hi] | step ms med | request ms med [lo-hi] | request x i8sd C128 [lo-hi] | request x matched i8sd [lo-hi] | request x t5px 10:42 best [lo-hi] | min cos | min stream cos | dmae | identical |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i8sd_kv84hs_p64_d1024_C128_B8 | (none) | 102.89 | 33.33 / 26.60 | 15.54 | prefill | 1.000x | 0.962x | 1.000x [1.000-1.000] | 20.25 | 8243.0 [7436.7-8361.8] | 1.000x [1.000-1.000] | 0.786x [0.687-0.942] | 0.765x [0.741-0.889] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| i8sd_kv84hs_p64_d1024_C128_B8_FB1280_QA_SQ_QR_DM1385 | FB1280 QA SQ QR DM1385 | 98.97 | 29.42 / 26.60 | 15.54 | prefill | 1.040x | 1.000x | 1.737x [1.248-1.810] | 26.14 | 9463.0 [8752.6-12170.2] | 1.272x [1.062-1.455] | 1.000x [1.000-1.000] | 0.944x [0.943-1.114] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da893k_dw8_pa600k_pw8_C128_B8_FB2305_QA_SQ_QR | 893k FB2305 QA SQ QR | 34.11 | 20.12 / 19.59 | 8.54 | prefill | 3.016x | 2.901x | 1.574x [1.389-1.670] | 24.32 | 10035.6 [9272.5-10928.7] | 1.307x [1.125-1.349] | 1.059x [0.898-1.061] | 1.000x [1.000-1.000] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da893k_dw8_pa600k_pw8_C128_B8_FB2305_QA_SQ_QR_DM1385 | 893k FB2305 QA SQ QR DM1385 | 34.11 | 20.12 / 19.60 | 8.54 | prefill | 3.016x | 2.901x | 2.117x [1.967-2.254] | 30.36 | 11216.0 [10941.4-12070.6] | 1.444x [1.361-1.471] | 1.156x [0.992-1.281] | 1.104x [1.090-1.210] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da600k_dw8_pa600k_pw8_C128_B8_FB2305_QA_SQ_QR_DM1385 | 600k FB2305 QA SQ QR DM1385 | 34.11 | 20.12 / 17.26 | 6.20 | prefill | 3.016x | 2.901x | 2.223x [2.075-2.264] | 31.32 | 11442.8 [10500.0-12458.2] | 1.412x [1.388-1.490] | 1.110x [1.024-1.307] | 1.140x [1.046-1.234] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da450k_dw8_pa600k_pw8_C128_B8_FB2305_QA_SQ_QR_DM1385 | 450k FB2305 QA SQ QR DM1385 | 34.11 | 20.12 / 16.05 | 5.00 | prefill | 3.016x | 2.901x | 2.763x [2.419-3.029] | 34.20 | 12301.5 [11789.3-14488.9] | 1.585x [1.492-1.733] | 1.246x [1.191-1.405] | 1.326x [1.175-1.327] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da450k_dw8_pa600k_pw8_C128_B8_FB2305_QA_SQ_QR | 450k FB2305 QA SQ QR | 34.05 | 20.06 / 16.05 | 4.99 | prefill | 3.022x | 2.907x | 2.150x [1.909-2.154] | 29.25 | 10843.4 [10477.7-12452.5] | 1.409x [1.315-1.489] | 1.107x [1.023-1.239] | 1.139x [1.044-1.169] | 0.9999644 | 0.9999632 | 0.0058099 | True |
| t5px_kv84hs_p64_d1024_da450k_dw8_pa600k_pw8_C128_B8_FB640_QA_SQ_QR_DM1385 | 450k FB640 QA SQ QR DM1385 | 33.28 | 19.29 / 16.05 | 5.00 | prefill | 3.091x | 2.974x | 2.813x [2.495-3.012] | 34.51 | 12914.9 [12657.8-15716.9] | 1.702x [1.567-1.880] | 1.338x [1.291-1.476] | 1.393x [1.261-1.438] | 0.9999644 | 0.9999632 | 0.0058099 | True |

```
max peak_total spread across runs (bytes): 64960
pk_pf / pk_dc bytes (seed 1): {'i8sd_kv84hs_p64_d1024_C128_B8': (33330908, 26601060), 'i8sd_kv84hs_p64_d1024_C128_B8_FB1280_QA_SQ_QR_DM1385': (29446684, 26603924), 'da893k_dw8_pa600k_pw8_C128_B8_FB2305_QA_SQ_QR': (20090824, 19594944), 'da893k_dw8_pa600k_pw8_C128_B8_FB2305_QA_SQ_QR_DM1385': (20122476, 19599700), 'da600k_dw8_pa600k_pw8_C128_B8_FB2305_QA_SQ_QR_DM1385': (20122204, 17258540), 'da450k_dw8_pa600k_pw8_C128_B8_FB2305_QA_SQ_QR_DM1385': (20122972, 16054932), 'da450k_dw8_pa600k_pw8_C128_B8_FB2305_QA_SQ_QR': (20122584, 16047456), 'da450k_dw8_pa600k_pw8_C128_B8_FB640_QA_SQ_QR_DM1385': (19291532, 16055004)}
KV bytes 11059200 weights t5px 13991424 i8sd 69559296
load0/load1 per run: [(2.32, 3.75), (3.36, 4.3), (3.86, 4.72)] numpy 2.5.4 cpus 8
```

Note: box load average was 2.3-4.7 on 8 CPUs during the runs (another agent was busy), so the timing spreads are wide; ratios are per seed, then median. Memory is deterministic (max peak_total spread across seeds is in the block above).

## Summary vs target (peak >= 3.3x below 102.89 MB, i.e. <= 31.18 MB, at request <= 1.3x of i8sd B 8 C 128)

| config | pk_pf / pk_dc MB | peak MB | peak x int8+K8V4 | peak x matched i8sd | request x i8sd C128 | request x matched i8sd | 3.3x peak | <=1.3x request |
|---|---|---|---|---|---|---|---|---|
| i8sd matched FB1280 QA SQ QR DM1385 | 29.42 / 26.60 | 98.97 | 1.040x | 1.000x | 1.272x [1.062-1.455] | 1.000x [1.000-1.000] | no | yes |
| t5px DW 893k FB2305 (10:42 control, no DM) | 20.12 / 19.59 | 34.11 | 3.016x | 2.901x | 1.307x [1.125-1.349] | 1.059x [0.898-1.061] | no | no |
| t5px DW 893k FB2305 DM1385 | 20.12 / 19.60 | 34.11 | 3.016x | 2.901x | 1.444x [1.361-1.471] | 1.156x [0.992-1.281] | no | no |
| t5px DW 600k FB2305 DM1385 | 20.12 / 17.26 | 34.11 | 3.016x | 2.901x | 1.412x [1.388-1.490] | 1.110x [1.024-1.307] | no | no |
| t5px DW 450k FB2305 DM1385 | 20.12 / 16.05 | 34.11 | 3.016x | 2.901x | 1.585x [1.492-1.733] | 1.246x [1.191-1.405] | no | no |
| t5px DW 450k FB2305 (no DM) | 20.06 / 16.05 | 34.05 | 3.022x | 2.907x | 1.409x [1.315-1.489] | 1.107x [1.023-1.239] | no | no |
| **t5px DW 450k FB640 DM1385 (best memory)** | 19.29 / 16.05 | 33.28 | 3.091x | 2.974x | 1.702x [1.567-1.880] | 1.338x [1.291-1.476] | no | no |

## Verdict

**Not viable. The 3.3x target is missed for every DW, and DM is a pure loss.**

1. DM1385 (streamed decode MLP) does not lower the decode floor: pk_dc is 19.59 -> 19.60 MB at DW 893k (+5 KB). The (B, 2F) gu / z buffers (~0.9 MB) were never live at the decode peak. That peak is set by KV (11.06 MB) + the DW decode arenas (7.15 MB) + ~1.39 MB of other scratch, which is not the MLP. DM also costs time: decode lin 1.57x -> 2.12x of int8 and request 1.307x [1.125-1.349] -> 1.444x [1.361-1.471], because there are 15 smaller pool dispatches per step instead of 2.
2. The DW sweep is the real decode lever. pk_dc falls 19.60 -> 17.26 -> 16.05 MB at DW 8x893k / 600k / 450k, tracking the arena bytes exactly (decode transient excl. KV 8.54 -> 6.20 -> 5.00 MB). But prefill now binds: pk_pf = 20.12 MB (FB2305), so peak is 34.11 MB = 3.016x for every DW. Without DM, DW 450k costs decode lin 2.15x of int8 (vs 1.57x at 893k) and request 1.409x [1.315-1.489].
3. Best memory point: DW 450k + FB640 prefill (pk_pf 19.29 MB), 33.28 MB = 3.091x below int8 + K8V4 (2.974x vs matched i8sd), but at request 1.702x [1.567-1.880] of i8sd. That is over the 1.3x bar and short of 3.3x. With DW 450k the decode-only ceiling is 102.89 / (13.99 + 16.05) = 3.425x, so the remaining gap is entirely the prefill floor. Hitting 3.3x needs pk_pf <= 17.19 MB, i.e. a KV-excluded prefill transient <= 6.13 MB (now 8.23 MB at FB640, 9.06 MB at FB2305).
4. Best config meeting request <= 1.3x: the unchanged 10:42 control (DW 893k FB2305_QA_SQ_QR, no DM), 3.019x at request 1.307x [1.125-1.349]. This run adds nothing that beats it.
5. Error: min cos 0.9999651, min stream cos 0.9999638, dmae 0.0057763-0.0057764 for every config, the same as int8. All repeats are bit-identical.

## Pair files this wave

None. No Quant Chief item and no Trit Pack / Handshake pair reports reached this run; builders idle.

## Next question

Prefill is the B 8 floor again (pk_pf 19.29-20.12 MB, with the PW 8 x 600k = 4.8 MB prefill arenas the largest non-KV term). At B 8 C 128 with DW 8x450k decode (no DM), cut the prefill arena: PW {6, 4} x 600k, or PA 8 x {450k, 375k} with the QR attention scratch split by query-row halves so it fits (QR now needs 557 KB per worker at C 128). Target: KV-excluded prefill transient <= 6.13 MB, so peak <= 31.18 MB (>= 3.3x below int8 + K8V4), at request <= 1.3x of i8sd B 8 C 128 and min cos >= 0.999.

close: faadb467adb0e00e
