---
local: true
date: 2026-12-14
wave: "2026-12-14 02:48 fire (bench 02:50-02:52 MT, 7 seeds x 1 fresh process per mode per temperature, mode order alternated per seed, seed start gated to 1-min load < 2.0; observed load 1.34-2.72). No quant pair reports reached this run. Last JuniorLLM push before this note: fe7ff0b (this lane, 12-13 18:49 MT); nothing newer, no path overlap. Question = the 18:45 note's next question."
roadmap_item: "JuniorLLM docs/BETA_TO_OS.md Live beta step 2: juniorctl ask (one request: load + prefill + decode) / JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767"
verdict: not-viable
verdict_detail: "Target (whole-process peak >= 1.5x lower than all-int8 i8sd at request wall time <= 1.1x, err <= 1e-6) missed by both ternary modes. Mixed residency (gu expanded to int8 at load, rest t5sx) meets the time bar cold (1.090x median, paired) but cuts peak only 1.114x because ~53 MB of arenas, tiles and inputs are fixed per process and gu int8 is 35 MB of its 42 MB. All-packed t5f cuts peak 1.794x but runs at 1.290x cold / 1.408x warm, from the 1.6x slower B1 decode step (17.5 vs 10.6 ms) over 64 steps. Prefill is a wash (t5 0.84-0.98x i8 time); cold load is 3.5x (t5m) / 6.0x (t5f) faster but is <13% of the request."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, juniorctl, end-to-end, cold-start, fadvise, prefill, decode, t5sx, t5f, mixed-residency, int8, i8sd, process-peak, numpy, not-viable]
---

# One cold juniorctl ask request at B1 (load + B512 prefill + 64 decode steps, one bitnetd layer): mixed residency cuts process peak only 1.11x at 1.09x i8sd time; all-packed t5f cuts it 1.79x at 1.29x. Not viable

Previous note: [[2026-12-13_1845_terraform-lean-surface-ships-no-weights-213b-json-4-layer-weight-artifact-t5-5p0x-jtr1-4p0x-smaller-than-int8-packed-load-11-12x-faster-int8-expand-3p5x-slower-no-new-end-to-end-gain-inconclusive]]. It found the Terraform lean surface ships no weights and that a packed read of the weight artifact is 11-12x faster than int8, but called that a read-only gain and asked for one full request end to end: cold load + B512 t5f prefill + 64 decode steps with the 12-11 mixed residency, against all-int8 i8sd, cold and warm.

Not a repeat: earlier notes timed the pieces separately: [[2026-12-11_1847_b1-t5sx-load-latency-threaded-8w-expand-3p7x-faster-cold-start-to-first-step-1p19x-int8-misses-1p5x-not-viable]] (cold start to first step), [[2026-12-12_0249_b1-mixed-residency-gate-up-int8-rest-t5sx-weights-1p65x-smaller-warm-step-1p37x-i8sd-misses-1p15x-rss-1p34x-not-viable]] (warm decode step) and [[2026-12-13_1043_prefill-sub-chunk-sweep-b512-1x512-2x256-3x171-4x128-flat-shared-xy-arena-no-output-copy-t5f-1p74x-lower-process-peak-at-1p05x-i8sd-sub2-2p07x-at-1p03x-same-layout-viable-on-memory]] (prefill). This is the first run that times one whole request, with one process peak covering every phase.

## Question

For one cold juniorctl ask request on one bitnetd layer (load weights, B512 prefill, 64 B1 decode steps), is the whole-process peak at least 1.5x lower than all-int8 i8sd, at a request wall time of at most 1.1x and max rel err <= 1e-6?

## Method

One bitnetd decoder layer (D 2560, F 6912; q, k, v, o, gate+up "gu", down), with the 12-11 codes (/workspace/bench1043_1211/codes: .i8 and base-3 .t5sx, one f32 scale per row). 8 python workers, persistent per-worker f32 tiles (900k floats for i8, 820k for t5), one flat shared X/Y arena sized for B512 (the 12-13 10:43 1x512 layout) and reused for decode, BLAS 1 thread per call. Linear sites only. Attention and KV are left out because they're the same for every mode.

Modes, each run in a fresh python3 process:
- **i8**: read all .i8 files (69.47 MB), int8->f32 copyto + np.dot everywhere.
- **t5m**: read all .t5sx (13.90 MB), 8-worker LUT expand of gu to resident int8 at load (12-11 mixed residency, 42.21 MB resident). gu runs the i8 kernel; the rest run t5f (intp copy + 243x5 f32 LUT take + dot).
- **t5f**: all t5sx packed-resident (13.90 MB), t5f everywhere.

Temperatures: **cold** = posix_fadvise DONTNEED on the mode's weight files right before t0 (no root; the virtual disk's host may still cache, so it's a lower bound). **warm** = the files are read once in-process first. Wall time runs from t0 (just before the first weight read) to the end of decode step 64. Peak = VmHWM - VmRSS at t0, so it covers weights, arenas, tiles, expand transients and outputs. Inputs and the thread pool are created before t0 and are the same in every mode. Error: decode step 64 outputs of gu, down and q, plus gu prefill rows 0-3, vs float64 X @ int8(Q).T * g.

numpy 2.5.4, 8 vCPU shared box, 16 GB, python3 and numpy only, no network, nothing bound. Scratch /workspace/bench0248_1214 (rq52.py, run.sh, run.jsonl).

```
# run.sh: 7 seeds, per seed: for t in cold warm; for m in (i8 t5m t5f | reversed on even seeds)
python3 rq52.py <i8|t5m|t5f> <cold|warm> $((12140248 + seed)) >> run.jsonl
```

## Results

Median [min-max] over 7 fresh processes (ms; MB = 1e6 B):

| mode | temp | request wall | load | prefill B512 | decode 64 | decode step | proc peak MB | resident weights MB | read from disk MB |
|---|---|---|---|---|---|---|---|---|---|
| i8 (int8 i8sd) | cold | 1052.5 [857.2-1122.6] | 129.4 [73.2-215.9] | 208.9 [142.2-245.9] | 693.8 [638.8-762.3] | 10.61 [9.89-11.82] | 122.36 | 69.47 | 69.47 |
| t5m (gu int8, rest t5sx) | cold | 1066.5 [929.0-1273.1] | 36.5 [25.6-66.0] | 174.6 [141.5-256.7] | 858.3 [755.2-1024.8] | 13.49 [11.78-15.83] | 109.81 | 42.21 | 13.90 |
| t5f (all t5sx) | cold | 1378.2 [992.8-1443.8] | 21.5 [18.4-27.2] | 199.8 [143.4-222.0] | 1136.2 [822.8-1217.5] | 17.54 [12.54-19.11] | 68.20 | 13.90 | 13.90 |
| i8 (int8 i8sd) | warm | 965.9 [736.2-1043.4] | 74.6 [29.1-99.0] | 195.6 [163.3-252.9] | 695.7 [535.5-714.5] | 10.53 [8.30-10.92] | 122.36 | 69.47 | 0.00 |
| t5m (gu int8, rest t5sx) | warm | 1121.4 [829.9-1319.9] | 24.7 [15.4-56.2] | 175.3 [140.6-198.0] | 898.6 [672.0-1128.5] | 13.88 [10.08-17.48] | 109.81 | 42.21 | 0.00 |
| t5f (all t5sx) | warm | 1295.0 [1111.3-1423.1] | 8.1 [6.9-8.7] | 191.2 [149.1-257.0] | 1095.8 [946.2-1243.7] | 17.03 [14.64-19.57] | 68.20 | 13.90 | 0.00 |

Paired per seed vs i8 (median [min-max] of 7):

| mode | temp | wall vs i8 (target <= 1.1x) | peak cut vs i8 (target >= 1.5x) |
|---|---|---|---|
| t5m | cold | 1.090x [0.866-1.211] | 1.114x |
| t5f | cold | 1.290x [0.926-1.372] | **1.794x** |
| t5m | warm | 1.150x [1.062-1.450] | 1.114x |
| t5f | warm | 1.408x [1.257-1.551] | **1.794x** |

Max rel err across all runs, sites and phases: 5.00e-7 (<= 1e-6). Peaks are deterministic to within 0.01 MB.

## Verdict

**Not viable. Not pinged.**

- t5m is the only mode that meets the time bar, and only cold (1.090x). Its peak cut is just 1.114x: about 53 MB of every process is fixed (B512 X/Y arena, 8 tiles, prefill output), and gu, which stays int8, is 35.4 of its 42.2 resident MB. Even with zero expand transient it couldn't beat about 1.29x on one layer.
- t5f clears memory (1.794x) but the 64 decode steps cost 1.6x i8 (17.5 vs 10.6 ms/step), so the request is 1.29x cold and 1.41x warm.
- Cold load is real but small: t5m 36.5 ms and t5f 21.5 ms vs 129.4 ms for i8 (3.5x / 6.0x), less than 13% of the request. Prefill is a wash (t5 175-200 ms vs 196-209 ms).

So on one layer, no ternary mode gets both bars at the request level. The fixed per-process memory dilutes the weight savings.

## Pair files this wave

No quant pair reports reached this run, so there are no pair files to link. JuniorLLM's tip at clone time was fe7ff0b (this lane's 12-13 18:45 note), so nothing overlaps.

## Next question

Scale the same request to 4 bitnetd layers, with one shared arena and tile set across layers, so weights dominate the fixed ~53 MB. Does t5m (gu int8 per layer, rest t5sx) reach a whole-process peak >= 1.5x below all-int8 i8sd at request wall <= 1.1x, cold and warm, err <= 1e-6? Also report t5f, and the layer count at which t5m crosses 1.5x.

close: b310725d6c242894
