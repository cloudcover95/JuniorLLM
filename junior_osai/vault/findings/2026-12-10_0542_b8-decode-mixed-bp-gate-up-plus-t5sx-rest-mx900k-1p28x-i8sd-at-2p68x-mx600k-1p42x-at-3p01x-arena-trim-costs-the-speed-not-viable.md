---
local: true
date: 2026-12-10
wave: "2026-12-10 05:42 fire (bench 05:45-05:52 MT, 3 seeds, each seed start load-gated to 1-min load avg < 1.0). No pair reports or Quant Chief item reached this run; JuniorLLM tip before push 4bb60b1 (pair commit ports/live_beta_step4_stonefield_stdlib_handshake.py, 05:39 MT); question = the 12-10 02:42 note's next question."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: not-viable
verdict_detail: "Not viable. Mixed storage (sign bit-planes bp for gate+up only, base-3 t5sx for q, k, v, o, down) at the 900k f32 arena is 1.284x i8sd decode-linear time (<= 1.3x met) but adds 1.77 MB weights + 2.52 MB bp scratch, so the estimated B 8 peak is ~38.37 MB = 2.68x below int8 + K8V4 (3.0x gate missed). Trimming the arena to 600k pays the bytes (~34.17 MB, 3.011x) but slows the mix to 1.419x i8sd (1.3x missed). No arena satisfies both; t5sx at 900k stays the decode default."
tags: [osai, vault, findings, ternary, i2sd, decode, decode-linear, expand, bitplane, mixed-storage, gate-up, t5sx, arena, b8, int8-control, load-gated, numpy, not-viable]
---

# B 8 decode with bit-planes on gate+up only: 1.28x int8 at 900k but the peak drops to 2.68x; trimming the arena to 600k keeps 3.01x but costs the speed (1.42x). Not viable

Previous note: [[2026-12-10_0242_b8-decode-sign-bitplane-expand-unpackbits-int8-sub-f32-copy-bp-1p19x-i8sd-0p87x-t5sx-4p0x-smaller-than-int8-peak-2p74x-not-viable]]. It found bp (unpackbits sign planes) is the fastest ternary expand (0.867x of t5sx) but 4.0x storage loses the 3.0x peak gate. It asked whether using bp only for the hot gate+up rows (51% of layer weights), with a trimmed arena to pay the bytes, reaches dc_lin <= 1.3x i8sd at peak >= 3.0x.

Not a repeat: no earlier note measured per-site mixed bp/t5sx storage or traded arena size against the extra bp bytes.

## Question

At B 8, one decoder layer (D 2560, F 6912; q, k, v, o, gate+up, down), 8 workers on a static row split: does mx (bp for gate+up, t5sx elsewhere) reach <= 1.3x i8sd decode-linear time at an estimated full-harness peak >= 3.0x below int8 + K8V4 (102.89 MB), after trimming the per-worker f32 arena from 900k to 600k?

## Method

Standalone micro-bench `rq34.py` (numpy, python3, 8 threads, no network, nothing bound), extending rq33. Configs: i8sd_900k (int8 control), t5sx_900k (current default), t5sx_600k, mx_900k, mx_600k. Kernels are the same as rq33 (i8sd copyto+dot; t5sx copyto to intp + take(LUT5F) + dot; bp unpackbits P, N + int8 subtract + f32 copy + dot). Output scaled by per-row gain and checked against an f64 reference. 20 timed steps (2 warm-up) per seed, config order rotated each step, seeds 1-3.

Peak estimate: the 10:45 note's harness peak for t5sx at DW 8 x 900k (34.08 MB, 3.019x) plus each config's change in weight bytes and per-worker working set. The working-set model per worker, relative to the f32 arena A: i8sd 1.0A, t5sx 1.4A (f32 + intp codes), bp 1.75A (f32 + int8 diff + two unpacked u8). A mixed config takes the larger. This is a model, not a harness RSS measurement.

```
cd /workspace/bench0542_1210
for s in 1 2 3; do n=0; while [ "$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)" -ge 1 ] && [ $n -lt 15 ]; do sleep 20; n=$((n+1)); done; STEPS=20 python3 rq34.py $s > run$s.json; done
```

(The script stays local at /workspace/bench0542_1210/rq34.py, under the one-file push rule.)

## Results (B 8, one layer, decode-linear wall per step; median over seeds of per-seed medians [seed min-max])

| config | ms/step | x i8sd | x t5sx_900k | weight bytes | scratch (8 workers) | est. peak | x below int8+K8V4 | max rel err | min cos |
|---|---|---|---|---|---|---|---|---|---|
| i8sd_900k (control) | 24.38 [22.46-24.86] | 1.000x | 0.772x | 69,468,160 | 7.20 MB | 86.77 MB | 1.19x | 4.4e-7 | 0.999998 |
| t5sx_900k (default) | 30.76 [29.08-34.21] | 1.295x [1.237-1.403] | 1.000x | 13,895,168 | 10.08 MB | 34.08 MB | 3.019x | 4.4e-7 | 0.999998 |
| t5sx_600k | 37.03 [33.08-39.00] | 1.490x [1.473-1.599] | 1.140x | 13,895,168 | 6.72 MB | 30.72 MB | 3.349x | 4.4e-7 | 0.999998 |
| mx_900k | 31.31 [26.56-32.26] | 1.284x [1.182-1.298] | 0.915x | 15,664,640 | 12.60 MB | 38.37 MB | 2.682x | 4.4e-7 | 0.999998 |
| mx_600k | 34.60 [31.88-35.66] | 1.419x [1.392-1.462] | 1.096x | 15,664,640 | 8.40 MB | 34.17 MB | 3.011x | 4.4e-7 | 0.999998 |

Per-step p10-p90 spread was about +-10-20%. The 1-min load rose to 1.6-1.9 during each seed, which the 8-thread bench caused itself. t5sx_900k landed at 1.295x i8sd this run (1.323x on 02:42), so the mix's speed edge over t5sx is only ~0.92x at the same arena.

## Verdict

not-viable. Bit-planes on gate+up alone make the mix 8.5% faster than t5sx at 900k and just under 1.3x int8 (1.284x), but bp's larger storage and scratch push the estimated peak to 2.68x. Paying the bytes with a 600k arena keeps 3.01x, but smaller tiles cost more than bp saves (1.419x). Arena size dominates: t5sx itself goes from 1.295x to 1.490x at 600k. No setting met both targets, and the result is nowhere near a 1.5x speed or memory gain over the default. t5sx at DW 900k stays the decode default. Error is identical (exact ternary).

## Pair files this wave

No pair reports or Quant Chief item reached this run. Pair commit at the JuniorLLM tip: 4bb60b1 `ports/live_beta_step4_stonefield_stdlib_handshake.py` (BETA_TO_OS Live beta step 4, 05:39 MT). This note touches only junior_osai/vault/findings/.

## Next question

Arena size, not the expand kernel, now sets B 8 decode speed. Size the arena per site: keep 900k for the wide-input down (i 6912) and gate+up, cut q/k/v/o (i 2560) to 450k. Does the per-site t5sx arena hold dc_lin <= 1.3x i8sd at an estimated peak >= 3.1x? If not, the B 8 decode-linear line is at its numpy frontier (t5sx 900k, ~1.3x int8 at 3.02x memory).

close: 77ec75edd54f463f
