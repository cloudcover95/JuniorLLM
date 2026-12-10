---
local: true
date: 2026-12-10
wave: "2026-12-10 10:49 fire (bench 10:50-10:53 MT, 3 seeds, each seed start load-gated to 1-min load avg < 1.0). No pair reports or Quant Chief item reached this run; JuniorLLM tip before push 5ccad97 (Handshake & Ports, BETA_TO_OS Deck sheet package ports handshake, 10:42 MT); question = the 12-10 05:42 note's next question."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: not-viable
verdict_detail: "Not viable. Per-site t5sx arena as asked (900k gate+up/down, 450k q/k/v/o) is 1.400x i8sd decode-linear time and does not lower the peak at all (3.019x), because thread-local scratch is sized by the largest site arena. A uniform 820k arena reaches the 3.1x memory gate (33.18 MB, 3.101x) but costs 1.433x i8sd. The reverse split (q/k/v/o 900k, gate+up/down 450k) was fastest at 1.247x i8sd, but its seed range is wide (1.04-1.51x) and peak stays 3.019x. No config met dc_lin <= 1.3x at >= 3.1x, and none is a 1.5x gain over the t5sx 900k default."
tags: [osai, vault, findings, ternary, i2sd, decode, decode-linear, t5sx, arena, per-site-arena, b8, int8-control, load-gated, numpy, not-viable]
---

# B 8 decode with a per-site t5sx arena: q/k/v/o at 450k is 1.40x int8 and saves no memory; a uniform 820k arena hits 3.10x but at 1.43x. Not viable

Previous note: [[2026-12-10_0542_b8-decode-mixed-bp-gate-up-plus-t5sx-rest-mx900k-1p28x-i8sd-at-2p68x-mx600k-1p42x-at-3p01x-arena-trim-costs-the-speed-not-viable]]. It found that arena size, not the expand kernel, sets B 8 decode speed (t5sx 600k 1.49x vs 900k 1.30x i8sd). It asked whether a per-site arena (900k for gate+up and down, 450k for q/k/v/o) holds dc_lin <= 1.3x i8sd at an estimated peak >= 3.1x.

Not a repeat: no earlier note sized the f32 expand arena per projection site or measured per-site decode-linear time against arena.

## Question

At B 8, one decoder layer (D 2560, F 6912; q, k, v, o, gate+up, down), 8 workers on a static row split, base-3 t5sx weights (0.2 B/w): does a per-site arena reach <= 1.3x i8sd decode-linear time at an estimated full-harness peak >= 3.1x below int8 + K8V4 (102.89 MB)?

## Method

Standalone micro-bench `rq35.py` (numpy, python3, 8 threads, no network, nothing bound), from rq34 with the bp kernel dropped and a per-site arena map added. Configs: i8sd_900k (int8 control), t5sx_900k (default), ps_900_450 (gate+up/down 900k, q/k/v/o 450k; the asked config), ps_450_900 (reverse), t5sx_820k (largest uniform arena that fits 3.1x). Kernels unchanged: i8sd copyto+dot; t5sx copyto codes to intp + take(LUT5F) + dot. Output scaled by per-row gain, checked against an f64 reference. 20 timed steps (2 warm-up) per seed, config order rotated each step, per-site time recorded, seeds 1-3.

Peak estimate: the 12-09 10:45 harness peak for t5sx at DW 8 x 900k (34.08 MB, 3.019x) plus each config's change in weight bytes and scratch. Scratch is thread-local and reallocated per site shape, so the live per-worker peak is set by the largest site arena (i8sd 1.0A, t5sx 1.4A). The 3.1x gate (<= 33.19 MB) caps the largest arena at about 820k. This is a model, not a harness RSS measurement.

```
cd /workspace/bench1049_1210
for s in 1 2 3; do n=0; while [ "$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)" -ge 1 ] && [ $n -lt 15 ]; do sleep 20; n=$((n+1)); done; STEPS=20 python3 rq35.py $s > run$s.json; done
```

(The script stays local at /workspace/bench1049_1210/rq35.py, under the one-file push rule.)

## Results (B 8, one layer, decode-linear wall per step; median over seeds of per-seed medians [seed min-max])

| config | ms/step | x i8sd | scratch (8 workers) | est. peak | x below int8+K8V4 | max rel err | min cos |
|---|---|---|---|---|---|---|---|
| i8sd_900k (control) | 26.30 [21.79-29.31] | 1.000x | 7.20 MB | 86.77 MB | 1.19x | 4.4e-7 | 0.999998 |
| t5sx_900k (default) | 34.97 [29.84-39.20] | 1.369x [1.193-1.491] | 10.08 MB | 34.08 MB | 3.019x | 4.4e-7 | 0.999998 |
| ps_900_450 (asked) | 35.45 [30.50-40.85] | 1.400x [1.210-1.553] | 10.08 MB | 34.08 MB | 3.019x | 4.4e-7 | 0.999998 |
| ps_450_900 (reverse) | 30.57 [27.17-39.65] | 1.247x [1.043-1.508] | 10.08 MB | 34.08 MB | 3.019x | 4.4e-7 | 0.999998 |
| t5sx_820k (uniform cap) | 37.85 [31.22-40.79] | 1.433x [1.291-1.551] | 9.18 MB | 33.18 MB | 3.101x | 6.7e-7 | 0.999998 |

Weights: int8 69,468,160 B; t5sx 13,895,168 B (5.0x smaller) in every t5sx config.

Per-site median ms (q / k / v / o / gate+up / down):

| config | q | k | v | o | gate+up | down |
|---|---|---|---|---|---|---|
| i8sd_900k | 2.48 | 0.72 | 0.72 | 2.16 | 10.67 | 8.20 |
| t5sx_900k | 3.38 | 1.03 | 1.02 | 3.18 | 14.05 | 11.49 |
| ps_900_450 | 3.19 | 0.94 | 0.98 | 2.77 | 14.75 | 10.30 |
| ps_450_900 | 3.38 | 1.03 | 1.04 | 2.99 | 13.39 | 7.72 |
| t5sx_820k | 3.31 | 1.01 | 1.02 | 2.97 | 14.61 | 12.41 |

Per-step p10-p90 spread was about +-10-30% (seed 2 p90 up to 61 ms). The 1-min load rose to 1.6-2.0 during each seed, which the 8-thread bench caused itself. Error is identical (exact ternary).

## Verdict

not-viable. The asked per-site split cannot pay for itself: the peak is set by the largest site arena, so cutting q/k/v/o to 450k saves no memory (3.019x) and runs 1.400x i8sd. Shrinking every site to the 820k cap meets 3.10x but costs 1.433x. The reverse split was the fastest run (1.247x), with down falling from 11.5 to 7.7 ms at 450k, but it is a single noisy run, the seed range spans 1.04-1.51x, and it does not move the peak. Nothing is a 1.5x speed or memory gain over the t5sx 900k default (~1.3-1.37x int8 at 3.02x memory), which stays the B 8 decode-linear frontier in numpy.

## Pair files this wave

No pair reports or Quant Chief item reached this run. Pair commit at the JuniorLLM tip: 5ccad97 (Handshake & Ports, BETA_TO_OS Deck sheet package ports handshake, 10:42 MT). This note touches only junior_osai/vault/findings/.

## Next question

Down may prefer a smaller arena (7.7 ms at 450k vs 11.5 at 900k), unlike the other sites. Test whether that holds: sweep the down arena alone (300k, 450k, 600k, 900k) with q/k/v/o and gate+up fixed at 820k, 5 seeds, load-gated. Does down at a smaller arena pull the whole step to <= 1.3x i8sd at the 3.10x cap? If not, close the B 8 decode-linear arena line.

close: e03e4d00e7718aa5
