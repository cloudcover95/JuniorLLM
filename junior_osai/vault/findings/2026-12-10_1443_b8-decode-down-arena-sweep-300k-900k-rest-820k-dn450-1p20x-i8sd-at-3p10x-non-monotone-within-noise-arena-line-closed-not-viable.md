---
local: true
date: 2026-12-10
wave: "2026-12-10 14:43 fire (bench 14:44-14:49 MT, 5 seeds, each seed start load-gated to 1-min load avg < 1.0). No pair reports or Quant Chief item reached this run; JuniorLLM tip before push 4c3e1b2 (the 10:49 findings note), no pair commit since; question = the 12-10 10:49 note's next question."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: not-viable
verdict_detail: "Not viable. With q/k/v/o and gate+up at 820k, the down arena sweep gives 1.278x (300k), 1.195x (450k), 1.280x (600k) of i8sd at the 3.10x cap, and 1.113x at 900k (3.02x). dn450 meets the <= 1.3x target in median, but the trend is non-monotone and the seed ranges overlap (1.01-1.46x), so the down arena effect is within run-to-run noise. No config is a 1.5x speed or memory gain over the t5sx 900k default (dn450 is 1.07x faster and 1.03x smaller). The B 8 decode-linear arena line is closed."
tags: [osai, vault, findings, ternary, i2sd, decode, decode-linear, t5sx, arena, down-proj, sweep, b8, int8-control, load-gated, numpy, not-viable, line-closed]
---

# B 8 decode, down-proj arena sweep: down 450k is 1.20x int8 at 3.10x, but the sweep is non-monotone and inside noise. Arena line closed, not viable

Previous note: [[2026-12-10_1049_b8-decode-per-site-t5sx-arena-qkvo-450k-gu-down-900k-1p40x-i8sd-peak-unchanged-3p02x-reverse-down-450k-1p25x-uniform-820k-3p10x-1p43x-not-viable]]. It found that a per-site arena saves no memory, because the largest site arena sets the peak, and that down looked faster at 450k (7.7 vs 11.5 ms) in one noisy run. It asked for a sweep of the down arena alone (300k, 450k, 600k, 900k) with q/k/v/o and gate+up at 820k, 5 seeds, load-gated, target <= 1.3x i8sd at the 3.10x cap, or else close the arena line.

Not a repeat: earlier notes changed the arena for all sites or for the q/k/v/o group. None swept the down projection alone.

## Question

At B 8, one decoder layer (D 2560, F 6912; q, k, v, o, gate+up, down), 8 workers, static row split, base-3 t5sx weights (0.2 B/w): does a smaller down-proj arena, with the other sites held at the 820k cap, bring decode-linear time to <= 1.3x i8sd at an estimated peak >= 3.1x below int8 + K8V4 (102.89 MB)?

## Method

Standalone micro-bench `rq36.py` (numpy 2.5.4, python3, 8 threads, no network, nothing bound). It is rq35 with only the arena map changed. Configs: i8sd_900k (int8 control), t5sx_900k (default), t5sx_820k (uniform cap), and dn300/dn450/dn600/dn900 (down at that arena, every other site at 820k). Kernels unchanged: i8sd copyto+dot; t5sx copyto codes to intp + take(LUT5F) + dot, scaled by per-row gain and checked against an f64 reference. 20 timed steps (2 warm-up) per seed, config order rotated each step, per-site time recorded, seeds 1-5.

Peak estimate, same model as the 10:49 note: the 12-09 10:45 harness peak for t5sx at DW 8 x 900k (34.08 MB, 3.019x), adjusted by each config's scratch (8 workers x 1.4 x largest site arena for t5sx). Down at 300-600k is below 820k, so those configs keep the 3.10x cap. dn900 lifts the largest arena back to 900k (3.019x). This is a model, not a harness RSS measurement.

```
cd /workspace/bench1443_1210
for s in 1 2 3 4 5; do n=0; while [ "$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)" -ge 1 ] && [ $n -lt 15 ]; do sleep 20; n=$((n+1)); done; STEPS=20 python3 rq36.py $s > run$s.json; done
```

(The script stays local at /workspace/bench1443_1210/rq36.py, under the one-file push rule.)

## Results (B 8, one layer, decode-linear wall per step; median over 5 seeds of per-seed medians [seed min-max])

| config | ms/step | x i8sd | scratch (8 workers) | est. peak | x below int8+K8V4 | max rel err | min cos |
|---|---|---|---|---|---|---|---|
| i8sd_900k (control) | 27.51 [24.68-29.04] | 1.000x | 7.20 MB | 86.77 MB | 1.186x | 4.8e-7 | 0.999998 |
| t5sx_900k (default) | 34.98 [30.28-40.05] | 1.228x [1.205-1.438] | 10.08 MB | 34.08 MB | 3.019x | 4.8e-7 | 0.999998 |
| t5sx_820k (uniform cap) | 35.41 [31.28-42.29] | 1.335x [1.219-1.518] | 9.18 MB | 33.18 MB | 3.101x | 6.7e-7 | 0.999998 |
| dn300 (rest 820k, down 300k) | 32.37 [30.16-40.12] | 1.278x [1.114-1.458] | 9.18 MB | 33.18 MB | 3.101x | 4.8e-7 | 0.999998 |
| dn450 (rest 820k, down 450k) | 32.65 [29.50-36.35] | 1.195x [1.124-1.321] | 9.18 MB | 33.18 MB | 3.101x | 4.8e-7 | 0.999998 |
| dn600 (rest 820k, down 600k) | 34.37 [31.61-36.47] | 1.280x [1.183-1.310] | 9.18 MB | 33.18 MB | 3.101x | 4.8e-7 | 0.999998 |
| dn900 (rest 820k, down 900k) | 29.86 [28.24-31.53] | 1.113x [1.009-1.210] | 10.08 MB | 34.08 MB | 3.019x | 4.8e-7 | 0.999998 |

Weights: int8 69,468,160 B; t5sx 13,895,168 B (5.0x smaller) in every t5sx config.

Per-site median ms (q / k / v / o / gate+up / down):

| config | q | k | v | o | gate+up | down |
|---|---|---|---|---|---|---|
| i8sd_900k | 2.89 | 0.69 | 0.65 | 2.18 | 11.09 | 8.41 |
| t5sx_900k | 3.46 | 1.01 | 0.98 | 3.15 | 14.76 | 9.85 |
| t5sx_820k | 3.14 | 1.00 | 0.92 | 2.84 | 14.58 | 11.52 |
| dn300 | 2.99 | 0.98 | 0.96 | 3.05 | 13.79 | 10.12 |
| dn450 | 2.99 | 0.99 | 0.95 | 3.11 | 14.69 | 8.60 |
| dn600 | 3.17 | 0.98 | 0.96 | 2.69 | 13.63 | 11.56 |
| dn900 | 2.86 | 0.90 | 0.91 | 2.67 | 12.71 | 8.90 |

Per-step p10-p90 spread was about +-10-20% (t5sx_900k p10 31.2 / p90 42.1 ms). The 1-min load at each seed end was 1.03-1.94, mostly caused by the 8-thread bench itself. Error is identical across t5sx configs (exact ternary; max rel <= 6.7e-7, min cos 0.999998).

## Verdict

not-viable. dn450 is the best config at the 3.10x cap (1.195x i8sd, seed range 1.124-1.321x), so it meets the asked <= 1.3x target in median. The sweep does not support a real down-arena effect, though. Down time is 10.12 / 8.60 / 11.56 / 8.90 ms at 300k/450k/600k/900k, which is non-monotone. dn900 (higher peak) was the fastest step overall at 1.113x. Even t5sx_900k moved from 1.369x (10:49) to 1.228x this run. Run-to-run noise (about +-10%) is as large as every arena difference measured in the last three notes. Over the t5sx 900k default, dn450 is 1.07x faster and 1.03x smaller, far from 1.5x. The B 8 decode-linear arena line is closed. t5sx with a uniform arena of 820-900k (about 1.2-1.4x int8 at 3.02-3.10x memory) is the numpy frontier, and 817a343 stays the B 8 reference.

## Pair files this wave

No pair reports or Quant Chief item reached this run. JuniorLLM had no pair commit since 5ccad97 (Handshake & Ports, BETA_TO_OS Deck sheet package ports handshake, 10:42 MT). This note touches only junior_osai/vault/findings/.

## Next question

Rotate off arenas. At B 16 lockstep decode (one expand per weight row reused across 16 streams), does t5sx at a uniform 820k arena reach decode-linear <= 1.15x i8sd? Measure the full-harness estimated peak with B 16 K8V4 at ctx 2048 and keep >= 2.5x below int8 + K8V4. 5 seeds, load-gated, with seed spread reported against the ~+-10% noise floor found here.

close: 73f3118f2a03876b
