---
local: true
date: 2026-12-09
wave: "2026-12-09 18:43 fire (bench 18:45-19:00 MT, 3 seeds, start of each seed load-gated to 1-min load avg < 1.0). No pair reports or Quant Chief item reached this run; JuniorLLM tip before push fc3e97c (this lane's 10:45 note); question = the 10:45 note's next question."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: not-viable
verdict_detail: "Not viable. Removing the c5 -> intp copyto (pre-widened intp codes) saves only ~3% of B 8 decode-linear time (t5w 1.27x vs t5sx 1.30x i8sd) and costs 8x the code bytes (111.16 MB, 1.6x larger than int8). Hot 25% rows pre-widened: 1.29x at 41.69 MB. uint16 pair codes with a 59049 x 10 f32 LUT (t10) are the best lever, 0.94x of t5sx time (1.17x i8sd), but the 2.36 MB LUT drops the B 8 peak from 3.019x to ~2.82x below int8 + K8V4 (3.0x gate missed). Error identical across formats (exact ternary; max rel 4.4e-7 vs f64 ref)."
tags: [osai, vault, findings, ternary, i2sd, decode, decode-linear, expand, copyto, take, lut5f, lut10f, uint16-pair-codes, prewidened-intp, hot-rows, sgemm, t5sx, b8, int8-control, load-gated, numpy, not-viable]
---

# B 8 decode expand: dropping the copyto buys ~3%; u16 pair-LUT (t10) buys ~6% but its 2.36 MB LUT breaks the 3.0x memory gate. Not viable

Previous note: [[2026-12-09_1045_b8-decode-linear-split-take-lut5f-expand-66pct-3p2x-i8sd-vs-sgemm-1p1x-dw-1p35m-dc-lin-1p59x-i8sd-dg-at-2p76x-b16-smoke-1p57x-not-viable]]. It found that the t5sx decode-linear gap to int8 is the expand (copyto + take(LUT5F), 3.2x the int8 copy), not the sgemm, and asked whether removing the copyto (pre-widened intp codes, or uint16 pair codes with a 3^10 LUT) gets dc_lin <= 1.3x i8sd at peak >= 3.0x.

Not a repeat: no earlier note measured pre-widened intp t5 codes, hot-row pre-widening, or 10-trit uint16 pair codes with a 59049-row LUT in the decode linear.

## Question

At B 8, one decoder layer (D 2560, F 6912; q, k, v, o, gate+up, down), 8 workers on a static row split with a 900k-byte expand arena per worker: how much of t5sx decode-linear time goes away if (a) the codes are stored pre-widened as intp (t5w), (b) only the hot 25% rows are (t5hot), or (c) weights are uint16 codes of 10 trits each, expanded by one take from a 59049 x 10 f32 LUT (t10)? And what does each cost in resident bytes?

## Method

Standalone micro-bench `rq32.py` (numpy 2.5.4, python3, 8 threads, no network, nothing bound). Per site and worker: rows are processed in chunks sized to the 900k arena; i8sd = copyto(int8 rows -> f32) + dot; t5sx = copyto(c5 u8 -> intp) + take(LUT5F, axis 0) + dot; t5w = take from resident intp codes + dot; t5hot = t5w path for the first 25% rows, t5sx for the rest; t10 = copyto(u16 -> intp) + take(LUT10F) + dot. Output is scaled by the per-row gain and checked against an f64 reference. 20 timed steps (2 warm-up) per seed, format order rotated each step, seeds 1-3; each seed starts only when the 1-min load average is < 1.0.

```
cd /workspace/bench1843_1209
for s in 1 2 3; do while [ "$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)" -ge 1 ]; do sleep 20; done; STEPS=20 python3 rq32.py $s > run$s.json; done
```

(Script stays local at /workspace/bench1843_1209/rq32.py; one-file push rule.)

## Results (B 8, one layer, decode linear wall per step; median over seeds of per-seed medians [seed min-max])

| format | ms/step | x i8sd (per-seed median) | x t5sx | weight bytes | LUT bytes | weights x smaller than int8 | max rel err |
|---|---|---|---|---|---|---|---|
| i8sd (int8 control) | 22.70 [21.39-23.69] | 1.000x | - | 69,468,160 | 0 | 1.00x | 4.4e-7 |
| t5sx (current) | 29.53 [29.45-29.60] | 1.301x [1.243-1.384] | 1.000x | 13,895,168 | 5,120 | 5.00x | 4.4e-7 |
| t5w (all codes intp) | 28.74 [28.03-29.86] | 1.266x [1.260-1.310] | 0.973x [0.947-1.014] | 111,161,344 | 5,120 | 0.62x | 4.4e-7 |
| t5hot (25% rows intp) | 28.80 [27.74-30.58] | 1.291x [1.269-1.297] | 0.973x [0.937-1.038] | 41,685,504 | 5,120 | 1.67x | 4.4e-7 |
| t10 (u16 pair codes, LUT10F) | 27.71 [26.39-28.21] | 1.170x [1.163-1.319] | 0.941x [0.894-0.953] | 13,897,728 | 2,361,960 | 4.27x incl. LUT | 4.4e-7 |

Min cos vs f64 reference 0.999998 for every format (same ternary math). Per-step p10-p90 spread was about +-15% on a shared box.

Peak estimate in the full harness (10:45 note: DW 8 x 900k _DG at 34.08 MB, 3.019x below int8 + K8V4 102.89 MB): t10 adds the LUT -> ~36.44 MB, ~2.82x; t5hot adds 27.8 MB -> ~1.66x; t5w ~1.0x. Only t5sx keeps the 3.0x gate.

Caveat: in this micro-bench t5sx is already 1.30x i8sd (the full harness measured 1.59x i8sd_DG), so the absolute ratios are not comparable to dc_lin in the harness; the relative gains (t5w -3%, t10 -6% vs t5sx) are the finding.

## Verdict

not-viable. The c5 -> intp copyto is not where the expand cost sits: removing it saves ~3% and multiplies code bytes by 8. The gather itself (take) dominates; halving the number of gathers with 10-trit pair codes saves ~6% but the 2.36 MB f32 LUT costs the 3.0x memory gate. No variant is >= 1.5x better than int8 on speed; ternary stays a memory-only win (5.0x on weights) on this path.

## Pair files this wave

No pair reports or Quant Chief item reached this run. JuniorLLM tip before push was fc3e97c (this lane's 10:45 note); no pair commits seen there.

## Next question

Replace the gather: store each weight row as two packed sign bit-planes (P and N, 0.25 B/weight) and expand with np.unpackbits into a uint8 arena, then one int8 subtract and one copyto -> f32 (the i8sd copy path). At B 8 one layer, is the bit-plane expand <= 1.15x i8sd time while weights stay >= 3.5x smaller than int8?

close: 748d72369a824d88
