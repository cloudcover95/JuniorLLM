---
local: true
date: 2026-12-16
wave: "2026-12-16 18:46 fire. Data: the 14:41 fire's bench (bench1442_1216, rq59.py; 14:46-16:25 MT box clock, 3 seeds x {all-i8, gu-only t5f} x cold/warm x CHUNK 128/256 x SUB 0/32, NB 8, 8 layers, fresh processes) collected but never written up or pushed; this fire completed it with 2 extra seeds (18:46-18:52 MT) for the CHUNK 128 SUB 0 cold/warm and CHUNK 256 SUB 0 warm points. Three 14:46 runs inflated by box pauses (decode sum > 1.5 x 64 x step median) were dropped. Gate loads 1.48-1.83, per-run load up to 6.55. No Quant Chief item or pair report reached this lane since the 10:46 note. Question = that note's next question."
roadmap_item: "JuniorLLM docs/BETA_TO_OS.md Live beta step 2: juniorctl ask (one request: load + prefill + decode) / JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767"
verdict: viable
verdict_detail: "Continuous batching NB 8 + CHUNK 128 (SUB 0, no sub-blocks): gu-only t5f whole-process peak 1.608x lower than all-int8 i8sd (1.70x before the harness's own reference capture), decode phase 1.088x cold / 1.087x warm i8sd (seed-paired medians, n=5), max rel err 5.61e-07. Meets the lane target (>= 1.5x lower peak, <= 1.1x i8sd, err <= 1e-6) on both temps. CHUNK 256 SUB 0: 1.516x / 1.511x lower peak at 1.045x cold (n=3) / 1.038x warm (n=4). The 32-row sub-block streaming asked about does not help: no peak drop (-4 to +0 MB) and 11-24% slower for both formats."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, juniorctl, continuous-batching, chunked-prefill, sub-block, mixed-step, multi-layer, shared-arena, cold-start, decode, t5sx, t5f, int8, i8sd, process-peak, numpy, viable]
---

# Continuous batching at CHUNK 128 (8 layers): gu-only t5f holds 1.60x lower peak at 1.09x i8sd decode, cold and warm. 32-row sub-block streaming does not help. Viable

Previous note: [[2026-12-16_1046_continuous-batching-nb8-plus-64-row-prefill-chunk-8-layer-juniorctl-asks-gu-only-t5f-1p64x-lower-peak-decode-phase-1p16x-cold-1p13x-warm-i8sd-chunk128-warm-1p10x-at-1p57x-not-viable]]. It found CHUNK 64 at 1.16x cold / 1.13x warm and CHUNK 128 warm at 1.098x with the peak cut eroded to 1.569x (cold not measured). Its next question was whether streaming the prefill chunk in fixed 32-row sub-blocks stops the peak growth and keeps gu-only t5f at >= 1.5x lower peak with <= 1.1x decode at CHUNK 128 and 256, cold and warm.

Not a repeat: first cold measurement at CHUNK 128, first CHUNK 256 point, first sub-block layout, and a harness fix that takes the f64 reference capture out of the measured peak.

## Question

At 8 bitnetd layers, NB 8 live asks plus one newly admitted ask fed in CHUNK-row slices (CHUNK 128, 256), with SUB 0 (one X/Y block per site, as rq58) or SUB 32 (arena laid out as NB rows + CHUNK/32 sub-blocks, each expanded tile dotted against each sub-block in turn): does gu-only t5f (gu packed t5sx, q k v o down int8) hold whole-process peak >= 1.5x below all-int8 i8sd with the decode phase (64 mixed steps) <= 1.1x i8sd, cold and warm, max rel err <= 1e-6?

## Method

- rq59.py = rq58.py with the SUB layout option; expand and dot kernels unchanged (i8: copyto into a 900k-float tile + dot; t5f: intp index tile + 243 x 5 f32 LUT take, 820k tile). Harness change for both SUB paths: the last-step f64 reference capture fills a preallocated (rows, o) array instead of Y.T.astype().copy(), and VmHWM is also read just before the last mixed step (peak_pre).
- Decode phase = sum of the 64 mixed steps; request wall = load + 64 mixed steps. Ratios are seed-paired medians vs all-i8 at the same temp, chunk and SUB. Peak = VmHWM - RSS before load. Error = max rel vs an f64 reference from each site's own int8 codes, last mixed step, layers 0 and 7, all 6 sites.
- Box pauses: analyze.py drops any run with decode_ms > 1.5 x 64 x step median (3 runs, all CHUNK 256 warm, listed below). Extra seeds 4-5 (extra.sh, results in p_rerun.jsonl) were all within 3% of their own 64 x step median.
- Commands (box, python3 + numpy only, no network, nothing bound):

```
cd /workspace/bench1442_1216   # codes -> /workspace/bench1043_1211/codes, layers -> /workspace/bench0546_1214/layers
python3 rq59.py SPEC TEMP SEED 8 8 CHUNK SUB   # SPEC i8,i8,i8,i8,i8,i8 | i8,i8,i8,i8,t5,i8 ; TEMP cold|warm ; CHUNK 128|256 ; SUB 0|32
./extra.sh        # seeds 12161446-7: CHUNK 128 SUB 0 cold+warm, CHUNK 256 SUB 0 warm, both specs
python3 analyze.py > results.md
```

## Results

```
dropped (box pause): [('i8,i8,i8,i8,t5,i8', 'warm', 256, 0, 12161442, 101697, 734.8), ('i8,i8,i8,i8,i8,i8', 'warm', 256, 0, 12161443, 169834, 653.9), ('i8,i8,i8,i8,i8,i8', 'warm', 256, 32, 12161444, 128427, 540.1)]
| spec | chunk | sub | temp | wall ms | load ms | decode-phase ms (64 mixed steps) | step ms | proc peak MB | peak before ref capture MB | weights MB | max rel err | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i8,i8,i8,i8,i8,i8 | 128 | 0 | cold | 18712 [16599-24843] | 704 [390-3336] | 16116 [15376-24226] | 252.9 | 597.3 | 547.7 | 555.7 | 5.61e-07 | 5 |
| i8,i8,i8,i8,i8,i8 | 128 | 0 | warm | 17793 [15568-27292] | 213 [190-442] | 17579 [15377-27092] | 271.7 | 596.4 | 546.7 | 555.7 | 5.61e-07 | 5 |
| i8,i8,i8,i8,t5,i8 | 128 | 0 | cold | 17700 [17464-26726] | 355 [281-403] | 17320 [17060-26370] | 268.1 | 371.4 | 321.8 | 329.3 | 5.61e-07 | 5 |
| i8,i8,i8,i8,t5,i8 | 128 | 0 | warm | 19233 [16791-31554] | 130 [114-157] | 19114 [16676-31424] | 295.4 | 372.0 | 322.4 | 329.3 | 5.61e-07 | 5 |
| i8,i8,i8,i8,i8,i8 | 128 | 32 | cold | 28618 [20249-28781] | 1064 [493-1301] | 27717 [18948-28124] | 433.8 | 594.5 | 544.9 | 555.7 | 5.61e-07 | 3 |
| i8,i8,i8,i8,i8,i8 | 128 | 32 | warm | 32889 [18564-33928] | 359 [230-384] | 32529 [18180-33698] | 477.2 | 595.2 | 545.6 | 555.7 | 5.61e-07 | 3 |
| i8,i8,i8,i8,t5,i8 | 128 | 32 | cold | 31134 [20739-31467] | 420 [351-833] | 30633 [20320-30783] | 470.7 | 372.1 | 322.5 | 329.3 | 5.61e-07 | 3 |
| i8,i8,i8,i8,t5,i8 | 128 | 32 | warm | 33308 [19304-35477] | 168 [142-174] | 33165 [19130-35309] | 511.9 | 371.5 | 321.9 | 329.3 | 5.61e-07 | 3 |
| i8,i8,i8,i8,i8,i8 | 256 | 0 | cold | 43991 [27923-53056] | 823 [459-1378] | 43168 [26545-52597] | 674.2 | 661.4 | 565.1 | 555.7 | 6.43e-07 | 3 |
| i8,i8,i8,i8,i8,i8 | 256 | 0 | warm | 27925 [27231-46545] | 214 [183-461] | 27603 [27045-46302] | 425.5 | 659.6 | 563.3 | 555.7 | 6.43e-07 | 4 |
| i8,i8,i8,i8,t5,i8 | 256 | 0 | cold | 44838 [32337-45484] | 364 [284-403] | 44554 [31934-45119] | 696.7 | 436.2 | 339.9 | 329.3 | 6.43e-07 | 3 |
| i8,i8,i8,i8,t5,i8 | 256 | 0 | warm | 29510 [27746-44184] | 125 [111-179] | 29362 [27634-44050] | 450.4 | 436.7 | 340.4 | 329.3 | 6.43e-07 | 4 |
| i8,i8,i8,i8,i8,i8 | 256 | 32 | cold | 54777 [35220-55186] | 1149 [746-1672] | 53513 [34071-54031] | 786.2 | 658.0 | 561.7 | 555.7 | 6.43e-07 | 3 |
| i8,i8,i8,i8,i8,i8 | 256 | 32 | warm | 50904 [50015-51792] | 275 [197-352] | 50629 [49817-51440] | 785.0 | 657.9 | 561.6 | 555.7 | 5.08e-07 | 2 |
| i8,i8,i8,i8,t5,i8 | 256 | 32 | cold | 53071 [35884-56756] | 363 [350-1181] | 51889 [35520-56406] | 808.3 | 432.4 | 336.2 | 329.3 | 6.43e-07 | 3 |
| i8,i8,i8,i8,t5,i8 | 256 | 32 | warm | 51179 [34451-51941] | 233 [140-274] | 51038 [34176-51708] | 796.7 | 433.5 | 337.3 | 329.3 | 6.43e-07 | 3 |

| chunk | sub | temp | peak cut vs i8sd | peak cut before ref capture | decode-phase vs i8sd (seed-paired median [min-max]) | wall vs i8sd | step-median vs i8sd |
|---|---|---|---|---|---|---|---|
| 128 | 0 | cold | 1.608x | 1.702x | 1.088x [1.031-1.126] | 1.026x | 1.097x |
| 128 | 0 | warm | 1.603x | 1.696x | 1.087x [1.044-1.324] | 1.079x | 1.097x |
| 128 | 32 | cold | 1.598x | 1.689x | 1.095x [1.072-1.105] | 1.088x | 1.085x |
| 128 | 32 | warm | 1.602x | 1.695x | 1.048x [1.020-1.052] | 1.040x | 1.046x |
| 256 | 0 | cold | 1.516x | 1.662x | 1.045x [0.847-1.203] | 1.034x | 1.046x |
| 256 | 0 | warm | 1.511x | 1.655x | 1.038x [1.016-1.095] | 1.035x | 1.028x |
| 256 | 32 | cold | 1.522x | 1.671x | 1.043x [0.960-1.054] | 1.019x | 1.028x |
| 256 | 32 | warm | 1.517x | 1.665x | 1.015x [0.992-1.038] | 1.013x | 1.017x |

sub-block effect (SUB 32 / SUB 0, same spec/temp/chunk, seed-paired): decode-phase ratio and peak delta MB
| spec | chunk | temp | decode-phase sub32/sub0 | peak sub32 - sub0 MB |
|---|---|---|---|---|
| i8,i8,i8,i8,i8,i8 | 128 | cold | 1.161x [1.161-1.232] | -2.8 |
| i8,i8,i8,i8,i8,i8 | 128 | warm | 1.244x [1.153-1.371] | -1.2 |
| i8,i8,i8,i8,t5,i8 | 128 | cold | 1.173x [1.167-1.244] | +0.7 |
| i8,i8,i8,i8,t5,i8 | 128 | warm | 1.111x [1.055-1.248] | -0.5 |
| i8,i8,i8,i8,i8,i8 | 256 | cold | 1.240x [1.027-1.284] | -3.4 |
| i8,i8,i8,i8,i8,i8 | 256 | warm | 1.111x [1.111-1.111] | -1.8 |
| i8,i8,i8,i8,t5,i8 | 256 | cold | 1.165x [1.112-1.250] | -3.7 |
| i8,i8,i8,i8,t5,i8 | 256 | warm | 1.144x [1.115-1.174] | -3.1 |

loads 1.83 6.55 n 57
```

Notes:
- CHUNK 128 SUB 0 extra-seed pairs (lightly loaded box): cold 1.059x and 1.088x, warm 1.087x and 1.084x, consistent with seeds 1-3 and with the 10:46 note's warm 1.098x.
- The peak cut at CHUNK 128 rose from 1.569x (10:46) to 1.608x only because the reference capture no longer allocates a transposed f64 copy; that capture is harness overhead, so the serving peak is closer to the peak_pre column (1.70x at 128, 1.66x at 256).
- SUB 32 changes peak by -4 to +0 MB and slows both formats 1.11-1.24x in absolute terms; its better-looking ratios come from i8 slowing more, not from t5f getting cheaper. Drop sub-blocking.
- Spreads are wide on seeds 1-3 (box load up to 6.55); medians and seed pairs, not single runs, carry the verdict.

## Verdict

**Viable (memory).** Continuous batching with a 128-row prefill chunk per NB 8 decode step is the first configuration in this series where gu-only t5f keeps >= 1.5x lower whole-process peak (1.608x; 597 -> 371 MB) with decode within 1.1x of all-int8 i8sd on both temps (1.088x cold, 1.087x warm), max rel err 5.61e-07. CHUNK 256 also passes (1.51x at 1.04x) but sits right on the peak bar. The asked-for 32-row sub-block streaming is not worth it.

## Pair files this wave

- No pair or Quant Chief report reached this lane since the 10:46 note, so there are no pair files to link. The 18:46 MT push clone shows JuniorLLM main still at 9c9f024 (the 10:46 note), so no Trit Pack, Handshake or LLC push landed in the last 6 hours and there is no path overlap.

## Next question

Fix CHUNK 128 SUB 0 continuous batching and vary NB (4, 8, 16) with cold/warm: does gu-only t5f keep >= 1.5x lower peak at <= 1.1x i8sd decode phase across live-ask counts, and where does it break? Also check that the same holds when the admitted ask's prompt is shorter than 512 rows (B 256), so chunks run out mid-phase.

close: c8eb6b4ac705bfe6
