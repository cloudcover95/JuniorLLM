---
local: true
date: 2026-12-03
wave: "2026-12-03 05:50 fire (ran ~05:48–06:10 MT; no pair reports or Quant Chief item were passed to this run; quant builders idle; question taken from the 0245 next question)"
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: "viable (on memory only; new memory gain vs 0245, no speed gain). Porting base-3 5-trits/byte codes (t5sd, 1.6 bit/trit, 256x5 f32 LUT for prefill, per-step 243-entry table per 5-input group for decode) into the static-split chunked request at DW 8 cuts weights from 17.46 to 13.99 MB. At the question's 893,440 B/worker decode arena (7.15 MB total) peak total is 24.88 MB vs 89.41 MB for int8 + row-major K8V4 = 3.593x (1.109x below t4sd's 27.61 MB): decode becomes the peak phase because the down site's 243-entry table is 1.34 MB vs 0.56 MB for t4sd, so it misses the 24.5 MB / 3.6x bar by 0.38 MB. With the decode arena trimmed to 835,584 B/worker (6.68 MB total) peak total is 24.42 MB = 3.661x vs int8+K8V4 and 1.130x below t4sd, meeting the memory target. Speed does not improve: decode linear vs t4sd 0.994x (0.977-1.240) at 893k and 0.951x (0.943-1.312) at 836k; vs matched int8 1.293x (1.289-1.406) and 1.359x (1.222-1.445); request vs matched int8 1.266x and 1.278x (t4sd 1.317x in this run); targets <=1.2x missed. min cos 0.9999636 (same as t4sd and int8 with K8V4; the trits are identical), repeats bit-identical. 5-trit packing buys memory only (>=1.1x vs t4sd on peak, ~1.0x on speed)."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, end-to-end, request, chunked-prefill, decode, decode-linear, decode-arena, base3, five-trit-per-byte, t5sd, 1p6-bit, static-split, lut-gather, kv-cache, k8v4, head-major, single-task-attention, tracemalloc, peak-memory, int8-control, matched-baseline, numpy, numpy-floor, viable-memory, targets-missed]
---

# Porting base-3 5-trits/byte codes (t5sd, 1.6 bit/trit) into the static-split decode at DW 8 under the single-task 1024-key head-major K8V4 attention at C64: weights 13.99 vs 17.46 MB, peak total 24.42 MB at a 6.68 MB decode arena (3.66x below int8+K8V4, 1.13x below t4sd) or 24.88 MB at the 0245 7.15 MB arena (3.59x, misses 24.5 MB by 0.38 MB). Decode linear 0.95-0.99x of t4sd and 1.29-1.36x of matched int8; request 1.27-1.28x. New memory gain, no speed gain. Viable on memory only

Previous note: [[2026-12-03_0245_sweep-t4sd-decode-workers-dw-4-6-8-at-constant-7p15mb-decode-arena-single-task-1024-key-hs-k8v4-c64-peak-total-3p24x-vs-int8-k8v4-dw6-0p97x-dw4-0p72x-of-dw8-thread-count-doesnt-move-floor-viable-on-memory-only]]. It swept the t4sd decode worker count DW 4 / 6 / 8 at a constant ~7.15 MB total decode arena: peak total 27.59 MB vs 89.41 MB (3.240x) at every DW, decode linear 1.293x of matched int8 at DW 8 (DW 6 0.973x and DW 4 0.717x of DW 8), request ~1.22-1.27x, min cos 0.9999636, and recorded that thread count doesn't move the numpy floor. Its next question, used here: port base-3 5-trit-per-byte codes (243 <= 256 states; 2026-11-24_1051 measured them 1.25x faster than 2-bit T-MAC at B=1 in a standalone layer) into the t4sd static-split decode path ("t5sd") at DW 8 with ~7.15 MB total decode arena, keeping the single-task 1024-key head-major K8V4 attention and the matched single-task int8 control. Targets: peak total <=24.5 MB (>=3.6x vs int8+K8V4), decode linear and request <=1.2x matched int8, min cos >=0.999; if t5sd is <1.1x better than t4sd, record it as memory-only. No earlier note in this chunked-request series (0306-0245) used 5-trit codes, so this is not a repeat.

## Question

Same workload as 0306/0545/1048/0542/1041/1447/1841/0245: one full bitnetd layer (qkv 3840x2560, o 2560x2560, gate/up 13824x2560, down 2560x6912, GQA 20 q / 5 kv heads x 128), 1024-token prefill in 64-token causal chunks plus 256 single-token decode steps, W 8 pool for prefill and attention, in-place layer, K8V4 cache (8-bit keys g64, 4-bit values g32) head-major, single-task decode attention with a 1024-key shared scratch (the 1447 layout), f64 reference. Only the weight code changes: t5sd stores ONE uint8 base-3 code per 5 trits (code = sum (t_k + 1) 3^k, 0..242) and nothing else; t4sd stores one uint8 per 4 trits (0..80). Questions:
- Does t5sd reach peak total <=24.5 MB (>=3.6x vs int8+K8V4) at the 0245 decode arena (893,440 B x 8)?
- Does t5sd's 20% fewer gathers per row (i/5 vs i/4 groups) bring decode linear and request to <=1.2x matched int8, and is it >=1.1x faster than t4sd?
- Is the error unchanged (same trits, min cos >=0.999)?

## Method

- Code: rq16.py = rq15.py (0245, byte-identical to 1447/1841; sha256 prefix 4abadfa21c9ecfe8) plus a "t5sd" format (rq16.py sha256 prefix 786e0b001be35d8f; the RQ16 header in the script lists every change). Same weights (same seed, same trits), same scales, same f64 reference, tracemalloc and timing. All t4sd and i8sd code paths are unchanged; t4sd and int8 run in the same process and rounds as t5sd for a matched comparison.
- Encoding: c5 (o, ceil(i/5)) uint8. The down site (i 6912 = 5 x 1382 + 2) pads each row with 3 zero trits (digit 1) to 1383 groups; the script asserts LUT5F[c5] reproduces the trits exactly and the pad columns are 0. Weight bytes counted: c5 + per-row f32 scales + LUT5F (256 x 5 f32 = 5,120 B; rows 243..255 are 0 and never indexed) = 13,991,424 B vs t4sd 17,459,472 B (c4 + scales + 81x4 LUT) and int8 69,559,296 B.
- Prefill: the t4ov tile kernel with K = 5: per (56-row tile, 512-group block) copyto(c5 -> intp placed in bytes [12rg, 20rg) of the 56 x 2560 f32 tile), take(LUT5F, axis 0, out=tile) (write k covers bytes 20k..20k+20, so it only overwrites indices m <= k already read), then X[:, 5j0:min(5j1, i)] @ tile[:, :ncols].T. 56 x 512 x 20 B = 573,440 B per worker, the same prefill arena bytes as t4sd's 56 x 640 x 16 B. The down site's last block (359 groups, 1795 cols) is sliced to the 1792 real columns.
- Decode: same static split, chunk plan and 3 numpy calls per chunk as t4sd: per step and site, T = (x_pad.reshape(-1, 5) @ LUT5F[:243].T) (243 f32 per 5-input group: 497,664 B at i 2560, 1,344,276 B at i 6912, vs t4sd 207,360 / 559,872 B), then per chunk np.add(c5 rows, 243 g, out=intp view), np.take(T, out=f32 view aliased over the index front), np.dot(gb, ones, out=y rows). R = dbytes // (groups x 8) rows per chunk.
- Chunk plan (per worker per decode step at DW 8):

| config | decode arena B/worker (total) | groups (2560-wide / down) | rows per chunk (2560-wide / down) | qkv | o | gate-up | down | chunks per worker per step | numpy calls per worker per step |
|---|---|---|---|---|---|---|---|---|---|
| t4sd a893k (0245 DW 8) | 893,440 (7,147,520) | 640 / 1728 | 174 / 64 | 3 | 2 | 10 | 5 | 20 | 60 |
| t5sd a893k (question config) | 893,440 (7,147,520) | 512 / 1383 | 218 / 80 | 3 | 2 | 8 | 4 | 17 | 51 |
| t5sd a836k (trimmed to fit 24.5 MB) | 835,584 (6,684,672) | 512 / 1383 | 204 / 75 | 3 | 2 | 9 | 5 | 19 | 57 |

- Exploratory smoke run (XSEED 9, ROUNDS 1, 05:50 MT, same configs minus a836k): t5sd a893k peak total 24.88 MB with decode as the peak phase (pk_dc 10.89 vs pk_pf 10.06 MB). The +0.78 MB over t4sd's decode peak is exactly the larger down table (1,344,276 - 559,872 = 784,404 B). To meet 24.5 MB without changing the kernel, the a836k config trims the decode arena by 57,856 B/worker (463 KB total); both t5sd configs were then run in the main run.
- Configs: i8sd_kv84 row-major d256 (the memory baseline used since 1048: "int8 + K8V4"); i8sd_kv84hs d1024 (the matched int8 control: same single-task attention layout, DW 8); t4sd_kv84hs d1024 pf56x640 a893k DW 8 (the 0245 config, within-run baseline); t5sd_kv84hs d1024 pf56x512 a893k DW 8 (the question config); t5sd a836k DW 8. The f32-cache i8sd control from 0245 was dropped (its error and attention are unchanged code).
- Main run: XSEED 1/2/3, ROUNDS 3 each, rotated order, one warm-up per config.
- Memory: tracemalloc peak per phase, plus weights (codes + scales + LUT), plus KV bytes (K8V4 1,382,400 B). Time: wall clock per request, per decode linear phase (dc_lin) and per decode attention phase (dc_att). Each value is the median of rounds within a run; ratios are the median of the 3 per-run ratios, with lo-hi.
- Error: max abs, rel and cos vs the float64 reference over all 1280 rows, plus a repeat-identity check.
- python3 + numpy only, OPENBLAS_NUM_THREADS=1, no network, nothing bound. Box load from other agents was 3.3-4.8 for the whole main run (05:51-05:58 MT); run 2's t4sd rounds were hit hardest (2147 ms decode linear vs 1621-1809 in runs 1 and 3). Use the within-run ratios and the two steadier runs.

Command:

```
cd /workspace/bench0550_1203; for s in 1 2 3; do CFG="$(cat cfg.txt)" OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s python3 rq16.py run$s.json > run$s.txt 2> run$s.err; done
```

cfg.txt:

```
{"i8sd_kv84_p64_d256_C64": ("i8sd", 64, 0, 0), "i8sd_kv84hs_p64_d1024_C64": ("i8sd", 64, 0, 0), "t4sd_kv84hs_p64_d1024_pf56x640_a893k_w8_C64": ("t4sd", 64, 56, 640, 893440, 8, 1, "dot"), "t5sd_kv84hs_p64_d1024_pf56x512_a893k_w8_C64": ("t5sd", 64, 56, 512, 893440, 8, 1, "dot"), "t5sd_kv84hs_p64_d1024_pf56x512_a836k_w8_C64": ("t5sd", 64, 56, 512, 835584, 8, 1, "dot")}
```

## Results (main run, 3 seeds x 3 rounds; ratios are the median [lo-hi] of per-run ratios)

| config | decode arena B/worker (total) | rows/chunk (2560-wide / down) | chunks/worker/step (qkv+o+gu+down) | weights MB | peak total MB (med) | peak phase | pk_pf / pk_dc MB | x vs int8+K8V4 row-major (med [lo-hi]) | x vs t4sd (peak) | request ms med | request x matched int8 (med [lo-hi]) | request speedup vs t4sd (med [lo-hi]) | decode lin ms med [lo-hi] | dec lin x matched int8 (med [lo-hi]) | dec lin speedup vs t4sd (med [lo-hi]) | prefill ms med | decode att ms med | min cos | max rel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i8sd_kv84_p64_d256_C64 | - | - | - | 69.56 | 89.41 | prefill | 19.85 / 18.28 | 1.000x [1.000-1.000] | 0.309x | 2206 | 1.075x [0.995-1.156] | 1.146x [1.139-1.453] | 1198 [1150-1319] | 0.947x [0.859-1.001] | 1.372x [1.353-1.867] | 380 | 650 | 0.9999636 | 0.0819 |
| i8sd_kv84hs_p64_d1024_C64 | - | - | - | 69.56 | 89.26 | prefill | 19.71 / 16.67 | 1.002x [1.001-1.002] | 0.309x | 2102 | 1.000x [1.000-1.000] | 1.317x [1.232-1.445] | 1317 [1265-1339] | 1.000x [1.000-1.000] | 1.374x [1.281-1.603] | 400 | 401 | 0.9999636 | 0.0819 |
| t4sd_kv84hs_p64_d1024_pf56x640_a893k_w8_C64 | 893,440 (7,147,520) | 174 / 64 | 3+2+10+5 = 20 | 17.46 | 27.61 | decode/prefill | 10.15 / 10.11 | 3.240x [3.237-3.243] | 1.000x | 2769 | 1.317x [1.232-1.445] | 1.000x [1.000-1.000] | 1809 [1621-2147] | 1.374x [1.281-1.603] | 1.000x [1.000-1.000] | 525 | 421 | 0.9999636 | 0.0819 |
| t5sd_kv84hs_p64_d1024_pf56x512_a893k_w8_C64 | 893,440 (7,147,520) | 218 / 80 | 3+2+8+4 = 17 | 13.99 | 24.88 | decode | 10.10 / 10.89 | 3.593x [3.593-3.594] | 1.109x | 2711 | 1.266x [1.235-1.352] | 0.997x [0.974-1.141] | 1731 [1630-1852] | 1.293x [1.289-1.406] | 0.994x [0.977-1.240] | 557 | 421 | 0.9999636 | 0.0819 |
| t5sd_kv84hs_p64_d1024_pf56x512_a836k_w8_C64 | 835,584 (6,684,672) | 204 / 75 | 3+2+9+5 = 19 | 13.99 | 24.42 | decode | 10.13 / 10.43 | 3.661x [3.661-3.663] | 1.130x | 2622 | 1.278x [1.190-1.369] | 0.964x [0.962-1.215] | 1719 [1635-1903] | 1.359x [1.222-1.445] | 0.951x [0.943-1.312] | 510 | 410 | 0.9999636 | 0.0819 |

identical (bit-repeatable): True ; max rel (all configs, K8V4): 0.0819 ; min dcos_dec 0.9999771 ; max dmae 0.005903
decode linear gap t4sd_kv84hs_p64_d1024_pf56x640_a893k_w8_C64: +492 ms [356-808] vs matched int8
decode linear gap t5sd_kv84hs_p64_d1024_pf56x512_a893k_w8_C64: +392 ms [365-535] vs matched int8
decode linear gap t5sd_kv84hs_p64_d1024_pf56x512_a836k_w8_C64: +454 ms [297-586] vs matched int8
numpy 2.5.4 cpus 8 load0 [3.32, 4.03, 4.46] load1 [4.29, 4.76, 3.9]
weights B: t4sd 17459472 t5sd 13991424 i8sd 69559296 ; kv B K8V4 1382400

Per-run decode linear ms (median of 3 rounds) and t4sd / t5sd ratio:

| run (XSEED) | matched int8 | t4sd a893k | t5sd_kv84hs_p64_d1024_pf56x512_a893k_w8_C64 | t5sd_kv84hs_p64_d1024_pf56x512_a836k_w8_C64 | t4sd / 893k | t4sd / 836k |
|---|---|---|---|---|---|---|
| 1 | 1317 | 1809 | 1852 | 1903 | 0.977x | 0.951x |
| 2 | 1339 | 2147 | 1731 | 1635 | 1.240x | 1.312x |
| 3 | 1265 | 1621 | 1630 | 1719 | 0.994x | 0.943x |

## Verdict

**Viable on memory only. New memory gain vs 0245 (peak total 27.59 -> 24.42 MB, 3.24x -> 3.66x vs int8+K8V4), no speed gain.** Packing 5 trits per byte cuts the weight stream by 3.47 MB (13.99 vs 17.46 MB, 1.248x), but in this numpy kernel it does not make decode linear faster, and the bigger 243-entry table moves the peak into decode.
- **Memory:**
  - t5sd at the question's arena (893,440 B x 8 = 7.15 MB): peak total **24.88 MB = 3.593x** vs int8+K8V4 (89.41 MB) and **1.109x** below t4sd (27.61 MB in this run). Decode is now the peak phase (10.89 MB vs prefill 10.10 MB) because the down site's per-step table is 1,344,276 B vs 559,872 B for t4sd (+784,404 B, exactly the decode-peak rise). Misses the <=24.5 MB / >=3.6x bar by 0.38 MB.
  - t5sd with the decode arena trimmed to 835,584 B x 8 = 6.68 MB: peak total **24.42 MB = 3.661x** vs int8+K8V4 and **1.130x** below t4sd. **Meets** the <=24.5 MB / >=3.6x target. The decode phase is still the peak (10.43 vs 10.13 MB) but only by 0.3 MB.
  - Prefill peak is unchanged (10.10-10.13 MB vs t4sd 10.15): the 56 x 512 x 20 B t5 prefill tile is the same 573,440 B per worker as t4sd's 56 x 640 x 16 B.
- **Decode linear vs t4sd (the question's >=1.1x test):** t5sd a893k **0.994x** [0.977-1.240], a836k **0.951x** [0.943-1.312]. Not >=1.1x, so by the question's rule 5-trit packing buys memory only here. The two steadier runs (1 and 3) give 0.977x / 0.994x and 0.951x / 0.943x; run 2's high values come from a load spike on its t4sd rounds (2147 ms vs 1621-1809 ms in runs 1 and 3). Fewer gathers per row (i/5 vs i/4 groups, 17 vs 20 chunks per worker per step) are cancelled by a 3x bigger table (243 vs 81 f32 per group: 498 KB / 1.34 MB per site instead of 207 / 560 KB), which is worse for cache, plus a 3x bigger per-step table build. 2026-11-24_1051's 1.25x win at B=1 was a standalone layer with a different kernel. It does not carry over to this static-split gather.
- **Decode linear vs matched single-task int8 (1317 ms median):** t5sd a893k **1731 ms = 1.293x** [1.289-1.406], +392 ms; a836k **1719 ms = 1.359x** [1.222-1.445], +454 ms; t4sd in this run 1809 ms = 1.374x [1.281-1.603] (0245: 1.293x). Target <=1.2x **missed**.
- **Request vs matched int8 (2102 ms):** t5sd a893k **1.266x** [1.235-1.352], a836k **1.278x** [1.190-1.369], t4sd 1.317x [1.232-1.445]. Target <=1.2x **missed** (only one a836k run reached 1.190x). Request speedup vs t4sd 0.997x / 0.964x in the median. Prefill is the same within noise (510-557 vs 525 ms).
- **Error:** min cos **0.9999636** for every config (target >=0.999 **met**), max rel 0.0819 (K8V4 quantization), min decode-row delta cos 0.9999771, max delta mae 0.0059. Same trits, so t5sd matches t4sd and int8 to float rounding. Repeats are bit-identical.
- **Decode attention** is unchanged (410-421 ms vs 401 ms matched int8).
- **Is there a new gain vs 0245?** Yes, on memory only: matched peak total goes from 3.240x to 3.661x vs int8+K8V4 (24.42 vs 27.59 MB, 1.13x smaller). That clears the 1.1x memory-only threshold. On speed there is no gain: decode linear stays at the ~1.3x-of-int8 numpy floor recorded in 1841 and 0245. The ternary-vs-int8 verdict is still "viable" only because of the >=1.5x memory win (now 3.66x), not speed.
- **Worth pinging?** Not as a speed result. Worth a line in the digest as a memory step: 24.42 MB peak total (3.66x) at unchanged error, with the 6.68 MB decode-arena caveat.

## Pair files this wave

No Trit Pack or Winsor pair reports and no Quant Chief item were passed to this run. The quant builders have been idle, and there are no new pair files to link. The question is the 0245 next question, and roadmap_item is reused from 0245. JuniorLLM HEAD at clone was b916c0e, the 0245 vault note (cloudcover95, pushed 02:56 MT). Nothing has landed on JuniorLLM since then, and 0245 checked the 6 hours before it (only 1e1685f, rails/surfaceset2). No Trit Pack, Handshake or LLC commit touched junior_osai/vault/findings in the last 6 hours.

## Next question

Single-stream numpy decode linear now sits at ~1.3x of int8 whatever we change: the arena (1841), the worker count (0245) and the code width (this note). The per-weight costs are the index build, the gather and the reduce, and none of them amortize at B=1. Run multi-stream decode inside this chunked request. Use B = 2 / 4 independent requests (each with its own 1024-token prefill and head-major K8V4 cache), then decode their 256 steps in lockstep. The t5sd decode builds the c5 + 243g index ONCE per chunk and gathers B-wide rows from a per-step (ng*243, B) table (np.take axis 0 into an r x ng x B view, then a reduce over ng). The matched int8 control does one (r, i) @ (i, B) sgemm per chunk. Keep the 6.68 MB t5sd decode arena or size it so peak total stays <=24.5 MB + (B-1) x K8V4 cache bytes. Targets: per-token decode linear <=1.2x of matched int8 at the same B, aggregate tok/s vs B=1, peak total >=3.5x vs int8+K8V4 at the same B, min cos >=0.999. If B=4 doesn't bring t5sd decode linear to <=1.2x of int8, record the numpy floor as B-independent.

## Script (rq16.py; rq15.py from 0245 + the t5sd format; config comes from CFG)

```python
#!/usr/bin/env python3
"""RQ16 (bench0550_1203, derived from bench0245_1203 rq15.py; everything identical except a new weight format "t5sd"):
  t5sd = base-3 5-trits/byte codes (3^5 = 243 <= 256 states, 1.6 bit/trit): c5 (o, ceil(i/5)) uint8, code = sum (t_k + 1) * 3^k, k = 0..4;
  the down site (i = 6912 = 5 x 1382 + 2) pads each row with 3 zero trits (digit 1) to 1383 groups (6915 cols). Weights are ONLY c5 + g
  (no 4-trit copy is counted or used). LUT5F = 256 x 5 f32 (5,120 B, rows 243..255 = 0, never indexed), counted in peak like LUT4F.
  prefill: same t4ov tile kernel with K = 5: per (P-row tile, GP-group block) copyto(c5 -> intp in bytes [12rg, 20rg) of the P x 5GP f32 tile)
           then take(LUT5F, axis 0, out=tile) (write k = bytes 20k..20k+20 only overlaps index m <= k), X[:, 5j0:min(5j1, i)] @ tile[:, :ncols].T;
           GP 512 groups x 56 rows x 20 B = 573,440 B per worker, the same prefill arena bytes as t4sd's 56 x 640 x 16
  decode : same static split / chunk plan / 3 numpy calls per chunk as t4sd: per step and site T = (x_pad.reshape(-1, 5) @ LUT5F[:243].T)
           (243 f32 per 5-input group: 498 KB at i 2560, 1.34 MB at i 6912 vs t4sd 81-entry 207 / 560 KB), add(c5, 243 g, out=intp),
           take(T, out=f32 aliased over the index front), dot(gb, ones) straight into y; R = dbytes // (groups x 8) rows per chunk
  config tuple ("t5sd", C, P, GP, dbytes, DW, split, red) like t4sd.
RQ15 (bench1447_1202, derived from bench1041_1202 rq14.py; everything identical except one decode-attention option):
  config name "_kv84hs" = the rq14 head-major K8V4 cache (same alloc / append / prefill attention: 5 per-head pool tasks with 64-key tiles), but
  DECODE (n == 1) attention runs all 5 kv heads in ONE task on the calling thread (no pool dispatch per step): heads are processed sequentially
  through a single shared TK x HD f32 scratch (K tile dequant, scores, V tile dequant into the same buffer), allocated once per decode step, so a
  1024-key tile costs 512 KB total instead of 5 x 512 KB. att84hs_dec reuses att84hm_head math and op order exactly (buf passed in).
RQ14 (bench1041_1202, derived from bench0542_1202 rq13.py = rq12.py; everything identical except the K8V4 cache layout option):
  config name "_kv84hm" = head-major K8V4 cache: K (KVH, NT, HD) int8, KS (KVH, NT, 2), V (KVH, NT, HD/2) uint8, VS (KVH, NT, 4); append writes
  the chunk's tokens transposed into each head's contiguous run; attention att84hm_head reads contiguous tiles and uses ONE TK x HD f32 scratch per
  head task (K tile dequant, scores, then the V tile is dequantized into the same buffer), so a 512-key tile costs the same scratch bytes as the
  row-major 256-key tile (separate K and V scratch); the V take uses mode="clip" (uint8 codes always < 256), because numpy buffers out= through a
  full temporary when mode="raise" (sweep 1: that temp put the hm d512 decode peak at 11.76 MB). "_kv84" without "hm" = rq13 row-major path, byte-identical code.
RQ12 (bench1048_1201, derived from bench0545_1201 rq11.py; same weights, seeds, f64 reference, tracemalloc and timing, same in-place layer_ip,
same i8sd / t4sd weight kernels): matched K8V4 KV cache on BOTH the int8 static-split baseline (i8sd) and the ternary t4sd path.
  K8 = int8 keys for every token, symmetric absmax/127 per (token, kv head, 64-dim group), f32 scales (136 B per token-head)
  V4 = 4-bit values for every token, symmetric absmax/7 per (token, kv head, 32-dim group), levels -7..7 stored +8 as nibbles,
       byte j = dims 2j (lo) / 2j+1 (hi), f32 scales (80 B per token-head); f32 cache 1024 B per token-head -> 1,382,400 vs 6,553,600 B at 1280 tokens
  quantized on append (per chunk / step, in the attention phase); attention = per-kv-head pool task (5 tasks), online softmax over key tiles of TK
  keys: K tile -> f32 scratch (int8 * group scale, one ufunc into a preallocated per-task buffer), V tile -> take(LUT2 256x2) * group scale,
  scores for all n x 4 GQA query rows of that head at once, causal -inf only on tiles that reach p0; decode the same with n = 1
  config name suffix "_kv84" selects the K8V4 cache, otherwise the f32 cache + rq11 attention (unchanged)
RQ11 (bench0545_1201, derived from bench0245_1201 rq10.py; same weights, seeds, f64 reference, tracemalloc and timing, same in-place layer_ip,
same t4ov prefill kernels, same i8ip / i8sd / t4sd configs): 8-trit, 16-bit pair-code LUT decode.
  pair code = c4.view(uint16) of the SAME 4-trit uint8 codes (byte 2p = lo group, byte 2p+1 = hi group: code = lo + 256*hi, no re-encode, no new
  weight bytes, prefill unchanged); pair table entry = T4[2p][lo] + T4[2p+1][hi], 3 pairs packed per 81 x 256 f32 slab (82,944 B, 27.6 KB/pair),
  index = code + 81*(p%3) + 20736*(p//3) relative to the block's first pair, built by one broadcast np.add per worker per block
  - "t8k" (K-split, private tables): worker w owns an even share of the site's PAIRS, walks it in sub-blocks of GB pairs, builds the sub-block's
    table in its own buffer, gathers all o rows in chunks of <= R = dbytes // (GB*8) rows (add / take / dot-sgemv, + iadd after the first
    sub-block) into its own o-length partial; the main thread sums the W partials (one pool.map, no barrier)
  - "t8p" (row-split, shared table): the 0306 next-question design: all workers share ONE table per group block of GB pairs (slabs built in parallel),
    threading.Barrier between build and gather (and after gather: single buffer), each worker gathers its static row share of that block
  - sites "gu" = only the 13824-row gate/up site uses the pair LUT (o >= 3500 is where a 6561-entry build per pair can amortize), other sites t4sd;
    "all" = every decode site
  config tuple ("t8k"|"t8p", C, P, GP, dbytes, DW, split, red, GB, sites); tables / partials allocated after the phase split, like the decode arenas
RQ10 (bench0245_1201, derived from bench1845_1130 rq9.py; same weights, seeds, f64 reference, tracemalloc and timing, same in-place layer_ip,
same t4ov prefill kernels): fewer numpy calls per decode step ("t4sd" = static-split decode):
  - each decode worker gets ONE contiguous, even share of a site's output rows (no 128-row round-robin tasks, no idle tail workers),
    walked in near-equal chunks of <= R rows, R = per-worker decode bytes // (groups x 8)  (always full width: down 1728 groups too, R 47 at 655,360 B)
  - per chunk exactly 3 numpy calls: add(codes, off, out=intp) ; take(T, out=f32 aliased over the index front) ; reduce straight into y[a:b]
    (reduce = dot(gb, ones) BLAS sgemv, or sum(axis 1) for the "sum" control)
  - the per-row scale (y *= g), the residual add (x2 += y) and silu(gate)*up run ONCE per site in the main thread on the whole vector
    (gate and up are one 13824-row site), instead of per tile inside the workers
  - split=1: phase-split arenas (prefill arenas are freed before decode, decode arenas allocated after), so decode may use more bytes per worker
    while the decode peak stays under the prefill peak; DW = decode worker count (separate pool when DW != 8)
  - "i8sd": int8 control with the same static split / one-call-per-chunk dot / main-thread scale, chunks sized to the SAME per-thread
    64 x F f32 arena i8ip uses (R 172 rows for 2560-wide inputs, 64 for down); prefill unchanged from i8ip
  - "t4sx": same static split, but decode expands codes to f32 rows (copyto u8 -> intp in the back half, take(LUT4F, axis 0)) and does one BLAS
    sgemv per chunk (the int8 recipe with a 4-trit code; 16 B scratch per group-row, so R = dbytes // (groups x 16))
  config tuples ("t4sd"|"t4sx", C, P, GP, dbytes, DW, split, red) and ("i8sd", C, 0, 0)
RQ9 (bench1845_1130, derived from bench1448_1130 rq8.py; same weights, seeds, f64 reference, tracemalloc and timing, same in-place layer_ip):
aliased-scratch ("t4ov") kernels to do more work per numpy call at the same arena:
  decode : per (R-row task, G-group block) add(codes, off, out=intp R x G) then take(T, out=f32 view over the FRONT of that same intp buffer)
           (out element k = bytes 4k..4k+4, index k = 8k..8k+8: every written byte belongs to an index already read) -> 8 B / group-row instead of 12,
           so a 5.25 MB arena holds a full-width 128 x 640 block (qkv/o/gate/up: one add + one take + one sum per 128 rows, no acc)
  prefill: per (P-row tile, G-group block) copyto(codes -> intp in the BACK half of the P x 4G f32 tile) then take(LUT4F, axis=0, out=tile)
           (write k = 16k..16k+16 only overlaps index m <= k) -> 16 B / group-row instead of 24, so 64 x 640 is full width
  U>0    : gate/up codes stored row-stacked in 2U-row pairs [gate kU:(k+1)U ; up kU:(k+1)U] (same bytes, replaces the gu layout), decode does
           one add/take/sum over the 2U-row pair (the stacked gate+up candidate); U=0 keeps separate gate and up R-row tiles
  config tuple ("t4ov", C, P, R, GP, GD, U); arena per worker max(P*GP*16, R*GD*8) + 2*max(R,2U)*4
RQ8 (bench1448_1130, derived from bench1041_1130 rq7.py; same weights, seeds, f64 reference, tracemalloc and timing):
group-blocked ("gb") kernels inside the same in-place layer_ip: the input dimension is split into group blocks (G groups = 4G columns);
  t4gb decode : per (R-row task, group block) add(codes, off) -> R x G intp, take(T) -> R x G f32, row-sum accumulated in place into an R-float acc
                (no full-width R x i/4 intp tile; arena R x G x 12 B instead of R x i/4 x 12 B)
  t4gb prefill: per (P-row tile, group block) copyto(codes -> P x G intp) + take(LUT4F) -> P x 4G f32, X[:, block] @ tile.T accumulated into the
                n x P output (K-blocked GEMM), so the prefill f32 tile also shrinks to P x 4G
  i8gb        : int8 control with the same K-blocking (int8 rows -> P x 4G / R x 4G f32 tile), to show what int8 gets from the same trick
  config tuple ("t4gb"|"i8gb", C, P, R, GP, GD); one per-worker byte arena shared by both phases
  (np.take with a uint32/int32 index was measured first in micro.py: it allocates a hidden full-size intp cast (885,064 B for a 64 x 1728 index) and runs
   ~1.6x slower than an intp index, so a narrow index dtype does not shrink the peak; not used)
RQ7 (bench1041_1130, derived from bench0241_1130 rq5.py): in-place shared layer ("ip") for both int8 and t4l at C 64 / C 32.
New in RQ7 (layer_ip, used by configs whose fmt ends in "ip"; weight kernels unchanged except the fused gate/up tile):
  rms_ip   : row sum-of-squares via einsum (no x*x temp), one output buffer
  attention: (kv head, QB=8-query-row block) tasks write straight into one preallocated att buffer; scores only over keys < p0+r1,
             causal mask = in-place add of a precomputed 64x64 f32 strict-upper -inf tile on the last block only (no f64 np.where mask)
  gate/up  : fused tile kernel: per F-row tile expand gate rows -> yg, expand up rows -> yu (same arena), z[:, a:b] = silu(yg)*yu in tile
             (the 2F-wide gu output and its full-width silu temporaries are never materialized; decode likewise per tile)
  residual : o output gets x added in place; down accumulates straight into x2 (acc= path, no separate down output), qkv / att / rms buffers dropped as soon as consumed
Base RQ5 doc follows.
RQ5 (bench0241_1130, derived from bench1848_1129 rq4.py): lean-scratch t4h ("t4l") vs t4h as-is vs int8 at C 32 / C 64.
RQ4 base: chunked request = 1024-token prefill in C-token causal chunks against a growing f32 KV cache + 256 B 1
decode steps, full bitnetd layer (D 2560, F 6912, 20 q / 5 kv heads x 128, no RoPE): rms -> qkv -> KV append -> causal GQA softmax
attention -> o -> rms -> gate/up -> silu*u -> down, W 8 thread pool, 64-row tiles round-robin, per-worker 64-row f32 arena.
Configs (only the weight kernels differ; attention/rms/silu/KV code is shared):
  i8   : int8 Q, prefill int8 tile -> f32 arena -> X @ s.T ; decode int8 tile -> f32 -> dot           (int8 control)
  u16  : P16 8-trit uint16 codes, prefill take(6561x8 f32 LUT) into arena -> X @ s.T ; decode same take -> dot (u16ft; 10:40 path)
  t4h  : ONE uint8 4-trit code copy, prefill take(81x4 f32 LUT) into arena -> X @ s.T ;
         decode T-MAC tm4: per-token 81-entry f32 table per 4-activation group, gather(codes + 81 g) . sum(1)     (new)
  t4lip_pP[sS]dD[sSD] : t4l kernels inside layer_ip; optional SD-row decode sub-blocks inside each D-row decode task (arena max(P*F*4 + S*F*2, SD*F*3) B)
  t4l_pP[sS]dD : same uint8 code copy and math as t4h, but ONE preallocated per-worker byte arena (max(P*F*4 + S*F*2, D*F*3) B, S=P if absent)
         reused by both phases, P-row prefill tiles, D-row decode tiles, per-site typed views built once per call, worker index passed in:
         prefill: per S-row sub-block copyto(uint8 codes -> intp view) + take(LUT4F, mode=clip, out=f32 view), then X @ s.T (no hidden intp cast);
         decode add(codes, off, out=intp view) + take(T, out=f32 view) + sum(1, out=y) (no per-tile temporaries)
python3 + numpy only, no network, nothing bound.  Usage: OPENBLAS_NUM_THREADS=1 XSEED=s python3 rq11.py out.json"""
import os, sys, json, time, tracemalloc, threading
import numpy as np
from concurrent.futures import ThreadPoolExecutor
pc = time.perf_counter
D, F, QH, KVH, HD = 2560, 6912, 20, 5, 128; KVD = KVH * HD; G_ = QH // KVH; SC = np.float32(1.0 / np.sqrt(HD))
P_LEN, N_DEC = 1024, 256; NT = P_LEN + N_DEC
W = 8; RT = 64; ROUNDS = int(os.environ.get("ROUNDS", "3")); seed = int(os.environ.get("XSEED", "1"))
SITES = dict(qkv=(D + 2 * KVD, D), o=(D, D), gu=(2 * F, D), down=(D, F))
P3 = 3 ** np.arange(8, dtype=np.int64)
LUT8F = np.ascontiguousarray(((np.arange(6561)[:, None] // P3[None, :]) % 3 - 1).astype(np.float32))   # 6561x8 f32 209,952 B
LUT4F = np.ascontiguousarray(((np.arange(81)[:, None] // P3[None, :4]) % 3 - 1).astype(np.float32))    # 81x4 f32 1,296 B
LUT5F = np.ascontiguousarray(np.where(np.arange(256)[:, None] < 243, (np.arange(256)[:, None] // P3[None, :5]) % 3 - 1, 0).astype(np.float32))   # RQ16 256x5 f32 5,120 B
rng = np.random.default_rng(1234); M = {}
for k, (o, i) in SITES.items():
    t = rng.integers(-1, 2, size=(o, i), dtype=np.int8); g = (rng.random(o).astype(np.float32) * 0.02 + 0.01)
    c8 = ((t.reshape(o, i // 8, 8).astype(np.int64) + 1) * P3).sum(-1).astype(np.uint16)
    c4 = ((t.reshape(o, i // 4, 4).astype(np.int64) + 1) * P3[:4]).sum(-1).astype(np.uint8)
    assert np.array_equal(LUT8F[c8].reshape(o, i).astype(np.int8), t) and np.array_equal(LUT4F[c4].reshape(o, i).astype(np.int8), t)
    n5 = -(-i // 5); tp = np.zeros((o, n5 * 5), np.int64); tp[:, :i] = t
    c5 = ((tp.reshape(o, n5, 5) + 1) * P3[:5]).sum(-1).astype(np.uint8); del tp
    assert c5.max() < 243 and np.array_equal(LUT5F[c5].reshape(o, -1)[:, :i].astype(np.int8), t) and not LUT5F[c5].reshape(o, -1)[:, i:].any()
    M[k] = dict(Q=t, g=g, c8=c8, c4=c4, c5=c5, o=o, i=i)
OFF5 = {i: (np.arange(-(-i // 5), dtype=np.int64) * 243) for i in (D, F)}; ONES5 = {n: np.ones(n, np.float32) for n in (D // 5, -(-F // 5))}
OFF4 = {i: (np.arange(i // 4, dtype=np.int64) * 81) for i in (D, F)}
pool = ThreadPoolExecutor(W); _s = {}; _tl = threading.local()
def arena(i):
    a = getattr(_tl, "a", None)
    if a is None or id(a) not in _s: a = np.empty(RT * F, np.float32); _s[id(a)] = a; _tl.a = a
    return a[:RT * i]
def run(fn, o, rt=RT):
    tl = [(r, min(r + rt, o)) for r in range(0, o, rt)]; parts = [tl[w::W] for w in range(W)]
    list(pool.map(lambda p: [fn(a, b) for a, b in p], parts))
def expand(fmt, m, a, b, s):  # write rows a:b of the weight as f32 into s (b-a, i)
    if fmt in ("i8", "i8ip", "i8sd"): np.copyto(s, m["Q"][a:b], casting="unsafe")
    elif fmt == "u16": np.take(LUT8F, m["c8"][a:b], axis=0, out=s.reshape(b - a, -1, 8), mode="clip")
    else: np.take(LUT4F, m["c4"][a:b], axis=0, out=s.reshape(b - a, -1, 4), mode="clip")
def lin_pf(fmt, m, X, acc=None):        # X (n, i) -> (n, o); acc: accumulate in place into acc (residual) instead of a new Y
    n = X.shape[0]; Y = np.empty((n, m["o"]), np.float32) if acc is None else acc; i = m["i"]
    def f(a, b):
        s = arena(i)[:(b - a) * i].reshape(b - a, i); expand(fmt, m, a, b, s)
        if acc is None: Y[:, a:b] = (X @ s.T) * m["g"][a:b]
        else: Y[:, a:b] += (X @ s.T) * m["g"][a:b]
    run(f, m["o"]); return Y
def lin_dc(fmt, m, X, acc=None):        # X (1, i) -> (1, o)
    x = X[0]; y = np.empty(m["o"], np.float32) if acc is None else acc[0]; i = m["i"]
    if fmt == "t4h":
        T = (x.reshape(-1, 4) @ LUT4F.T).astype(np.float32).ravel(); off = OFF4[i]
        def f(a, b): y[a:b] = np.take(T, m["c4"][a:b] + off[None, :]).sum(1) * m["g"][a:b]
    else:
        def f(a, b):
            s = arena(i)[:(b - a) * i].reshape(b - a, i); expand(fmt, m, a, b, s)
            if acc is None: y[a:b] = (s @ x) * m["g"][a:b]
            else: y[a:b] += (s @ x) * m["g"][a:b]
    run(f, m["o"]); return y[None, :]
LEAN = {}   # lean config: p/d tile rows, nb per-worker arena bytes, A = list of W per-worker uint8 arenas (allocated inside the request)
def lbytes(rtp, rtd, S, SD=None): return max(rtp * F * 4 + S * (F // 4) * 8, (SD or rtd) * (F // 4) * 12)
def run_w(fn, o, rt):   # worker w gets tiles w, w+W, ... and its own arena index
    tl = [(r, r + rt) for r in range(0, o, rt)]; parts = [tl[w::W] for w in range(W)]
    list(pool.map(lambda w: [fn(a, b, w) for a, b in parts[w]], range(W)))
def lin_pf_l(fmt, m, X, acc=None):
    n = X.shape[0]; Y = np.empty((n, m["o"]), np.float32) if acc is None else acc; i = m["i"]; r = LEAN["p"]; S = LEAN["S"]; ng = i // 4; c4 = m["c4"]; g = m["g"]
    V = [(A[:r * i * 4].view(np.float32).reshape(r, ng, 4), A[r * i * 4:r * i * 4 + S * ng * 8].view(np.intp).reshape(S, ng)) for A in LEAN["A"]]
    def f(a, b, w):
        s3, ib = V[w]
        for k in range(0, r, S): np.copyto(ib, c4[a + k:a + k + S]); np.take(LUT4F, ib, axis=0, out=s3[k:k + S], mode="clip")
        if acc is None: Y[:, a:b] = (X @ s3.reshape(r, i).T) * g[a:b]
        else: Y[:, a:b] += (X @ s3.reshape(r, i).T) * g[a:b]
    run_w(f, m["o"], r); return Y
def lin_dc_l(fmt, m, X, acc=None):
    x = X[0]; y = np.empty(m["o"], np.float32) if acc is None else acc[0]; i = m["i"]; r = LEAN["d"]; sd = LEAN["SD"]; ng = i // 4; c4 = m["c4"]; g = m["g"]
    T = (x.reshape(-1, 4) @ LUT4F.T).ravel(); off = OFF4[i][None, :]
    V = [(A[:sd * ng * 8].view(np.intp).reshape(sd, ng), A[sd * ng * 8:sd * ng * 12].view(np.float32).reshape(sd, ng)) for A in LEAN["A"]]
    def f(a, b, w):
        ib, gb = V[w]
        for k in range(a, b, sd):
            np.add(c4[k:k + sd], off, out=ib); np.take(T, ib, out=gb, mode="clip")
            if acc is None: yv = y[k:k + sd]; np.sum(gb, axis=1, out=yv); yv *= g[k:k + sd]
            else: yv = gb.sum(1); yv *= g[k:k + sd]; y[k:k + sd] += yv
    run_w(f, m["o"], r); return y[None, :]
def rms(a): return (a / np.sqrt(np.mean(a * a, axis=-1, keepdims=True) + 1e-6)).astype(np.float32)
def silu(a): return a / (1 + np.exp(-a))
def att_head(q, Kc, Vc, h, p0, n):
    L = p0 + n; qh = np.ascontiguousarray(q[:, h * G_:(h + 1) * G_, :].transpose(1, 0, 2)); s = np.matmul(qh, Kc[:L, h, :].T) * SC
    s += np.where(np.arange(L)[None, :] > (p0 + np.arange(n))[:, None], -np.inf, 0.0).astype(np.float32)
    s -= s.max(-1, keepdims=True); np.exp(s, out=s); s /= s.sum(-1, keepdims=True); return np.matmul(s, Vc[:L, h, :]).transpose(1, 0, 2)
def layer(x, fmt, lin, Kc, Vc, p0, tm):
    n = x.shape[0]; t0 = pc(); qkv = lin(fmt, M["qkv"], rms(x)); tm["lin"] += pc() - t0; t0 = pc()
    Kc[p0:p0 + n] = qkv[:, D:D + KVD].reshape(n, KVH, HD); Vc[p0:p0 + n] = qkv[:, D + KVD:].reshape(n, KVH, HD); q = qkv[:, :D].reshape(n, QH, HD)
    if n > 1: att = np.concatenate([fu.result() for fu in [pool.submit(att_head, q, Kc, Vc, h, p0, n) for h in range(KVH)]], axis=1).reshape(n, D)
    else:
        L = p0 + 1; s = np.einsum("hgd,lhd->hgl", q.reshape(KVH, G_, HD), Kc[:L]) * SC
        s -= s.max(-1, keepdims=True); np.exp(s, out=s); s /= s.sum(-1, keepdims=True); att = np.einsum("hgl,lhd->hgd", s, Vc[:L]).reshape(1, D)
    att = att.astype(np.float32); tm["att"] += pc() - t0; t0 = pc()
    x2 = x + lin(fmt, M["o"], att); gu = lin(fmt, M["gu"], rms(x2)); z = (silu(gu[:, :F]) * gu[:, F:]).astype(np.float32)
    y = x2 + lin(fmt, M["down"], z); tm["lin"] += pc() - t0; return y

TRI = np.triu(np.full((64, 64), -np.inf, np.float32), k=1); QB = int(os.environ.get("QB", "8"))
def rms_ip(x):
    ss = np.einsum("ij,ij->i", x, x); ss /= np.float32(D); ss += np.float32(1e-6); np.sqrt(ss, out=ss); np.divide(1, ss, out=ss)
    return x * ss[:, None]
def att_blk(q, Kc, Vc, att, h, p0, r0, r1):
    nb = r1 - r0; L = p0 + r1; qh = q[r0:r1, h * G_:(h + 1) * G_, :].transpose(1, 0, 2)
    s = np.matmul(qh, Kc[:L, h, :].T); s *= SC; s[:, :, p0 + r0:L] += TRI[:nb, :nb]
    s -= s.max(-1, keepdims=True); np.exp(s, out=s); s /= s.sum(-1, keepdims=True)
    att.reshape(-1, QH, HD)[r0:r1, h * G_:(h + 1) * G_, :] = np.matmul(s, Vc[:L, h, :]).transpose(1, 0, 2)
def silu_mul(yg, yu):   # in place on yg: yg = yg / (1 + exp(-yg)) * yu   (same op order as silu(gu[:, :F]) * gu[:, F:])
    t = np.negative(yg); np.exp(t, out=t); t += 1; yg /= t; yg *= yu; return yg
def linz_pf(fmt, X):     # fused gate/up -> z (n, F)
    if fmt in OVF or fmt in T4SD: return linz_pf_ov(X)
    if fmt in GBF: return linz_pf_gb(fmt, X)
    m = M["gu"]; n = X.shape[0]; z = np.empty((n, F), np.float32); g = m["g"]
    if fmt == "t4lip":
        r = LEAN["p"]; S = LEAN["S"]; ng = D // 4; c4 = m["c4"]
        V = [(A[:r * D * 4].view(np.float32).reshape(r, ng, 4), A[r * D * 4:r * D * 4 + S * ng * 8].view(np.intp).reshape(S, ng)) for A in LEAN["A"]]
        def ex(w, a):
            s3, ib = V[w]
            for k in range(0, r, S): np.copyto(ib, c4[a + k:a + k + S]); np.take(LUT4F, ib, axis=0, out=s3[k:k + S], mode="clip")
            return s3.reshape(r, D)
        def f(a, b, w):
            yg = (X @ ex(w, a).T) * g[a:b]; yu = (X @ ex(w, F + a).T) * g[F + a:F + b]; z[:, a:b] = silu_mul(yg, yu)
        run_w(f, F, r)
    else:
        Q = m["Q"]
        def f(a, b):
            s = arena(D)[:(b - a) * D].reshape(b - a, D); np.copyto(s, Q[a:b], casting="unsafe"); yg = (X @ s.T) * g[a:b]
            np.copyto(s, Q[F + a:F + b], casting="unsafe"); yu = (X @ s.T) * g[F + a:F + b]; z[:, a:b] = silu_mul(yg, yu)
        run(f, F)
    return z
def linz_dc(fmt, X):
    if fmt in OVF: return linz_dc_ov(X)
    if fmt in SDF: return linz_dc_sd(fmt, X)
    if fmt in GBF: return linz_dc_gb(fmt, X)
    m = M["gu"]; x = X[0]; z = np.empty(F, np.float32); g = m["g"]
    if fmt == "t4lip":
        r = LEAN["d"]; sd = LEAN["SD"]; ng = D // 4; c4 = m["c4"]; T = (x.reshape(-1, 4) @ LUT4F.T).ravel(); off = OFF4[D][None, :]
        V = [(A[:sd * ng * 8].view(np.intp).reshape(sd, ng), A[sd * ng * 8:sd * ng * 12].view(np.float32).reshape(sd, ng)) for A in LEAN["A"]]
        def f(a0, b0, w):
            ib, gb = V[w]
            for a in range(a0, b0, sd):
                b = a + sd; np.add(c4[a:b], off, out=ib); np.take(T, ib, out=gb, mode="clip"); yg = gb.sum(1); yg *= g[a:b]
                np.add(c4[F + a:F + b], off, out=ib); np.take(T, ib, out=gb, mode="clip"); yu = gb.sum(1); yu *= g[F + a:F + b]; z[a:b] = silu_mul(yg, yu)
        run_w(f, F, r)
    else:
        Q = m["Q"]
        def f(a, b):
            s = arena(D)[:(b - a) * D].reshape(b - a, D); np.copyto(s, Q[a:b], casting="unsafe"); yg = (s @ x) * g[a:b]
            np.copyto(s, Q[F + a:F + b], casting="unsafe"); yu = (s @ x) * g[F + a:F + b]; z[a:b] = silu_mul(yg, yu)
        run(f, F)
    return z[None, :]
def layer_ip(x, fmt, lin, Kc, Vc, p0, tm):
    n = x.shape[0]; t0 = pc(); h = rms_ip(x); qkv = lin(fmt, M["qkv"], h); del h; tm["lin"] += pc() - t0; t0 = pc()
    Kc[p0:p0 + n] = qkv[:, D:D + KVD].reshape(n, KVH, HD); Vc[p0:p0 + n] = qkv[:, D + KVD:].reshape(n, KVH, HD); q = qkv[:, :D].reshape(n, QH, HD)
    if n > 1:
        att = np.empty((n, D), np.float32)
        list(pool.map(lambda t: att_blk(q, Kc, Vc, att, t[0], p0, t[1], min(t[1] + QB, n)), [(hh, r0) for hh in range(KVH) for r0 in range(0, n, QB)]))
    else:
        L = p0 + 1; s = np.einsum("hgd,lhd->hgl", q.reshape(KVH, G_, HD), Kc[:L]) * SC
        s -= s.max(-1, keepdims=True); np.exp(s, out=s); s /= s.sum(-1, keepdims=True); att = np.einsum("hgl,lhd->hgd", s, Vc[:L]).reshape(1, D).astype(np.float32)
    del q, qkv; tm["att"] += pc() - t0; t0 = pc()
    x2 = lin(fmt, M["o"], att); del att; x2 += x; h = rms_ip(x2); z = (linz_pf if n > 1 else linz_dc)(fmt, h); del h
    lin(fmt, M["down"], z, acc=x2); del z; tm["lin"] += pc() - t0; return x2

# ---- RQ12: K8V4 cache ----
TK = int(os.environ.get("TK", "256")); TKS = {}; LUT2 = np.stack([(np.arange(256) & 15) - 8, (np.arange(256) >> 4) - 8], 1).astype(np.float32)
HM = {"on": False, "hs": False}   # RQ14: head-major K8V4 layout ([kv_head, pos, ...]) selected by "_kv84hm" in the config name
def kv84_alloc():
    if HM["on"]: return dict(K=np.zeros((KVH, NT, HD), np.int8), KS=np.zeros((KVH, NT, 2), np.float32), V=np.zeros((KVH, NT, HD // 2), np.uint8), VS=np.zeros((KVH, NT, 4), np.float32))
    return dict(K=np.zeros((NT, KVH, HD), np.int8), KS=np.zeros((NT, KVH, 2), np.float32), V=np.zeros((NT, KVH, HD // 2), np.uint8), VS=np.zeros((NT, KVH, 4), np.float32))
def kv84_put(C, p0, k, v):   # k, v (n, KVH, HD) f32 views
    n = k.shape[0]; kg = k.reshape(n, KVH, 2, 64); a = np.abs(kg).max(-1); a /= 127; a[a == 0] = 1; KS_ = a
    K_ = np.rint(kg / a[..., None]).reshape(n, KVH, HD)
    vg = v.reshape(n, KVH, 4, 32); b = np.abs(vg).max(-1); b /= 7; b[b == 0] = 1; VS_ = b
    qv = (np.clip(np.rint(vg / b[..., None]), -7, 7) + 8).astype(np.uint8).reshape(n, KVH, HD // 2, 2); V_ = qv[..., 0] | (qv[..., 1] << 4)
    if HM["on"]:   # head-major: one contiguous [pos, ...] run per kv head
        for nm, a_ in (("K", K_), ("KS", KS_), ("V", V_), ("VS", VS_)): C[nm][:, p0:p0 + n] = a_.swapaxes(0, 1)
    else:
        for nm, a_ in (("K", K_), ("KS", KS_), ("V", V_), ("VS", VS_)): C[nm][p0:p0 + n] = a_
def att84hm_head(q, C, att, h, p0, n, buf=None):   # RQ14 head-major: tile t0:t1 of head h is contiguous; ONE f32 scratch of TK x HD shared by K tile and V tile
    TK = TKS["p" if n > 1 else "d"]; L = p0 + n; m_ = n * G_; qh = q[:, h * G_:(h + 1) * G_, :].transpose(1, 0, 2).reshape(m_, HD) * SC
    Kh, KSh, Vh, VSh = C["K"][h], C["KS"][h], C["V"][h], C["VS"][h]
    if buf is None: buf = np.empty(TK * HD, np.float32)
    acc = np.zeros((m_, HD), np.float32)
    mx = np.full((m_, 1), -np.inf, np.float32); l = np.zeros((m_, 1), np.float32); qpos = p0 + np.tile(np.arange(n), G_)
    for t0 in range(0, L, TK):
        t1 = min(t0 + TK, L); nt = t1 - t0; k_ = buf[:nt * HD].reshape(nt, HD)
        np.multiply(Kh[t0:t1].reshape(nt, 2, 64), KSh[t0:t1][:, :, None], out=k_.reshape(nt, 2, 64))
        s = qh @ k_.T
        if t1 > p0 + 1: s[np.arange(t0, t1)[None, :] > qpos[:, None]] = -np.inf
        mn = np.maximum(mx, s.max(-1, keepdims=True)); s -= mn; np.exp(s, out=s); cf = np.exp(mx - mn); mx = mn
        l *= cf; l += s.sum(-1, keepdims=True); acc *= cf
        v_ = buf[:nt * HD].reshape(nt, HD // 2, 2)   # K tile is dead once s exists: V tile reuses the same scratch
        np.take(LUT2, Vh[t0:t1], axis=0, out=v_, mode="clip"); v_.reshape(nt, 4, 32)[...] *= VSh[t0:t1][:, :, None]
        acc += s @ v_.reshape(nt, HD)
    acc /= l; att.reshape(n, QH, HD)[:, h * G_:(h + 1) * G_, :] = acc.reshape(G_, n, HD).transpose(1, 0, 2)
def att84hs_dec(q, C, att, p0):   # RQ15: all KVH heads in one task, one shared TK x HD scratch (min(TK, L) keys)
    buf = np.empty(min(TKS["d"], p0 + 1) * HD, np.float32)
    for hh in range(KVH): att84hm_head(q, C, att, hh, p0, 1, buf)
def att84_head(q, C, att, h, p0, n):   # q (n, QH, HD); writes att (n, D) columns of head h
    TK = TKS["p" if n > 1 else "d"]; L = p0 + n; m_ = n * G_; qh = q[:, h * G_:(h + 1) * G_, :].transpose(1, 0, 2).reshape(m_, HD) * SC   # always a new array (q is a view into qkv)
    kt = np.empty((TK, HD), np.float32); vt = np.empty((TK, HD // 2, 2), np.float32); acc = np.zeros((m_, HD), np.float32)
    mx = np.full((m_, 1), -np.inf, np.float32); l = np.zeros((m_, 1), np.float32); qpos = p0 + np.tile(np.arange(n), G_)
    for t0 in range(0, L, TK):
        t1 = min(t0 + TK, L); nt = t1 - t0; k_ = kt[:nt]; v_ = vt[:nt]
        np.multiply(C["K"][t0:t1, h].reshape(nt, 2, 64), C["KS"][t0:t1, h][:, :, None], out=k_.reshape(nt, 2, 64))
        s = qh @ k_.T
        if t1 > p0 + 1: s[np.arange(t0, t1)[None, :] > qpos[:, None]] = -np.inf
        mn = np.maximum(mx, s.max(-1, keepdims=True)); s -= mn; np.exp(s, out=s); cf = np.exp(mx - mn); mx = mn
        l *= cf; l += s.sum(-1, keepdims=True); acc *= cf
        np.take(LUT2, C["V"][t0:t1, h], axis=0, out=v_); v_.reshape(nt, 4, 32)[...] *= C["VS"][t0:t1, h][:, :, None]
        acc += s @ v_.reshape(nt, HD)
    acc /= l; att.reshape(n, QH, HD)[:, h * G_:(h + 1) * G_, :] = acc.reshape(G_, n, HD).transpose(1, 0, 2)
def layer84(x, fmt, lin, C, _unused, p0, tm):
    n = x.shape[0]; t0 = pc(); h = rms_ip(x); qkv = lin(fmt, M["qkv"], h); del h; tm["lin"] += pc() - t0; t0 = pc()
    kv84_put(C, p0, qkv[:, D:D + KVD].reshape(n, KVH, HD), qkv[:, D + KVD:].reshape(n, KVH, HD)); q = qkv[:, :D].reshape(n, QH, HD)
    att = np.empty((n, D), np.float32); AH = att84hm_head if HM["on"] else att84_head
    if HM["hs"] and n == 1: att84hs_dec(q, C, att, p0)
    else: list(pool.map(lambda hh: AH(q, C, att, hh, p0, n), range(KVH)))
    del q, qkv; tm["att"] += pc() - t0; t0 = pc()
    x2 = lin(fmt, M["o"], att); del att; x2 += x; h = rms_ip(x2); z = (linz_pf if n > 1 else linz_dc)(fmt, h); del h
    lin(fmt, M["down"], z, acc=x2); del z; tm["lin"] += pc() - t0; return x2
# ---- RQ8: group-blocked ("gb") kernels: no full-width intp tile; input columns processed in group blocks, partial results accumulated in place ----
GBF = ("t4gb", "i8gb"); OVF = ("t4ov",)
def gb_bytes(fmt, P, R, GP, GD):   # per-worker arena bytes (one byte arena shared by both phases, + R f32 accumulator)
    if fmt == "t4gb": return max(P * GP * 24, R * GD * 12) + R * 4      # pf: P x 4GP f32 tile + P x GP intp ; dc: R x GD intp + R x GD f32
    return max(P * GP * 16, R * GD * 16) + R * 4                         # i8gb: P x 4GP (or R x 4GD) f32 tile
_EDG = {}
def edges(ng, G):
    k = (ng, G)
    if k not in _EDG: nb = -(-ng // G); _EDG[k] = [int(e) for e in np.linspace(0, ng, nb + 1).round()]
    return _EDG[k]
_VW = {}
def vw(w, kind, r, g):   # cached contiguous typed views of worker w's arena (rebuilt per request because arenas are per request)
    key = (id(LEAN["A"][w]), kind, r, g)
    v = _VW.get(key)
    if v is None:
        A = LEAN["A"][w]; nb = LEAN["nb"] - LEAN["d"] * 4
        if kind == "acc": v = A[nb:nb + r * 4].view(np.float32)
        elif kind == "s3": v = A[:r * g * 16].view(np.float32).reshape(r, g, 4)                      # t4gb prefill f32 tile
        elif kind == "ibp": v = A[r * g * 16:r * g * 24].view(np.intp).reshape(r, g)                 # t4gb prefill intp
        elif kind == "ibd": v = A[:r * g * 8].view(np.intp).reshape(r, g)                            # t4gb decode intp
        elif kind == "gbd": v = A[r * g * 8:r * g * 12].view(np.float32).reshape(r, g)               # t4gb decode gathered f32
        elif kind == "s8": v = A[:r * g * 16].view(np.float32).reshape(r, 4 * g)                     # i8gb f32 tile
        _VW[key] = v
    return v
def tile_pf_gb(fmt, m, X, a, b, w):   # -> (n, b-a) f32 = (X @ W[a:b].T) * g[a:b], K accumulated over group blocks
    r = b - a; i = m["i"]; ng = i // 4; E = edges(ng, LEAN["GP"]); Yt = None
    for j0, j1 in zip(E[:-1], E[1:]):
        g_ = j1 - j0
        if fmt == "t4gb":
            s3 = vw(w, "s3", r, g_); ib = vw(w, "ibp", r, g_); np.copyto(ib, m["c4"][a:b, j0:j1]); np.take(LUT4F, ib, axis=0, out=s3, mode="clip"); s = s3.reshape(r, 4 * g_)
        else:
            s = vw(w, "s8", r, g_); np.copyto(s, m["Q"][a:b, 4 * j0:4 * j1], casting="unsafe")
        part = X[:, 4 * j0:4 * j1] @ s.T
        if Yt is None: Yt = part
        else: Yt += part
    Yt *= m["g"][a:b]; return Yt
def tile_dc_gb(fmt, m, x, T, off, a, b, w):   # -> (b-a,) f32
    r = b - a; i = m["i"]; ng = i // 4; E = edges(ng, LEAN["GD"]); acc = vw(w, "acc", r, 0); first = True
    for j0, j1 in zip(E[:-1], E[1:]):
        g_ = j1 - j0
        if fmt == "t4gb":
            ib = vw(w, "ibd", r, g_); gb = vw(w, "gbd", r, g_); np.add(m["c4"][a:b, j0:j1], off[j0:j1], out=ib); np.take(T, ib, out=gb, mode="clip")
            if first: np.sum(gb, axis=1, out=acc)
            else: acc += gb.sum(1)
        else:
            s = vw(w, "s8", r, g_); np.copyto(s, m["Q"][a:b, 4 * j0:4 * j1], casting="unsafe")
            if first: np.matmul(s, x[4 * j0:4 * j1], out=acc)
            else: acc += s @ x[4 * j0:4 * j1]
        first = False
    return acc * m["g"][a:b]
def dc_table(fmt, x, i):
    return ((x.reshape(-1, 4) @ LUT4F.T).ravel(), OFF4[i]) if fmt == "t4gb" else (None, None)
def lin_pf_gb(fmt, m, X, acc=None):
    n = X.shape[0]; Y = np.empty((n, m["o"]), np.float32) if acc is None else acc
    def f(a, b, w):
        Yt = tile_pf_gb(fmt, m, X, a, b, w)
        if acc is None: Y[:, a:b] = Yt
        else: Y[:, a:b] += Yt
    run_w(f, m["o"], LEAN["p"]); return Y
def lin_dc_gb(fmt, m, X, acc=None):
    x = X[0]; y = np.empty(m["o"], np.float32) if acc is None else acc[0]; T, off = dc_table(fmt, x, m["i"])
    def f(a, b, w):
        yv = tile_dc_gb(fmt, m, x, T, off, a, b, w)
        if acc is None: y[a:b] = yv
        else: y[a:b] += yv
    run_w(f, m["o"], LEAN["d"]); return y[None, :]
def linz_pf_gb(fmt, X):
    m = M["gu"]; n = X.shape[0]; z = np.empty((n, F), np.float32)
    def f(a, b, w): yg = tile_pf_gb(fmt, m, X, a, b, w); yu = tile_pf_gb(fmt, m, X, F + a, F + b, w); z[:, a:b] = silu_mul(yg, yu)
    run_w(f, F, LEAN["p"]); return z
def linz_dc_gb(fmt, X):
    m = M["gu"]; x = X[0]; z = np.empty(F, np.float32); T, off = dc_table(fmt, x, D)
    def f(a, b, w): yg = tile_dc_gb(fmt, m, x, T, off, a, b, w); yu = tile_dc_gb(fmt, m, x, T, off, F + a, F + b, w); z[a:b] = silu_mul(yg, yu)
    run_w(f, F, LEAN["d"]); return z[None, :]
# ---- RQ9: aliased-scratch t4ov kernels ----
def ov_bytes(P, R, GP, GD, U): return max(P * GP * 16, R * GD * 8, 2 * U * GD * 8) + 2 * max(R, 2 * U) * 4
_SG = {}
def stacked(U):   # gu codes/scales row-stacked in 2U-row pairs (built once, outside any request; same bytes as c4/g)
    if U not in _SG:
        m = M["gu"]; idx = np.concatenate([np.r_[k * U:(k + 1) * U, F + k * U:F + (k + 1) * U] for k in range(F // U)])
        _SG[U] = (np.ascontiguousarray(m["c4"][idx]), np.ascontiguousarray(m["g"][idx]))
    return _SG[U]
def ovw(w, kind, r, g):
    key = (id(LEAN["A"][w]), kind, r, g); v = _VW.get(key)
    if v is None:
        A = LEAN["A"][w]; nb = LEAN["nb"] - LEAN["accb"]
        if kind == "acc": v = A[nb:nb + r * 4].view(np.float32)
        elif kind == "tmp": v = A[nb + LEAN["accb"] // 2:nb + LEAN["accb"] // 2 + r * 4].view(np.float32)
        elif kind == "ib": v = A[:r * g * 8].view(np.intp).reshape(r, g)                                   # decode intp index
        elif kind == "gb": v = A[:r * g * 4].view(np.float32).reshape(r, g)                                # decode gathered f32, aliases ib front
        elif kind == "s3": v = A[:r * g * 16].view(np.float32).reshape(r, g, 4)                            # prefill f32 tile
        elif kind == "ibp": v = A[r * g * 8:r * g * 16].view(np.intp).reshape(r, g)                         # prefill intp, aliases tile back half
        elif kind == "s5": v = A[:r * g * 20].view(np.float32).reshape(r, g, 5)                            # RQ16 t5 prefill f32 tile
        elif kind == "ibp5": v = A[r * g * 12:r * g * 20].view(np.intp).reshape(r, g)                      # RQ16 t5 prefill intp, last 8 B per group-row
        _VW[key] = v
    return v
def tile_pf_ov(c4, g, X, a, b, w):
    r = b - a; ng = c4.shape[1]; E = edges(ng, LEAN["GP"]); Yt = None; K = LEAN.get("K", 4); i_ = X.shape[1]
    for j0, j1 in zip(E[:-1], E[1:]):
        g_ = j1 - j0
        if K == 4: s3 = ovw(w, "s3", r, g_); ib = ovw(w, "ibp", r, g_); LT = LUT4F
        else: s3 = ovw(w, "s5", r, g_); ib = ovw(w, "ibp5", r, g_); LT = LUT5F
        np.copyto(ib, c4[a:b, j0:j1]); np.take(LT, ib, axis=0, out=s3, mode="clip")
        nc = min(K * j1, i_) - K * j0; tl = s3.reshape(r, K * g_)
        part = (X if (g_ == ng and nc == i_) else X[:, K * j0:K * j0 + nc]) @ (tl if nc == K * g_ else tl[:, :nc]).T
        if Yt is None: Yt = part
        else: Yt += part
    Yt *= g[a:b]; return Yt
def tile_dc_ov(c4, g, T, off, a, b, w):   # -> scaled (b-a,) f32 view of the worker acc
    r = b - a; ng = c4.shape[1]; E = edges(ng, LEAN["GD"]); acc = ovw(w, "acc", r, 0); first = True
    for j0, j1 in zip(E[:-1], E[1:]):
        g_ = j1 - j0; ib = ovw(w, "ib", r, g_); gb = ovw(w, "gb", r, g_)
        np.add(c4[a:b, j0:j1], off[j0:j1], out=ib); np.take(T, ib, out=gb, mode="clip")
        if first: np.sum(gb, axis=1, out=acc); first = False
        else: t = ovw(w, "tmp", r, 0); np.sum(gb, axis=1, out=t); acc += t
    acc *= g[a:b]; return acc
def run_w2(fn, o, rt):
    tl = [(r, min(r + rt, o)) for r in range(0, o, rt)]; parts = [tl[w::W] for w in range(W)]
    list(pool.map(lambda w: [fn(a, b, w) for a, b in parts[w]], range(W)))
def lin_pf_ov(fmt, m, X, acc=None):
    n = X.shape[0]; Y = np.empty((n, m["o"]), np.float32) if acc is None else acc; c4 = m[LEAN.get("ck", "c4")]; g = m["g"]
    def f(a, b, w):
        Yt = tile_pf_ov(c4, g, X, a, b, w)
        if acc is None: Y[:, a:b] = Yt
        else: Y[:, a:b] += Yt
    run_w2(f, m["o"], LEAN["p"]); return Y
def lin_dc_ov(fmt, m, X, acc=None):
    x = X[0]; y = np.empty(m["o"], np.float32) if acc is None else acc[0]; c4 = m["c4"]; g = m["g"]
    T = (x.reshape(-1, 4) @ LUT4F.T).ravel(); off = OFF4[m["i"]]
    def f(a, b, w):
        yv = tile_dc_ov(c4, g, T, off, a, b, w)
        if acc is None: y[a:b] = yv
        else: y[a:b] += yv
    run_w2(f, m["o"], LEAN["d"]); return y[None, :]
def linz_pf_ov(X):
    m = M["gu"]; n = X.shape[0]; z = np.empty((n, F), np.float32); U = LEAN["U"]; P = LEAN["p"]
    if U:
        c4, g = stacked(U)
        def f(k0, k1, w):
            for k in range(k0, k1):
                for s in range(0, U, P):
                    a = 2 * U * k + s; yg = tile_pf_ov(c4, g, X, a, a + P, w); yu = tile_pf_ov(c4, g, X, a + U, a + U + P, w)
                    z[:, k * U + s:k * U + s + P] = silu_mul(yg, yu)
        run_w2(f, F // U, 1)
    else:
        c4 = m[LEAN.get("ck", "c4")]; g = m["g"]
        def f(a, b, w): yg = tile_pf_ov(c4, g, X, a, b, w); yu = tile_pf_ov(c4, g, X, F + a, F + b, w); z[:, a:b] = silu_mul(yg, yu)
        run_w2(f, F, P)
    return z
def linz_dc_ov(X):
    m = M["gu"]; x = X[0]; z = np.empty(F, np.float32); T = (x.reshape(-1, 4) @ LUT4F.T).ravel(); off = OFF4[D]; U = LEAN["U"]
    if U:
        c4, g = stacked(U)
        def f(a, b, w):   # a:b = one 2U-row stacked pair
            acc = tile_dc_ov(c4, g, T, off, a, b, w); k = a // 2; z[k:k + U] = silu_mul(acc[:U], acc[U:])
        run_w2(f, 2 * F, 2 * U)
    else:
        c4 = m["c4"]; g = m["g"]
        def f(a, b, w):
            yg = tile_dc_ov(c4, g, T, off, a, b, w).copy(); yu = tile_dc_ov(c4, g, T, off, F + a, F + b, w); z[a:b] = silu_mul(yg, yu)
        run_w2(f, F, LEAN["d"])
    return z[None, :]
# ---- RQ10: static-split decode ("t4sd" / "i8sd") ----
SDF = ("t4sd", "t4sx", "i8sd", "t8k", "t8p", "t5sd"); T4SD = ("t4sd", "t4sx", "t8k", "t8p", "t5sd"); _PL = {}; _SV = {}; ONES = {ng: np.ones(ng, np.float32) for ng in (D // 4, F // 4)}; pool6 = {}
def sd_plan(o, nw, R):   # worker w -> list of (a, b) chunks: one contiguous even share of o rows, near-equal chunks of <= R rows
    k = (o, nw, R)
    if k not in _PL:
        e = np.linspace(0, o, nw + 1).round().astype(int); out = []
        for w in range(nw):
            n = e[w + 1] - e[w]; q = -(-n // R); s_ = np.linspace(e[w], e[w + 1], q + 1).round().astype(int); out.append([(int(a), int(b)) for a, b in zip(s_[:-1], s_[1:])])
        _PL[k] = out
    return _PL[k]
def sdv(A, kind, r, n):
    key = (id(A), kind, r, n); v = _SV.get(key)
    if v is None:
        if kind == "ib": v = A[:r * n * 8].view(np.intp).reshape(r, n)
        elif kind == "gb": v = A[:r * n * 4].view(np.float32).reshape(r, n)
        elif kind == "s3": v = A[:r * n * 16].view(np.float32).reshape(r, n, 4)          # t4sx expanded f32 rows
        elif kind == "ibx": v = A[r * n * 8:r * n * 16].view(np.intp).reshape(r, n)      # t4sx intp index in the back half of the f32 rows
        else: v = A[:r * n].reshape(r, n)   # i8sd: f32 view (r, i) of the per-thread 64 x F f32 arena
        _SV[key] = v
    return v
def lin_dc_sd(fmt, m, X, acc=None):
    x = X[0]; o = m["o"]; i = m["i"]; ng = i // 4; y = np.empty(o, np.float32); DW = LEAN["DW"]
    if fmt in T8F and not (LEAN["t8s"] == "all" or o == 2 * F): fmt = "t4sd"
    if fmt in T8F: job = t8_job(fmt, m, x, y)
    elif fmt == "t4sd":
        T = (x.reshape(-1, 4) @ LUT4F.T).ravel(); off = OFF4[i]; c4 = m["c4"]; one = ONES[ng]; R = LEAN["dbytes"] // (ng * 8); AD = LEAN["AD"]; red = LEAN["red"]
        def job(w):
            A = AD[w]
            for a, b in sd_plan(o, DW, R)[w]:
                r = b - a; ib = sdv(A, "ib", r, ng); gb = sdv(A, "gb", r, ng)
                np.add(c4[a:b], off, out=ib); np.take(T, ib, out=gb, mode="clip")
                if red == "dot": np.dot(gb, one, out=y[a:b])
                else: np.sum(gb, axis=1, out=y[a:b])
    elif fmt == "t5sd":   # RQ16: 5-trit base-3 codes, 243-entry table per 5-input group, same 3 calls per chunk
        n5 = -(-i // 5); xp = x if n5 * 5 == i else np.concatenate([x, np.zeros(n5 * 5 - i, np.float32)])
        T = (xp.reshape(-1, 5) @ LUT5F[:243].T).ravel(); del xp; off = OFF5[i]; c5 = m["c5"]; one = ONES5[n5]; R = LEAN["dbytes"] // (n5 * 8); AD = LEAN["AD"]; red = LEAN["red"]
        def job(w):
            A = AD[w]
            for a, b in sd_plan(o, DW, R)[w]:
                r = b - a; ib = sdv(A, "ib", r, n5); gb = sdv(A, "gb", r, n5)
                np.add(c5[a:b], off, out=ib); np.take(T, ib, out=gb, mode="clip")
                if red == "dot": np.dot(gb, one, out=y[a:b])
                else: np.sum(gb, axis=1, out=y[a:b])
    elif fmt == "t4sx":   # expand codes to f32 rows (take LUT4F, index aliased in the back half) + one BLAS sgemv per chunk
        c4 = m["c4"]; R = LEAN["dbytes"] // (ng * 16); AD = LEAN["AD"]
        def job(w):
            A = AD[w]
            for a, b in sd_plan(o, DW, R)[w]:
                r = b - a; s3 = sdv(A, "s3", r, ng); ib = sdv(A, "ibx", r, ng)
                np.copyto(ib, c4[a:b]); np.take(LUT4F, ib, axis=0, out=s3, mode="clip"); np.dot(s3.reshape(r, i), x, out=y[a:b])
    else:
        Q = m["Q"]; R = RT * F // i
        def job(w):
            arena(F); A = _tl.a   # the persistent per-thread base arena (keying views on a temporary slice id is unsafe)
            for a, b in sd_plan(o, DW, R)[w]:
                r = b - a; s = sdv(A, "s", r, i); np.copyto(s, Q[a:b], casting="unsafe"); np.dot(s, x, out=y[a:b])
    pl = pool if DW == W else pool6.setdefault(DW, ThreadPoolExecutor(DW))
    list(pl.map(job, range(DW)))
    if fmt == "t8k": np.sum(LEAN["YP"][:, :o], axis=0, out=y)
    y *= m["g"]
    if acc is None: return y[None, :]
    acc[0] += y; return acc
T8F = ("t8k", "t8p"); SL8 = 81 * 256
def t8_alloc():   # after the phase split: tables (+ K-split partials), like the decode arenas
    GB = LEAN["GB"]; nsl = -(-GB // 3); nt = LEAN["DW"] if LEAN["fmt"] == "t8k" else 1
    LEAN["TB"] = [np.empty(nsl * SL8, np.float32) for _ in range(nt)]; LEAN["TV"] = [t.reshape(nsl, 81, 256)[:, :, :243].reshape(nsl, 81, 3, 81) for t in LEAN["TB"]]
    LEAN["TMP"] = [np.empty(LEAN["dbytes"] // (GB * 8), np.float32) for _ in range(LEAN["DW"])]
    if LEAN["fmt"] == "t8k": LEAN["YP"] = np.empty((LEAN["DW"], 2 * F), np.float32)
    else: LEAN["BAR"] = threading.Barrier(LEAN["DW"])
OFF8 = (81 * (np.arange(1024) % 3) + SL8 * (np.arange(1024) // 3)).astype(np.int64); ONES8 = np.ones(1024, np.float32)
def t8_job(fmt, m, x, y):
    o = m["o"]; P = m["i"] // 8; c16 = m["c4"].view(np.uint16); GB = LEAN["GB"]; DW = LEAN["DW"]; AD = LEAN["AD"]; TB = LEAN["TB"]; TV = LEAN["TV"]; TMP = LEAN["TMP"]
    R = LEAN["dbytes"] // (GB * 8); Tp = np.zeros((P + 3, 2, 81), np.float32); np.matmul(x.reshape(-1, 4), LUT4F.T, out=Tp[:P].reshape(2 * P, 81))
    def build(V, j0, s0, s1):   # slabs s0:s1 of the block starting at pair j0 -> V[s0:s1]
        lo = Tp[j0 + 3 * s0:j0 + 3 * s1, 0, :].reshape(s1 - s0, 3, 81); hi = Tp[j0 + 3 * s0:j0 + 3 * s1, 1, :].reshape(s1 - s0, 3, 81)
        np.add(lo[:, None, :, :], hi.transpose(0, 2, 1)[:, :, :, None], out=V[s0:s1])
    def gather(A, T, j0, j1, a, b, out, first, tmp):
        r = b - a; nb = j1 - j0; ib = sdv(A, "ib", r, nb); gb = sdv(A, "gb", r, nb)
        np.add(c16[a:b, j0:j1], OFF8[:nb], out=ib); np.take(T, ib, out=gb, mode="clip")
        if first: np.dot(gb, ONES8[:nb], out=out)
        else: t = tmp[:r]; np.dot(gb, ONES8[:nb], out=t); out += t
    if fmt == "t8k":
        e = np.linspace(0, P, DW + 1).round().astype(int); rows = sd_plan(o, 1, R)[0]; YP = LEAN["YP"]
        def job(w):
            for k, j0 in enumerate(range(e[w], e[w + 1], GB)):
                j1 = min(j0 + GB, e[w + 1]); build(TV[w], j0, 0, -(-(j1 - j0) // 3))
                for a, b in rows: gather(AD[w], TB[w], j0, j1, a, b, YP[w, a:b], k == 0, TMP[w])
        return job
    blocks = [(j, min(j + GB, P)) for j in range(0, P, GB)]; bar = LEAN["BAR"]; pl = sd_plan(o, DW, R)
    def job(w):
        for k, (j0, j1) in enumerate(blocks):
            nsl = -(-(j1 - j0) // 3); s0 = nsl * w // DW; s1 = nsl * (w + 1) // DW
            if s1 > s0: build(TV[0], j0, s0, s1)
            bar.wait()
            for a, b in pl[w]: gather(AD[w], TB[0], j0, j1, a, b, y[a:b], k == 0, TMP[w])
            bar.wait()
    return job
def linz_dc_sd(fmt, X):
    y = lin_dc_sd(fmt, M["gu"], X)[0]; return silu_mul(y[:F], y[F:])[None, :]
import ast
CF = ast.literal_eval(os.environ.get("CFG", "None")) or {"i8sd_C64": ("i8sd", 64, 0, 0), "i8sd_kv84_p64_d256_C64": ("i8sd", 64, 0, 0),
      "t4sd_dot_split_a819k_w8_C64": ("t4sd", 64, 64, 640, 819200, 8, 1, "dot"), "t4sd_kv84_p64_d256_a819k_w8_C64": ("t4sd", 64, 64, 640, 819200, 8, 1, "dot"),
      "t4sd_kv84_p64_d512_a819k_w8_C64": ("t4sd", 64, 64, 640, 819200, 8, 1, "dot")}
for _c in CF.values():
    if _c[0] == "t4ov" and _c[6]: stacked(_c[6])
WK = dict(t8k=["c4"], t8p=["c4"], t4sx=["c4"], t4sd=["c4"], t5sd=["c5"], i8sd=["Q"], t4ov=["c4"], t4gb=["c4"], i8gb=["Q"], i8=["Q"], u16=["c8"], t4h=["c4"], t4l=["c4"], i8ip=["Q"], t4lip=["c4"]); LB = dict(t8k=LUT4F.nbytes, t8p=LUT4F.nbytes, t4sx=LUT4F.nbytes, t4sd=LUT4F.nbytes, t5sd=LUT5F.nbytes, i8sd=0, t4ov=LUT4F.nbytes, t4gb=LUT4F.nbytes, i8gb=0, i8=0, u16=LUT8F.nbytes, t4h=LUT4F.nbytes, t4l=LUT4F.nbytes, i8ip=0, t4lip=LUT4F.nbytes)
def request(xs, cfg, keep=False, mem=False):
    fmt, C, rtp, rtd = CF[cfg][:4]; lp, ld = (lin_pf_l, lin_dc_l) if fmt in ("t4l", "t4lip") else (lin_pf_gb, lin_dc_gb) if fmt in GBF else (lin_pf_ov, lin_dc_ov) if fmt in OVF else (lin_pf_ov, lin_dc_sd) if fmt in T4SD else (lin_pf, lin_dc_sd) if fmt == "i8sd" else (lin_pf, lin_dc)
    LY = layer_ip if (fmt.endswith("ip") or fmt in GBF or fmt in OVF or fmt in SDF) else layer
    if fmt in OVF: _VW.clear(); P_, R_, GP_, GD_, U_ = CF[cfg][2:7]; nb = ov_bytes(P_, R_, GP_, GD_, U_); LEAN.update(p=P_, d=R_, GP=GP_, GD=GD_, U=U_, nb=nb, accb=2 * max(R_, 2 * U_) * 4, A=[np.empty(nb, np.uint8) for _ in range(W)])
    _SV.clear()
    if fmt in T4SD:
        _VW.clear(); P_, GP_, DB_, DW_, SP_, RD_ = CF[cfg][2:8]; nb = ov_bytes(P_, 0, GP_, 0, 0) if fmt != "t5sd" else P_ * GP_ * 20
        LEAN.update(K=5 if fmt == "t5sd" else 4, ck="c5" if fmt == "t5sd" else "c4")
        if not SP_: assert DB_ <= nb and DW_ == W
        LEAN.update(p=P_, d=0, GP=GP_, GD=0, U=0, nb=nb, accb=0, dbytes=DB_, DW=DW_, split=SP_, red=RD_, A=[np.empty(nb, np.uint8) for _ in range(W)]); LEAN["AD"] = None if SP_ else LEAN["A"]
        if fmt in T8F: assert SP_; LEAN.update(fmt=fmt, GB=CF[cfg][8], t8s=CF[cfg][9])
    if fmt not in T4SD: LEAN.update(K=4, ck="c4")
    if fmt == "i8sd": LEAN.update(DW=W)
    if fmt in GBF: _VW.clear(); nb = gb_bytes(fmt, *CF[cfg][2:6]); LEAN.update(p=rtp, d=rtd, GP=CF[cfg][4], GD=CF[cfg][5], nb=nb, A=[np.empty(nb, np.uint8) for _ in range(W)])
    if fmt in ("t4l", "t4lip"): S = CF[cfg][4] if len(CF[cfg]) > 4 else rtp; SD = CF[cfg][5] if len(CF[cfg]) > 5 else rtd; nb = lbytes(rtp, rtd, S, SD); LEAN.update(p=rtp, d=rtd, S=S, SD=SD, nb=nb, A=[np.empty(nb, np.uint8) for _ in range(W)])
    if "_kv84" in cfg: import re as _re; TKS.update(p=int(_re.search(r"_p(\d+)", cfg).group(1)), d=int(_re.search(r"_d(\d+)", cfg).group(1))); LY = layer84; HM["on"] = ("_kv84hm" in cfg) or ("_kv84hs" in cfg); HM["hs"] = "_kv84hs" in cfg; Kc = kv84_alloc(); Vc = None
    else: Kc = np.zeros((NT, KVH, HD), np.float32); Vc = np.zeros((NT, KVH, HD), np.float32)
    tp = dict(lin=0.0, att=0.0); td = dict(lin=0.0, att=0.0); ys = [] if keep else None; steps = []
    t0 = pc()
    for p0 in range(0, P_LEN, C):
        yp = LY(xs[p0:p0 + C], fmt, lp, Kc, Vc, p0, tp)
        if keep: ys.append(yp)
        del yp
    t_pf = pc() - t0
    if mem: pk_pf = tracemalloc.get_traced_memory()[1]
    if fmt in T4SD and LEAN["split"]: LEAN["A"] = None; _VW.clear(); _SV.clear()      # phase split: free the prefill arenas before decode
    if mem: tracemalloc.reset_peak()
    if fmt in T4SD and LEAN["split"]: LEAN["AD"] = [np.empty(LEAN["dbytes"], np.uint8) for _ in range(LEAN["DW"])]
    if fmt in T8F: t8_alloc()
    t1 = pc()
    for j in range(N_DEC):
        ts = pc(); yd = LY(xs[P_LEN + j:P_LEN + j + 1], fmt, ld, Kc, Vc, P_LEN + j, td); steps.append(pc() - ts)
        if keep: ys.append(yd)
    t_dc = pc() - t1
    r = dict(pf=t_pf * 1e3, dc=t_dc * 1e3, tot=(t_pf + t_dc) * 1e3, step_med=float(np.median(steps)) * 1e3, dc_lin=td["lin"] * 1e3, dc_att=td["att"] * 1e3)
    if mem: r["pk_pf"] = pk_pf; r["pk_dc"] = tracemalloc.get_traced_memory()[1]
    LEAN.pop("A", None); LEAN.pop("AD", None); [LEAN.pop(k_, None) for k_ in ("TB", "TV", "TMP", "YP", "BAR")]; _VW.clear(); _SV.clear()
    return (r, np.concatenate(ys, 0)) if keep else r
def ref(x):   # float64 one-shot causal pass over all 1280 rows, same trits and scales
    x = x.astype(np.float64); r = lambda a: a / np.sqrt(np.mean(a ** 2, axis=-1, keepdims=True) + 1e-6)
    m_ = lambda a, k: (a @ M[k]["Q"].T.astype(np.float64)) * M[k]["g"]; n = x.shape[0]
    qkv = m_(r(x), "qkv"); q = qkv[:, :D].reshape(n, KVH, G_, HD); k = qkv[:, D:D + KVD].reshape(n, KVH, HD); v = qkv[:, D + KVD:].reshape(n, KVH, HD)
    att = np.empty((n, KVH, G_, HD)); mask = np.where(np.arange(n)[None, :] > np.arange(n)[:, None], -np.inf, 0.0)
    for h in range(KVH):
        for gg in range(G_):
            s = q[:, h, gg] @ k[:, h].T / np.sqrt(HD) + mask; s -= s.max(-1, keepdims=True); s = np.exp(s); s /= s.sum(-1, keepdims=True); att[:, h, gg] = s @ v[:, h]
    x2 = x + m_(att.reshape(n, D), "o"); gu = m_(r(x2), "gu"); z = gu[:, :F] / (1 + np.exp(-gu[:, :F])) * gu[:, F:]
    return x2 + m_(z, "down")
def cos(a, b): a = a.ravel().astype(np.float64); b = b.ravel().astype(np.float64); return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
def main():
    res = dict(cfg={k: list(v) for k, v in CF.items()}, lean_bytes={**{k: lbytes(v[2], v[3], v[4] if len(v) > 4 else v[2], v[5] if len(v) > 5 else None) for k, v in CF.items() if v[0] in ("t4l", "t4lip")}, **{k: gb_bytes(*v[:1], *v[2:6]) for k, v in CF.items() if v[0] in GBF}, **{k: ov_bytes(*v[2:7]) for k, v in CF.items() if v[0] in OVF}, **{k: max(ov_bytes(v[2], 0, v[3], 0, 0) if v[0] != "t5sd" else v[2] * v[3] * 20, v[4] * v[5] // W) for k, v in CF.items() if v[0] in T4SD}}, xseed=seed, numpy=np.__version__, cpus=os.cpu_count(), W=W, RT=RT, ROUNDS=ROUNDS, load0=os.getloadavg(), err={}, mem={}, time={})
    xs = np.random.default_rng(seed * 100 + 7).standard_normal((NT, D)).astype(np.float32); R = ref(xs)
    for c in CF:
        _s.clear(); r0, y0 = request(xs, c, keep=True); r1, y1 = request(xs, c, keep=True)
        res["err"][c] = dict(mab=float(np.abs(y0 - R).max()), rel=float(np.abs(y0 - R).max() / np.abs(R).max()), cos=cos(y0, R), dcos=cos(y0 - xs, R - xs), dcos_dec=cos(y0[P_LEN:] - xs[P_LEN:], R[P_LEN:] - xs[P_LEN:]), dmae=float(np.abs((y0 - xs) - (R - xs)).mean()), identical=bool(np.array_equal(y0, y1)))
        print("err", c, res["err"][c], flush=True)
    del R
    for c in CF:
        _s.clear(); fmt = CF[c][0]; tracemalloc.start(); r = request(xs, c, mem=True); tracemalloc.stop()
        wb = sum(M[s][f].nbytes + M[s]["g"].nbytes for s in M for f in WK[fmt]) + LB[fmt]; pk = max(r["pk_pf"], r["pk_dc"])
        res["mem"][c] = dict(weights=wb, kv=(NT * KVH * (HD + 8 + HD // 2 + 16) if "_kv84" in c else 2 * NT * KVD * 4), pk_pf=r["pk_pf"], pk_dc=r["pk_dc"], peak_transient=pk, peak_total=wb + pk, phase="prefill" if r["pk_pf"] >= r["pk_dc"] else "decode")
        print("mem", c, res["mem"][c], flush=True)
    ks = list(CF)
    for c in ks: request(xs, c)
    rm = {c: [] for c in ks}
    for rd in range(ROUNDS):
        for c in ks[rd % len(ks):] + ks[:rd % len(ks)]: rm[c].append(request(xs, c))
    res["time"] = {c: {f: dict(med=float(np.median([r[f] for r in v])), lo=min(r[f] for r in v), hi=max(r[f] for r in v), all=[r[f] for r in v]) for f in v[0]} for c, v in rm.items()}
    for c in ks: print("time", c, " ".join(f"{f} {v['med']:.1f}[{v['lo']:.1f}-{v['hi']:.1f}]" for f, v in res["time"][c].items()), flush=True)
    res["load1"] = os.getloadavg(); json.dump(res, open(sys.argv[1], "w"), indent=1)
main()
```

close: 23edf5241f3c5f46
