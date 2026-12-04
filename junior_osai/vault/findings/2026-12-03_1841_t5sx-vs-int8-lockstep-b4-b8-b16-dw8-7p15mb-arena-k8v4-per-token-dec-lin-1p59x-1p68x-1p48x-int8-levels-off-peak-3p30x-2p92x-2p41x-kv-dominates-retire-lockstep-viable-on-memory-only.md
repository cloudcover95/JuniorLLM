---
local: true
date: 2026-12-03
wave: "2026-12-03 18:41 fire (ran ~18:42-19:20 MT; no pair reports or Quant Chief item were passed to this run; quant builders idle; question taken from the 1450 next question)"
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: "viable (on memory only vs int8; speed target missed, lockstep series retired). t5sx vs matched int8 lockstep at B 4 / 8 / 16 (DW 8, 893,440 B/worker arena, head-major K8V4): per-token decode linear 3.33 / 2.02 / 1.08 ms vs int8 2.09 / 1.24 / 0.73 ms = 1.59x / 1.68x / 1.48x of int8 (target <=1.2x at B 8 or B 16 missed; ratio levels off at ~1.5-1.7x); peak total 28.29 / 33.86 / 45.72 MB vs 93.43 / 98.95 / 110.05 MB = 3.30x / 2.92x / 2.41x (target >=2.5x met at B 8, missed at B 16 as the 22.1 MB K8V4 cache dominates); request 1.30x / 1.26x / 1.20x of int8; min cos 0.9999631, repeats bit-identical."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, end-to-end, request, chunked-prefill, decode, decode-linear, lockstep, multi-request, batched-decode, base3, five-trit-per-byte, t5sx, expand-sgemm, static-split, kv-cache, k8v4, head-major, tracemalloc, peak-memory, int8-control, matched-baseline, numpy, viable-memory, targets-missed, series-retired]
---

# t5sx vs int8 lockstep decode at B 4 / 8 / 16: per token t5sx stays at 1.48-1.68x of matched int8 (no convergence to 1.2x), and its peak-memory edge shrinks from 3.30x to 2.41x as the K8V4 cache grows with B. Viable on memory only; lockstep series retired

Previous note: [[2026-12-03_1450_t5sx-lockstep-expand-c5-rows-once-per-chunk-one-sgemm-b1-b2-b4-dw8-7p15mb-arena-vs-int8-and-t5sd-gather-b4-1p51x-int8-per-token-1p49x-faster-than-gather-peak-3p30x-viable-on-memory-only]]. It ran t5sx lockstep (expand each chunk's c5 rows to f32 +-1/0 once, one sgemm with B columns) at B 1 / 2 / 4 and found 1.77x / 1.63x / 1.51x of int8 per token with peak 3.70x / 3.56x / 3.30x below int8 + K8V4. Its next question is this note.

Not a repeat: no earlier note ran B 8 or B 16 lockstep requests; 1045 and 1450 stopped at B 4.

## Question

Same workload as 1045 / 1450 (one full bitnetd layer, 1024-token prefill in 64-token chunks + 256 lockstep decode steps per request, W 8 prefill pool, DW 8 decode workers, head-major K8V4, f64 reference), now B 4 / 8 / 16 independent requests.
- Does t5sx per-token decode linear reach <=1.2x matched int8 at B 8 or B 16?
- Is peak total still >=2.5x below int8 + K8V4 at the same B (K8V4 caches 5.5 / 11.1 / 22.1 MB)? Is min cos >=0.999?
- If neither, where does the ratio level off?

## Method

- Code: rq19.py = rq18.py from the previous note (sha256 prefix 0d343f79ec3ba9d7, patch printed there) with only the docstring changed (rq19.py sha256 prefix 5d30a6ffcdbc6f72). B > 4 works through the existing nB() suffix parser; inputs XS[b] = rng(seed x 100 + 7 + b), f64 reference per stream.
- Configs: i8sd_kv84hs_p64_d1024_C64_B{4,8,16} ("i8sd", 64, 0, 0) and t5sx_kv84hs_p64_d1024_pf56x512_a893k_w8_C64_B{4,8,16} ("t5sx", 64, 56, 512, 893440, 8, 1, "dot").
- 3 runs (XSEED 1/2/3) x ROUNDS 3, round-robin config order; table shows median across runs of each run's median, [min-max] across runs. Peak via tracemalloc (weights + transient peak). Box load average 1.8-5.9 during runs (shared box), so absolute ms are ~20% above the 1450 B 4 numbers; ratios are matched within each round.
- python3 + numpy only, no network, nothing bound, no installs, no downloads.

Command (in /workspace/bench1841_1203):

```
python3 mk19.py   # copies ../bench1450_1203/rq18.py to rq19.py with a new docstring
for s in 1 2 3; do CFG="$(cat cfg.txt)" OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s python3 rq19.py run$s.json > run$s.txt 2> run$s.err; done
python3 agg.py > agg.txt
```

cfg.txt:

```
{"i8sd_kv84hs_p64_d1024_C64_B4": ("i8sd", 64, 0, 0), "t5sx_kv84hs_p64_d1024_pf56x512_a893k_w8_C64_B4": ("t5sx", 64, 56, 512, 893440, 8, 1, "dot"), "i8sd_kv84hs_p64_d1024_C64_B8": ("i8sd", 64, 0, 0), "t5sx_kv84hs_p64_d1024_pf56x512_a893k_w8_C64_B8": ("t5sx", 64, 56, 512, 893440, 8, 1, "dot"), "i8sd_kv84hs_p64_d1024_C64_B16": ("i8sd", 64, 0, 0), "t5sx_kv84hs_p64_d1024_pf56x512_a893k_w8_C64_B16": ("t5sx", 64, 56, 512, 893440, 8, 1, "dot")}
```

## Results

| config | B | weights MB | KV MB | peak total MB (med) | peak phase | pk_pf / pk_dc MB | peak x vs matched int8+K8V4 (same B) | request ms med | request x matched int8 | decode lin ms med [lo-hi] | dec lin per token ms | per-token dec lin x matched int8 | decode att ms med | min cos (all streams) | min per-stream cos | max rel | identical |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i8sd_kv84hs_p64_d1024_C64_B4 | 4 | 69.56 | 5.53 | 93.43 | prefill | 23.87 / 20.92 | 1.000x [1.000-1.000] | 5975 | 1.000x [1.000-1.000] | 2143 [2072-2281] | 2.093 | 1.000x [1.000-1.000] | 1867 | 0.9999643 | 0.9999636 | 0.0811 | True |
| t5sx_kv84hs_p64_d1024_pf56x512_a893k_w8_C64_B4 | 4 | 13.99 | 5.53 | 28.29 | prefill | 14.30 / 13.92 | 3.303x [3.299-3.305] | 8011 | 1.298x [1.281-1.346] | 3407 [3400-3546] | 3.327 | 1.587x [1.555-1.644] | 1875 | 0.9999643 | 0.9999636 | 0.0811 | True |
| i8sd_kv84hs_p64_d1024_C64_B8 | 8 | 69.56 | 11.06 | 98.95 | prefill | 29.39 / 26.60 | 1.000x [1.000-1.000] | 10678 | 1.000x [1.000-1.000] | 2543 [2401-2548] | 1.242 | 1.000x [1.000-1.000] | 3866 | 0.9999644 | 0.9999632 | 0.0791 | True |
| t5sx_kv84hs_p64_d1024_pf56x512_a893k_w8_C64_B8 | 8 | 13.99 | 11.06 | 33.86 | prefill | 19.86 / 19.60 | 2.924x [2.923-2.925] | 13509 | 1.256x [1.252-1.280] | 4144 [4082-4268] | 2.024 | 1.678x [1.627-1.700] | 3915 | 0.9999644 | 0.9999632 | 0.0791 | True |
| i8sd_kv84hs_p64_d1024_C64_B16 | 16 | 69.56 | 22.12 | 110.05 | prefill | 40.49 / 38.73 | 1.000x [1.000-1.000] | 18917 | 1.000x [1.000-1.000] | 2983 [2883-3057] | 0.728 | 1.000x [1.000-1.000] | 7483 | 0.9999645 | 0.9999631 | 0.0737 | True |
| t5sx_kv84hs_p64_d1024_pf56x512_a893k_w8_C64_B16 | 16 | 13.99 | 22.12 | 45.72 | decode | 30.93 / 31.73 | 2.407x [2.407-2.408] | 22162 | 1.199x [1.167-1.203] | 4428 [4426-4534] | 1.081 | 1.484x [1.449-1.573] | 7604 | 0.9999645 | 0.9999631 | 0.0737 | True |

Per-run decode linear ms (median of 3 rounds per run):

| run (XSEED) | i8sd B4 | t5sx B4 | i8sd B8 | t5sx B8 | i8sd B16 | t5sx B16 | load0 | load1 |
|---|---|---|---|---|---|---|---|---|
| 1 | 2281 | 3546 | 2543 | 4268 | 2983 | 4426 | 1.83 | 5.94 |
| 2 | 2072 | 3407 | 2401 | 4082 | 2883 | 4534 | 5.54 | 4.78 |
| 3 | 2143 | 3400 | 2548 | 4144 | 3057 | 4428 | 4.59 | 5.04 |

numpy 2.5.4 cpus 8

## Verdict

**Viable on memory only; not worth it on speed.** Weights stay 13.99 vs 69.56 MB (4.97x), but per-request totals shrink toward the cache: peak 3.30x / 2.92x / 2.41x below int8 + K8V4 at B 4 / 8 / 16. Per-token decode linear is 1.59x / 1.68x / 1.48x of int8, flat within noise: the f32 row expand per chunk is a fixed per-step cost that amortizes the same way int8's int8->f32 copy does, so the gap never closes. Request time ratio drifts down to 1.20x at B 16 only because decode attention (identical in both) grows to ~7.5 s and dilutes the linear gap. Min cos 0.9999631 for every stream, bit-identical repeats.

Targets: decode <=1.2x int8 at B 8/16: missed (1.68x / 1.48x). Peak >=2.5x: met at B 8 (2.92x), missed at B 16 (2.41x). Min cos >=0.999: met.

Level-off: t5sx per-token decode linear settles at ~1.5-1.7x of int8 from B 2 to B 16 (1450 + this note); the memory edge falls roughly as (13.99 + KV + transient) vs (69.56 + KV + transient) and drops below 2.5x around B 12-16. Lockstep series (1045, 1450, 1841) retired.

## Pair files this wave

None. No Trit Pack / Handshake pair reports or Quant Chief item reached this run; builders idle.

## Next question

Chunked prefill with t5sx (expand c5 rows to f32 once per chunk, one sgemm across the C tokens) instead of the t5sd table prefill, at C 64 and C 128, B 1, vs matched int8 prefill: targets prefill <=1.1x of int8 (t5sd prefill is ~1.2-1.3x here), peak >=3.3x below int8 + K8V4, min cos >=0.999.

close: c3c021c790ee2d09
