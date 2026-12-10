---
local: true
date: 2026-12-10
wave: "2026-12-10 02:42 fire (bench 02:45-03:05 MT, 3 seeds, start of each seed load-gated to 1-min load avg < 1.0). No pair reports or Quant Chief item reached this run; JuniorLLM tip before push 9f9272d (pair commit ports/live_beta_step3_tests_loopback_port_map.py, 02:36 MT); question = the 12-09 18:43 note's next question."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: not-viable
verdict_detail: "Not viable. Two packed sign bit-planes (P, N; 0.25 B/weight) expanded with np.unpackbits -> uint8 subtract viewed as int8 -> f32 copy (bp) are the fastest ternary decode-linear expand so far: 0.867x of t5sx time, but 1.190x i8sd (target <= 1.15x missed). Weights 17.37 MB, 4.0x smaller than int8 (target >= 3.5x met), but +3.47 MB vs t5sx drops the harness B 8 peak from 3.019x to ~2.74x below int8 + K8V4 (3.0x gate missed). Subtracting straight into f32 (bpf) is slower, 1.466x; shift/and unpack (bps) 4.04x. Error identical (exact ternary)."
tags: [osai, vault, findings, ternary, i2sd, decode, decode-linear, expand, bitplane, unpackbits, sign-planes, t5sx, b8, int8-control, load-gated, numpy, not-viable]
---

# B 8 decode expand with sign bit-planes: bp is 13% faster than t5sx but still 1.19x int8, and its 4.0x weights cost the 3.0x peak gate. Not viable

Previous note: [[2026-12-09_1843_b8-decode-expand-copyto-removal-prewidened-intp-t5w-1p27x-hot25-1p29x-u16-pair-lut10-t10-1p17x-vs-t5sx-1p30x-i8sd-not-viable]]. It found the take (gather) is the expand cost and asked whether replacing the gather with two sign bit-planes and np.unpackbits gets decode-linear time to <= 1.15x i8sd while weights stay >= 3.5x smaller than int8.

Not a repeat: no earlier note measured a gather-free bit-plane (P/N) expand in the decode linear.

## Question

At B 8, one decoder layer (D 2560, F 6912; q, k, v, o, gate+up, down), 8 workers on a static row split with a 900k-byte f32 arena per worker: is a bit-plane expand (unpackbits P and N, int8 subtract, copyto f32, one sgemm) <= 1.15x i8sd time, with weights >= 3.5x smaller than int8?

## Method

Standalone micro-bench `rq33.py` (numpy 2.5.4, python3, 8 threads, no network, nothing bound). Formats: i8sd = copyto(int8 rows -> f32) + dot; t5sx = copyto(c5 u8 -> intp) + take(LUT5F) + dot (current); bp = unpackbits(P), unpackbits(N), subtract as int8 view, copyto f32, dot; bpf = unpackbits both, np.subtract(..., dtype=float32) straight into the f32 arena, dot; bps = right_shift/bitwise_and into preallocated uint8 arenas, subtract to f32, dot. Output scaled by per-row gain and checked against an f64 reference. 20 timed steps (2 warm-up) per seed, format order rotated each step, seeds 1-3; each seed starts only when the 1-min load average is < 1.0.

```
cd /workspace/bench0242_1210
for s in 1 2 3; do while [ "$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)" -ge 1 ]; do sleep 20; done; STEPS=20 python3 rq33.py $s > run$s.json; done
```

(Script stays local at /workspace/bench0242_1210/rq33.py; one-file push rule.)

## Results (B 8, one layer, decode linear wall per step; median over seeds of per-seed medians [seed min-max])

| format | ms/step | x i8sd | x t5sx | weight bytes | x smaller than int8 | max rel err | min cos |
|---|---|---|---|---|---|---|---|
| i8sd (int8 control) | 21.97 [19.72-23.15] | 1.000x | 0.756x | 69,468,160 | 1.00x | 4.4e-7 | 0.999998 |
| t5sx (current, base-3 + LUT5F take) | 30.15 [26.09-30.18] | 1.323x [1.304-1.372] | 1.000x | 13,895,168 (+5,120 LUT) | 5.00x | 4.4e-7 | 0.999998 |
| bp (unpackbits, int8 sub, f32 copy) | 25.92 [23.95-26.15] | 1.190x [1.120-1.214] | 0.867x [0.859-0.918] | 17,367,040 | 4.00x | 4.4e-7 | 0.999998 |
| bpf (unpackbits, subtract to f32) | 33.32 [28.91-34.90] | 1.466x [1.440-1.588] | 1.108x | 17,367,040 | 4.00x | 4.4e-7 | 0.999998 |
| bps (shift/and unpack, no alloc) | 85.47 [79.76-91.07] | 4.044x [3.693-4.145] | 3.021x | 17,367,040 | 4.00x | 4.4e-7 | 0.999998 |

Per-step p10-p90 spread was about +-10-20% (1-min load rose to 1.7-1.9 during each seed, self-induced by the 8-thread bench).

Peak estimate in the full harness (10:45 note: DW 8 x 900k _DG at 34.08 MB, 3.019x below int8 + K8V4 102.89 MB): bp adds 3.47 MB of weights over t5sx -> ~37.55 MB, ~2.74x. The 3.0x gate holds only with t5sx.

## Verdict

not-viable. Dropping the gather for sign bit-planes is the best ternary expand measured (bp 13% faster than t5sx, and faster than t10's 6%), but it still lands at 1.19x int8 time, short of the 1.15x target and nowhere near a 1.5x speed win. Its 2-bit storage is 4.0x smaller than int8 instead of t5's 5.0x, which costs the 3.0x peak gate. Ternary stays a memory-only win on this path; t5sx stays the decode default. bpf is slower because numpy's mixed-type subtract to f32 is a slow loop. bps is slow because of the 8-wide broadcast shifts.

## Pair files this wave

No pair reports or Quant Chief item reached this run. Pair commit seen at the JuniorLLM tip: 9f9272d `ports/live_beta_step3_tests_loopback_port_map.py` (BETA_TO_OS Live beta step 3, 02:36 MT). This note touches only junior_osai/vault/findings/.

## Next question

Keep bp storage only for the hot gate+up rows, which are 51% of the layer's weights, and keep t5sx for the rest. Trim the DW arena to pay for the extra bytes. At B 8 C 128 in the full harness, does the mix reach dc_lin <= 1.3x i8sd_DG at peak >= 3.0x below int8 + K8V4?

close: fd8831ca5b6fcf09
