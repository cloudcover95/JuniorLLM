---
local: true
date: 2026-11-28
wave: "2026-11-28 14:45 slot (fired 14:45 MT, ran ~14:46–14:51 MT; no pair reports for this wave reached this lane; Quant Chief has named no eligible item: builders idle, ROADMAP.md / BETA_TO_OS.md exhausted)"
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: "not-viable (whole-prompt prefill B 512 / 1024, W 8 pool, full bitnetd layer, ctx-free: u16dmm_gd2 = one 8-trit uint16 LUT take per gd2 chunk, cast int8 -> f32, x @ tile.T, on the exact i8dmm_gd2 chunk list. The <= 1.05x bar is met: u16dmm/i8dmm_gd2 is 1.036–1.043x at B 512 and 1.031–1.039x at B 1024 (down from 1.07–1.13x at B 256 in the 10:55 note), and best u16 / best int8 is 1.049–1.071x and 1.031–1.068x. But the ratio never goes below 1.0 in any run median (per-round minimum 0.956): the dot stage is compute-bound and the same for both (u16 368–421 vs int8 371–446 worker cpu-ms at B 512, 721–805 vs 744–766 at B 1024), so the 3.98x smaller weight stream does not show up as speed. The take stays flat at ~20–27 cpu-ms per layer, 5% of u16 worker cpu at B 512 and 3% at B 1024, which is about the whole residual gap. u16 converges to int8 from above and does not pass it. Error <= 1.63e-6 vs the float64 ternary reference (cos 1.0), trits exact; int8 <= 5.67e-6. Memory is unchanged and already known: 17.46 vs 69.56 MB of weights (3.98x). No new 1.5x speed or memory win)"
tags: [osai, vault, findings, ternary, i2sd, bitnetd, prefill, whole-prompt-prefill, thread-pool, guided-schedule, gd2, lut-expand, uint16, eight-trit-pack, base-3, 2-bit, np-take, x-at-tile-t, k-blocking, np-matmul, compute-bound, int8-control, int8, numpy, not-viable]
---

# Whole-prompt prefill (B 512 / 1024): u16dmm comes within 1.03–1.04x of i8dmm but never passes it; the take is 3–5% and the dot is compute-bound

The 10:55 note ([[2026-11-28_1055_u16dmm-take-per-gd2-chunk-x-at-tile-t-vs-i8dmm-gd2-w8-pool-b64-b128-b256-gap-1p21-1p25x-b64-1p12-1p18x-b128-1p07-1p13x-b256-take-share-8-19pct]]) put the u16 take in front of the i8dmm kernel (same gd2 chunk list, x @ tile.T) and brought the u16 / int8 prefill gap down to 1.21–1.25x at B 64, 1.12–1.18x at B 128 and 1.07–1.13x at B 256. What was left was a flat per-layer take (~17–23 cpu-ms) that does not grow with B. It asked whether, with a whole prompt in one weight pass at B 512 / 1024, the ratio falls to <= 1.05x, and whether the 3.98x smaller weight stream then gives a speed edge (ratio < 1.0).

## Question

On the W 8 pool layer (full bitnetd layer, ctx-free), at B 512 and 1024: does u16dmm_gd2 / i8dmm_gd2 fall to <= 1.05x (take share ~2–4%)? Does it drop below 1.0, so that ternary weights become faster than int8 at prefill? Or does the dot stage stay compute-bound, so that u16 converges to int8 from above and never passes it?

## Method

- Box: 8 CPUs (Xeon, L2 2 MiB per core), numpy 2.5.4, OPENBLAS_NUM_THREADS=1, W 8 thread pool, nothing bound, no network, python3 + numpy only. The box is shared with other agents (load avg at run start in the bytes line below), so ratios are taken within a run (same rounds, rotated order).
- Base: /workspace/bench1445_1128/v16r.py is bench1055_1128/v16q.py with the kernels and harness unchanged (it execs /workspace/bench1855_1127/v16x.py without main() → v16m → v16k → v16t → v16d → v16.py: same weights, P16 8-trit uint16 pack with exact trit round-trip asserts, gd2 schedule, i8dmm kernel mk_8, profiling hooks). Only three things change: B is (512, 1024), the matmul tmp scratch is 1024 × 256 floats, and the configs are cut to the four row-major gd2 kernels. u16dmm128 / i8dmm128 / u16gfk_st are dropped because at B 256 they were no faster (u16gfk_st was 1.58–1.70x slower).
- Configs: **u16dmm_gd2** (per gd2 chunk: np.take(LUT16U, PR[r0:r1]) → int8 tile → np.copyto f32 → np.matmul(x, tile.T)), **u16dmk_gd2** (same, down site K-blocked at Kc 1728), and controls **i8dmm_gd2** / **i8dmk_gd2** (int8 → f32 → x @ tile.T on the same chunk list, kind "8d", T 128 → 256-row chunks then 64-row tail).
- Reference: each run draws a 1024-row XREFP (rng XSEED + 2000) and builds a float64 reference from the trits decoded from P16 (int8: F8 Q) times g in float64. That path is first checked against the original wf64 reference on XREF[:32]: ternary differs by 0.0, int8 by 9.9e-8, asserted ternary <= 1e-12 and int8 <= 1e-6. The P16 decode is asserted to equal the t5-pack trits at every site.
- Timing: per B, 7 rounds × 5 reps of the plain layer, config order rotated per round. Reported as median of round medians, round min–max, per-round ratios, and token-layers/s (B / layer time). Then 9 instrumented layers per config give stage worker-ms (wall/cpu summed over workers) and the take share. Three runs, XSEED 1/2/3, about 1.6 min each.
- Command: `cd /workspace/bench1445_1128 && for s in 1 2 3; do OPENBLAS_NUM_THREADS=1 XSEED=$s python3 v16r.py run$s.json > run$s.txt; done; python3 agg.py` (v16r.py is built from bench1055_1128/v16q.py by patch.py; the full v16r.py is inlined below.)

## Results

Below: layer ms, ratios (a/b > 1 means b is faster), stage worker-ms (wall/cpu, runs 1, 2, 3; int8 kernels have no take stage), error and take share. best_* picks the fastest config of that group within each run (best_u16 = u16dmm / u16dmk; best_i8 = i8dmm / i8dmk). For reference, at B 256 the 10:55 note had u16dmm/i8dmm_gd2 at 1.07–1.13x with a take share of 8–9%.

Bytes: weights u16 17,458,176 B vs int8 69,559,296 B (3.98x); LUT u64 52,488 B; down f32 sub-tile 1,769,472 B. Load avg at run start: 1.83, 3.82, 3.57.

| B | config | layer ms, median of round medians [round min–max], runs 1 / 2 / 3 | token-layers/s (run 1) |
|---|---|---|---|
| 512 | u16dmm_gd2 | 82.33 [81.42–90.25], 82.94 [75.85–85.81], 78.32 [75.08–86.88] | 6219 |
| 512 | u16dmk_gd2 | 85.89 [80.11–89.82], 84.83 [76.92–86.39], 79.68 [76.54–85.49] | 5961 |
| 512 | i8dmm_gd2 | 78.94 [76.10–85.65], 80.07 [70.75–81.89], 75.24 [72.74–77.40] | 6486 |
| 512 | i8dmk_gd2 | 76.84 [75.44–83.91], 78.57 [72.81–84.93], 74.69 [73.01–85.28] | 6663 |
| 1024 | u16dmm_gd2 | 153.31 [152.67–158.34], 156.98 [152.07–163.44], 159.52 [146.72–193.81] | 6679 |
| 1024 | u16dmk_gd2 | 154.85 [150.02–159.37], 160.55 [154.37–169.29], 161.02 [152.02–184.02] | 6613 |
| 1024 | i8dmm_gd2 | 148.18 [144.02–152.86], 152.28 [147.97–156.53], 153.50 [143.72–171.21] | 6910 |
| 1024 | i8dmk_gd2 | 148.12 [145.65–151.93], 152.26 [149.57–156.87], 149.38 [144.57–180.21] | 6913 |

| B | ratio (a/b, >1 = b faster) | run 1 | run 2 | run 3 |
|---|---|---|---|---|
| 512 | u16dmm/i8dmm_gd2 | 1.043x [0.984–1.078] (u16dmm_gd2/i8dmm_gd2) | 1.036x [0.997–1.092] (u16dmm_gd2/i8dmm_gd2) | 1.041x [1.008–1.155] (u16dmm_gd2/i8dmm_gd2) |
| 512 | u16dmk/i8dmk_gd2 | 1.118x [1.036–1.149] (u16dmk_gd2/i8dmk_gd2) | 1.080x [1.016–1.170] (u16dmk_gd2/i8dmk_gd2) | 1.067x [0.955–1.171] (u16dmk_gd2/i8dmk_gd2) |
| 512 | u16dmk/i8dmm_gd2 | 1.088x [1.030–1.088] (u16dmk_gd2/i8dmm_gd2) | 1.060x [1.040–1.135] (u16dmk_gd2/i8dmm_gd2) | 1.059x [0.989–1.170] (u16dmk_gd2/i8dmm_gd2) |
| 512 | best_u16/best_i8 | 1.071x [0.970–1.145] (u16dmm_gd2/i8dmk_gd2) | 1.056x [1.009–1.077] (u16dmm_gd2/i8dmk_gd2) | 1.049x [1.004–1.069] (u16dmm_gd2/i8dmk_gd2) |
| 1024 | u16dmm/i8dmm_gd2 | 1.035x [1.001–1.060] (u16dmm_gd2/i8dmm_gd2) | 1.031x [1.003–1.063] (u16dmm_gd2/i8dmm_gd2) | 1.039x [0.956–1.309] (u16dmm_gd2/i8dmm_gd2) |
| 1024 | u16dmk/i8dmk_gd2 | 1.045x [0.998–1.088] (u16dmk_gd2/i8dmk_gd2) | 1.054x [1.016–1.090] (u16dmk_gd2/i8dmk_gd2) | 1.078x [1.021–1.114] (u16dmk_gd2/i8dmk_gd2) |
| 1024 | u16dmk/i8dmm_gd2 | 1.045x [0.992–1.084] (u16dmk_gd2/i8dmm_gd2) | 1.054x [1.026–1.086] (u16dmk_gd2/i8dmm_gd2) | 1.049x [0.993–1.198] (u16dmk_gd2/i8dmm_gd2) |
| 1024 | best_u16/best_i8 | 1.035x [1.007–1.082] (u16dmm_gd2/i8dmk_gd2) | 1.031x [0.969–1.054] (u16dmm_gd2/i8dmk_gd2) | 1.068x [1.009–1.187] (u16dmm_gd2/i8dmk_gd2) |

| B | config | take | cast | mm / dot |
|---|---|---|---|---|
| 512 | u16dmm_gd2 | 38.9/21.6, 40.3/22.8, 37.8/19.9 | 18.7/15.7, 21.2/18.2, 17.3/14.4 | 381.4/371.7, 433.1/421.4, 372.6/368.0 |
| 512 | u16dmk_gd2 | 38.4/21.5, 36.6/20.4, 38.0/20.1 | 17.1/14.2, 18.0/13.0, 15.6/12.8 | 384.0/378.4, 384.8/378.0, 384.4/381.4 |
| 512 | i8dmm_gd2 | –, –, – | 25.7/19.6, 29.0/24.5, 23.4/18.4 | 388.2/376.6, 454.8/446.2, 379.3/371.1 |
| 512 | i8dmk_gd2 | –, –, – | 28.7/19.6, 28.3/20.1, 25.1/17.1 | 384.7/375.9, 415.6/405.9, 379.3/371.0 |
| 1024 | u16dmm_gd2 | 41.3/22.1, 45.4/26.6, 42.4/22.1 | 19.0/16.0, 26.8/21.8, 20.6/16.0 | 730.5/721.6, 807.7/770.5, 743.4/728.1 |
| 1024 | u16dmk_gd2 | 40.9/22.5, 45.0/26.2, 43.1/25.1 | 17.7/14.9, 25.5/18.5, 21.9/18.4 | 761.7/745.6, 811.6/772.8, 808.3/804.2 |
| 1024 | i8dmm_gd2 | –, –, – | 27.4/20.8, 31.2/23.7, 30.9/20.5 | 759.4/747.4, 810.2/766.0, 755.7/743.7 |
| 1024 | i8dmk_gd2 | –, –, – | 28.8/20.6, 30.6/21.8, 29.0/20.5 | 758.7/747.3, 799.9/751.5, 767.7/747.6 |

| B | config | max abs err vs ref, runs 1 / 2 / 3 | cos (min) | instr identical |
|---|---|---|---|---|
| 512 | u16dmm_gd2 | 1.36e-06, 1.45e-06, 1.32e-06 | 1.000000000000 | True |
| 512 | u16dmk_gd2 | 1.36e-06, 1.51e-06, 1.37e-06 | 1.000000000000 | True |
| 512 | i8dmm_gd2 | 4.96e-06, 5.19e-06, 4.97e-06 | 1.000000000000 | True |
| 512 | i8dmk_gd2 | 5.32e-06, 5.17e-06, 5.18e-06 | 1.000000000000 | True |
| 1024 | u16dmm_gd2 | 1.63e-06, 1.45e-06, 1.40e-06 | 1.000000000000 | True |
| 1024 | u16dmk_gd2 | 1.52e-06, 1.51e-06, 1.37e-06 | 1.000000000000 | True |
| 1024 | i8dmm_gd2 | 5.67e-06, 5.22e-06, 5.39e-06 | 1.000000000000 | True |
| 1024 | i8dmk_gd2 | 5.32e-06, 5.44e-06, 5.18e-06 | 1.000000000000 | True |

| B | config | take share of worker cpu-ms (take / (take + cast + dot)), runs 1 / 2 / 3 |
|---|---|---|
| 512 | u16dmm_gd2 | 5%, 5%, 5% |
| 512 | u16dmk_gd2 | 5%, 5%, 5% |
| 1024 | u16dmm_gd2 | 3%, 3%, 3% |
| 1024 | u16dmk_gd2 | 3%, 3%, 3% |

## Verdict

**not-viable.** The take does amortize as predicted. u16dmm_gd2 / i8dmm_gd2 goes from 1.21–1.25x at B 64, 1.12–1.18x at B 128 and 1.07–1.13x at B 256 (10:55) to 1.036–1.043x at B 512 and 1.031–1.039x at B 1024, so the <= 1.05x bar is met in every run at both sizes. Best u16 / best int8 (the fastest int8 here is usually i8dmk) is 1.049–1.071x at B 512 and 1.031–1.068x at B 1024. The down-K-blocked u16dmk is a little worse than plain u16dmm at these sizes (1.07–1.12x vs i8dmk at B 512, 1.05–1.08x at B 1024). But no run median goes below 1.0. Some single rounds do (minimum 0.956), but that is noise at the ~±5% level on a shared box. The profile says why. The dot stage (np.matmul x @ tile.T in f32) is compute-bound and the same for both formats, at roughly 370–450 worker cpu-ms at B 512 and 720–805 at B 1024 for either kernel. Both formats expand to the same f32 tile before the matmul, so the 3.98x smaller weight stream only saves bytes that were never the bottleneck at these B. The u16 cast is slightly cheaper than the int8 cast (13–22 vs 17–25 cpu-ms), because the take writes the int8 tile into a cache-hot scratch. The take itself stays flat at 20–27 cpu-ms per layer: 5% of u16 worker cpu at B 512 and 3% at B 1024. That is about the whole residual gap. So u16 converges to int8 from above and does not pass it: at prefill, ternary storage costs ~3–4% speed and gives no speed edge. Its value is the known 3.98x weight-memory win (17.46 vs 69.56 MB), which this wave did not change. Runs 2 and 3 started at load avg 3.8 / 3.6 (other agents on the box), but the ratios are within-run and agree across runs. Error: u16 <= 1.63e-6 vs the float64 ternary reference (cos 1.0), trits exact (pack round-trip asserted); int8 <= 5.67e-6 vs the int8 reference; instrumented and plain outputs identical everywhere.

## Pair files this wave

No Trit Pack / Handshake / Quant Chief pair report for the 2026-11-28 14:45 wave reached this lane, and no Chief-named item was found (pairs idle), so this fire took the chained question from the 10:55 note. This note only adds one new file under junior_osai/vault/findings/; HEAD at clone and the last-6-hours check are in the push commit message.

## Next question

The prefill line is now closed: from B 64 to B 1024, u16 approaches int8 from above (1.25x → 1.03x) and never passes it, because the dot is compute-bound f32 on the same expanded tile. Ternary's only measured edge is the 3.98x weight bytes, which matters where the weight stream is the bottleneck, i.e. decode. Next, one end-to-end request on the W 8 pool layer: a 1024-token prompt (u16dmm_gd2 vs i8dmm_gd2 prefill) followed by 256 decode steps at B 1 (each format's best decode kernel from the 11-27 notes). Total layer-ms per request and resident weight bytes: does the decode share make total request time favour u16 (ratio < 1.0), or does the ~3% prefill penalty plus decode parity keep it at >= 1.0, leaving memory as the only win?

## Script (v16r.py)

```python
#!/usr/bin/env python3
"""V16R: whole-prompt prefill B 512 / 1024 for u16dmm_gd2 / u16dmk_gd2 (8-trit uint16 LUT take per gd2 chunk -> int8 tile -> f32 -> x @ tile.T)
vs int8 i8dmm_gd2 / i8dmk_gd2, W 8 pool, full bitnetd layer, ctx-free, 14:4x MT 11/28. Base: bench1055_1128/v16q.py (copied below, kernels unchanged);
only BS -> (512, 1024), TMPN -> 1024 * 256, configs trimmed to the four row-major gd2 kernels (u16dmm128 / i8dmm128 / u16gfk_st dropped: no faster at B 256).
Question: does the flat take cost (~17-23 cpu-ms/layer) amortize so that u16 / int8 <= 1.05x, or even < 1.0 from the 3.98x smaller weight stream?
Usage: OPENBLAS_NUM_THREADS=1 XSEED=s python3 v16r.py out.json
Earlier V16Q doc:
V16Q: u16dmm (8-trit uint16 LUT take per gd2 chunk -> int8 tile -> f32 -> x @ tile.T, the i8dmm orientation) vs int8 i8dmm_gd2,
prefill chunks B 64 / 128 / 256, W 8 pool, full bitnetd layer, ctx-free, 10:5x MT 11/28. Base: bench0555_1128/v16p.py (copied below, kernels unchanged).
New row-major kernels (x (B, in), y (B, out)), run under the gd2 guided chunk queue, one np.take(LUT16U) per chunk:
  u16dmm_gd2    : chunk list identical to i8dmm_gd2 (kind "8d", T 128 -> 256-row chunks, then 64-row tail chunks); take chunk, cast int8 -> f32 (n, in),
                  np.matmul(x, tile.T) -> tmp (B, n) -> y[:, rows]  (exactly mk_8 / i8dmm with the take in front of the cast)
  u16dmm128_gd2 : same, chunk-size variant: 128-row chunks then 64-row tail at every site (kind "x128"); control i8dmm128_gd2 (i8dmm on the same list)
  u16dmk_gd2    : u16dmm_gd2 with the down site K-blocked at Kc 1728 (control i8dmk_gd2 = int8 one-matmul with the same K-blocking)
Link to 05:55: u16gfk_st (05:55 best u16 at B 128, weight-major fused take). XREFP has max(BS) = 256 rows.
Earlier V16G doc:
Base: /workspace/bench1855_1127/v16x.py exec'd without main() (-> v16m -> v16k -> v16t -> v16d -> v16.py: same weights, P16 8-trit uint16 pack
with exact trit round-trip asserts, float64 refs, st / dy / gd2 schedules, u16ad / i8dmm kernels, profiling hooks).
New weight-major kernels (xT (in, B), yT (out, B)), static split, one np.take(LUT16U) per worker range:
  u16gft{R}_st : cast R-row int8 tile -> f32 (R, in) -> np.matmul(tile, xT, out=yT[rows]); R 256 / 128
  u16gfk_st    : same, R 256, down site K-blocked at Kc 1728 (f32 sub-tile 1,769,472 B), tmp (m, B) accumulate
Controls: u16ad_st (row-major B-adaptive, 18:55 best u16), i8g_gd2 (weight-major int8 cast + tile @ xT, T 128), i8dmm_gd2 (int8 x @ tile.T, T 128),
          i8g_st (weight-major int8, static split, T 256).
Usage (V16G): OPENBLAS_NUM_THREADS=1 XSEED=s python3 v16g.py out.json
Usage: OPENBLAS_NUM_THREADS=1 XSEED=s python3 v16q.py out.json"""
import json, os, sys
import numpy as np
_S = open("/workspace/bench1855_1127/v16x.py").read(); _S = _S[:_S.rstrip().rfind("main()")]
_argv = sys.argv; exec(compile(_S, "v16x.py", "exec")); sys.argv = _argv
ROUNDS, REPS, PROF = 7, 5, 9
BS = (512, 1024); TMPN = 1024 * 256
def mk_g(R, KC):
    def r(PR, xT, yT, r0, r1, T, w, i):
        q = PR.shape[1]; n = r1 - r0; P = PRF[0]; B = xT.shape[1]; kc = KC if (KC and i > D) else i
        su = scr(("u16f", w), (RMAX * Q8,), np.uint64)[:n * q].reshape(n, q); s8 = su.view(np.int8).reshape(n, q * 8)
        sb = scr(("gm", w), (256 * F,), np.float32); tmp = scr(("gt", w), (TMPN,), np.float32)
        if P: t0 = pc(); c0 = tt()
        np.take(LUT16U, PR[r0:r1], out=su)
        if P: _add(w, "take", pc() - t0, tt() - c0)
        for a in range(0, n, R):
            m = min(R, n - a); yv = yT[r0+a:r0+a+m]
            for j, k0 in enumerate(range(0, i, kc)):
                k1 = min(i, k0 + kc); s = sb[:m * (k1 - k0)].reshape(m, k1 - k0)
                if P: t0 = pc(); c0 = tt()
                np.copyto(s, s8[a:a+m, k0:k1], casting="unsafe")
                if P: _add(w, "cast", pc() - t0, tt() - c0); t0 = pc(); c0 = tt()
                if kc == i: np.matmul(s, xT, out=yv)
                else:
                    t = tmp[:m * B].reshape(m, B); np.matmul(s, xT[k0:k1], out=t)
                    if j == 0: yv[...] = t
                    else: np.add(yv, t, out=yv)
                if P: _add(w, "mm", pc() - t0, tt() - c0)
    return r
KF["u16gft256"] = mk_g(256, 0); KF["u16gft128"] = mk_g(128, 0); KF["u16gfk"] = mk_g(256, 1728)
def mk_ud(KC):
    def r(PR, x, y, r0, r1, T, w, i):
        q = PR.shape[1]; n = r1 - r0; P = PRF[0]; B = x.shape[0]; kc = KC if (KC and i > D) else i; assert n <= 256 and q * 8 == i
        su = scr(("udm", w), (256 * Q8,), np.uint64)[:n * q].reshape(n, q); s8 = su.view(np.int8).reshape(n, q * 8)
        sb = scr(("udf", w), (256 * F,), np.float32); tmp = scr(("udt", w), (TMPN,), np.float32); yv = y[:, r0:r1]
        if P: t0 = pc(); c0 = tt()
        np.take(LUT16U, PR[r0:r1], out=su)
        if P: _add(w, "take", pc() - t0, tt() - c0)
        for j, k0 in enumerate(range(0, i, kc)):
            k1 = min(i, k0 + kc); s = sb[:n * (k1 - k0)].reshape(n, k1 - k0)
            if P: t0 = pc(); c0 = tt()
            np.copyto(s, s8[:, k0:k1], casting="unsafe")
            if P: _add(w, "cast", pc() - t0, tt() - c0); t0 = pc(); c0 = tt()
            t = tmp[:B * n].reshape(B, n); np.matmul(x[:, k0:k1], s.T, out=t)
            if j == 0: yv[...] = t
            else: np.add(yv, t, out=yv)
            if P: _add(w, "dot", pc() - t0, tt() - c0)
    return r
KU = {"u16dmm": (mk_ud(0), "8d"), "u16dmm128": (mk_ud(0), "x128"), "u16dmk": (mk_ud(1728), "8d")}
K8X = {"8dmm128": (K8["8dmm"], "x128")}
_mm_q = mm
def mm(k, a, kind, T, mode, rec):
    if kind not in KU and kind not in K8X: return _mm_q(k, a, kind, T, mode, rec)
    CUR[0] = k; B = a.shape[0]
    if kind in KU: P = P16[k]; R = P["PR"]; i = P["inp"]; fn, ck = KU[kind]
    else: P = par.F8[k]; R = P["Q"]; i = R.shape[1]; fn, ck = K8X[kind]
    out = R.shape[0]; x = np.ascontiguousarray(a, np.float32); y = np.empty((B, out), np.float32)
    run_site(fn, R, x, y, out, T, i, mode, rec, k, ck)
    y *= P["g"]; return np.split(y, P["split"], axis=1) if len(P["split"]) else [y]
C = {"u16dmm_gd2": ("u16dmm", 128, "gd2"), "u16dmk_gd2": ("u16dmk", 128, "gd2"), "i8dmm_gd2": ("8dmm", 128, "gd2"), "i8dmk_gd2": ("8dmk", 128, "gd2")}
UD = ["u16dmm_gd2", "u16dmk_gd2"]; U = UD; UG = U; I8 = ["i8dmm_gd2", "i8dmk_gd2"]
def wq64(k, bits):
    if bits == 2: P = P16[k]; o, q = P["PR"].shape; return L16[P["PR"]].reshape(o, q * 8)[:, :P["inp"]].astype(np.float64) * P["g"].astype(np.float64)[:, None]
    P = par.F8[k]; return P["Q"].astype(np.float64) * P["g"].astype(np.float64)[:, None]
def layer_refq(x, bits):
    x = x.astype(np.float64); r = lambda a: a / np.sqrt(np.mean(a ** 2, axis=-1, keepdims=True) + 1e-6); sg = lambda a: a / (1 + np.exp(-a))
    mm_ = lambda a, k: a @ wq64(k, bits).T
    qkv = mm_(r(x), "qkv"); v = qkv[:, D + KVH * HD:]
    att = np.repeat(v.reshape(-1, KVH, HD), QH // KVH, axis=1).reshape(-1, D)
    x2 = x + mm_(att, "o"); gu = mm_(r(x2), "gu"); z = sg(gu[:, :F]) * gu[:, F:]
    return x2 + mm_(z, "down")
for k in SITES:   # trit pack round-trip re-asserted here (P16 decode == trits of the t5 pack)
    P = P16[k]; o, q = P["PR"].shape; assert np.array_equal(L16[P["PR"]].reshape(o, q * 8)[:, :P["inp"]], L5[P5[k]["PR"]].reshape(o, -1)[:, :P["inp"]]), k
REFCHK = {b: float(np.abs(layer_refq(XREF, b) - REF[b]).max()) for b in (2, 8)}; assert REFCHK[2] <= 1e-12 and REFCHK[8] <= 1e-6, REFCHK   # int8: F8 g is float32 vs base m8 (~1e-7)
XREF = np.random.default_rng(int(os.environ.get("XSEED", "1")) + 2000).standard_normal((max(BS), D)).astype(np.float32)
REF = {b: layer_refq(XREF, b) for b in (2, 8)}
def main():
    seed = int(os.environ.get("XSEED", "1")); res = dict(xseed=seed, numpy=np.__version__, cpus=os.cpu_count(), W=W, RMAX=RMAX, load=os.getloadavg(), time={}, prof={}, err={}, refchk=REFCHK)
    W8 = sum(par.F8[k]["Q"].nbytes + par.F8[k]["g"].nbytes for k in SITES); W16 = sum(P16[k]["PR"].nbytes + P16[k]["g"].nbytes for k in SITES)
    res["bytes"] = dict(u16=W16, int8=W8, int8_over_u16=W8 / W16, lut_u64=LUT16U.nbytes, subtile_f32=256 * 1728 * 4, refchk=REFCHK)
    print("bytes", res["bytes"], "load", res["load"], flush=True)
    names = list(C)
    for B in BS:
        xr = XREF[:B]; e = {}; outs = {}
        for c in names:
            PRF[0] = False; y0 = layer(xr, *C[c], []); PRF[0] = True; y1 = layer(xr, *C[c], []); PRF[0] = False; outs[c] = y0
            r = REF[8 if C[c][0].startswith("8") else 2][:B]
            e[c] = dict(mab=float(np.abs(y0 - r).max()), cos=cos(y0, r), instr_identical=bool(np.array_equal(y0, y1)))
        for c in U: e[c]["vs_u16dmk_mab"] = float(np.abs(outs[c] - outs["u16dmk_gd2"]).max())
        res["err"][f"B{B}"] = e; print(f"err B{B}", {c: (f"{v['mab']:.2e}", f"{v['cos']:.12f}", v["instr_identical"]) for c, v in e.items()}, flush=True)
        xb = np.random.default_rng(seed * 100 + B).standard_normal((B, D)).astype(np.float32); rm = {c: [] for c in names}
        for c in names: layer(xb, *C[c], [])
        for rd in range(ROUNDS):
            for c in names[rd % len(names):] + names[:rd % len(names)]:
                s = []
                for _ in range(REPS):
                    t0 = pc(); layer(xb, *C[c], []); s.append((pc() - t0) * 1e3)
                rm[c].append(float(np.median(s)))
        o = {c: dict(med=float(np.median(v)), lo=min(v), hi=max(v), rm=v, tok_s=B * 1e3 / float(np.median(v))) for c, v in rm.items()}; rat = {}
        def pr_(a, b, key):
            v = [p / q for p, q in zip(rm[a], rm[b])]; rat[key] = dict(r=o[a]["med"] / o[b]["med"], lo=min(v), hi=max(v), a=a, b=b)
        bu = min(U, key=lambda c: o[c]["med"]); bi = min(I8, key=lambda c: o[c]["med"])
        pr_("u16dmm_gd2", "i8dmm_gd2", "u16dmm/i8dmm_gd2"); pr_("u16dmk_gd2", "i8dmk_gd2", "u16dmk/i8dmk_gd2"); pr_("u16dmk_gd2", "i8dmm_gd2", "u16dmk/i8dmm_gd2")
        pr_(bu, bi, "best_u16/best_i8")
        res["time"][f"B{B}"] = dict(cfg=o, ratios=rat)
        for c in names: print(f"B{B} {c:16s} {o[c]['med']:8.3f} ms [{o[c]['lo']:.3f}-{o[c]['hi']:.3f}] {o[c]['tok_s']:.0f} tok-layer/s", flush=True)
        for k, v in rat.items(): print(f"B{B} ratio {k:26s} {v['r']:.3f}x (rounds {v['lo']:.3f}-{v['hi']:.3f}) [{v['a']}/{v['b']}]", flush=True)
        pr = {}; PRF[0] = True
        for c in names:
            per = {}
            for _ in range(PROF):
                for d in ACC: d.clear()
                rec = []; layer(xb, *C[c], rec); it = {}
                for (site, st), (dw, dc, n) in ((k, v) for d in ACC for k, v in d.items()):
                    a = it.setdefault(st, [0.0, 0.0]); a[0] += dw; a[1] += dc
                for st, v in it.items(): per.setdefault(st, []).append(v)
            pr[c] = {st: dict(wall=float(np.median([v[0] for v in L])) * 1e3, cpu=float(np.median([v[1] for v in L])) * 1e3) for st, L in per.items()}
            print(f"B{B} prof {c:16s} " + "  ".join(f"{st} {v['wall']:.1f}/{v['cpu']:.1f}ms" for st, v in pr[c].items()), flush=True)
        PRF[0] = False; res["prof"][f"B{B}"] = pr
    json.dump(res, open(sys.argv[1], "w"), indent=1)
main()
```

close: 1f687927fe245c31
