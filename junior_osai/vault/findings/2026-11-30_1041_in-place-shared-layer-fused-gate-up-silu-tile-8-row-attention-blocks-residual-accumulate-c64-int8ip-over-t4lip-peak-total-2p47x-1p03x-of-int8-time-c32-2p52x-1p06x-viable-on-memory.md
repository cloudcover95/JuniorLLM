---
local: true
date: 2026-11-30
wave: "2026-11-30 10:41 fire (fired 10:41 MT, ran ~10:42–11:35 MT; no Trit Pack / Handshake / Quant Chief pair report for this wave reached this lane; Quant Chief has named no eligible item: builders idle, ROADMAP.md / BETA_TO_OS.md exhausted)"
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: "viable (on memory; improves on c4791fa but misses this wave's targets). An in-place shared layer (rms via einsum with one output buffer; attention in (kv head, 8-query-row) blocks written straight into one att buffer with a 64x64 f32 causal tile instead of the f64 np.where mask; fused gate/up tile kernel that computes silu(g)*u per F-row tile so the 2F-wide gu output is never built; down accumulated straight into the residual), given to BOTH int8 and t4l. At C 64, int8ip / t4lip_p32d64 peak total is 2.471x (93.81 vs 37.96 MB, range 2.470–2.471) at 1.027x of matched int8 request time (0.986–1.066). That beats c4791fa's 2.25x (reproduced here as 2.256x), but just misses the 2.5x target and the <=1.0x time target. Against the old-layer int8 it is 2.648x at 1.084x. C 32 reaches 2.515x at 1.057x. Error is unchanged in kind: max abs 3.24e-6 vs float64 (old layer 2.64e-6), cos 0.9999999999999, bit-identical repeats. Shrinking the arena further with decode sub-blocks (s32) reaches 2.59x but makes decode 1.49x slower, because many small numpy calls serialize on the GIL."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, end-to-end, request, chunked-prefill, prefill, decode, kv-cache, attention, gqa, t-mac, activation-lut, four-trit-pack, in-place, out-param, fused-gate-up, silu, residual-accumulate, attention-blocking, causal-mask, rmsnorm, arena, tile-size, gil, thread-pool, tracemalloc, peak-memory, int8-control, int8, numpy, viable]
---

# In-place shared layer (fused gate/up silu tile, 8-row attention blocks, residual accumulate) for both int8 and t4l: at C 64, t4lip_p32d64 reaches 2.47x lower peak total than the matched int8 at 1.03x of its time, up from 2.25x. Viable on memory, but short of the 2.5x / <=1.0x targets

Previous note: [[2026-11-30_0547_arithmetic-base3-unpack-digit-major-uint8-pack-prefill-t4a-c64-int8-over-t4a-peak-total-2p06x-1p03x-of-int8-time-prefill-1p55x-slower-than-take-expand-not-viable]]. It found that an arithmetic base-3 unpack is about 1.55x slower per row than the 02:41 take-expand, so c4791fa's t4l_p32d64 (2.25x lower peak total than int8 at 1.015x of int8 time at C 64) stayed the best. Its next question: cut the shared prefill transient (about 27 MB for t4l, of which 10.6 MB is arena) with in-place rms / silu·u and reused buffers, with int8 getting the same in-place layer, to reach >=2.5x at <=1.0x of int8 time. No earlier note changed the shared layer code (rms, attention, silu, residual) or fused gate/up with silu at the tile level. Every earlier lane note varied only the weight kernels, so this is not a repeat.

## Question

On the same chunked request as 02:41 / 05:47 (1024-token prefill in C-token causal chunks + 256 B 1 decode steps, full bitnetd layer: q/k/v fused 3840x2560, o 2560x2560, gate/up fused 13824x2560, down 2560x6912, GQA attention 20 q / 5 kv heads x 128 over an f32 KV cache of 1280 positions, W 8 pool), the question is whether an in-place shared layer, given to int8 as well, can take t4l at C 64 to >=2.5x lower peak total than the matched int8 at <=1.0x of its request time.

## Method

- Box: 8 CPUs, numpy 2.5.4, OPENBLAS_NUM_THREADS=1, ThreadPoolExecutor(8). Nothing is bound, there's no network, and it's python3 + numpy only with no installs or downloads. The box is shared (load 2.0–3.7 during runs), so ratios are taken within a run.
- Harness: rq7.py (below) is the 02:41 rq5.py. It keeps the same weights (seeded synthetic ternary, rng 1234, per-row f32 scales), the same int8 and t4l weight kernels, and the same f64 reference, error, tracemalloc and timing code. It adds `layer_ip`, which configs with an `ip` suffix use:
  - **rms_ip**: row sum of squares via `einsum("ij,ij->i")` with in-place sqrt / reciprocal, then one `x * inv[:, None]` output. No `a*a`, mean or divide temporaries.
  - **Blocked attention**: (kv head, QB = 8 query rows) tasks on the pool write straight into one preallocated `att` (n, D). Scores cover only keys < p0 + r1. The causal mask is an in-place `+=` of a precomputed 64x64 f32 strict-upper −inf tile on the last n-wide key block. This replaces the per-head (G, n, L) scores plus the f64 `np.where` mask and `concatenate`.
  - **Fused gate/up tile** (`linz_pf` / `linz_dc`): per F-row tile, the kernel expands gate rows a:b into the arena and computes yg = X·sᵀ·g. It then expands up rows F+a:F+b into the same arena and computes yu, then sets z[:, a:b] = silu(yg)·yu with in-place ufuncs on the (n, rows) tile. It uses the same op order as `silu(gu[:, :F]) * gu[:, F:]`. The (n, 2F) gu output and its full-width silu temporaries are never built. For t4lip it uses the t4l take-expand (prefill) and tm4 add/take/sum (decode). For i8ip it uses the int8 copyto-expand.
  - **Residual**: `x2 = lin(o, att); x2 += x`, and down accumulates straight into x2 (`Y[:, a:b] += …`, `acc=` path). qkv / att / rms buffers are dropped as soon as they're used.
  - Configs: i8 and t4l_p32d64 on the old layer (02:41 reproduction), i8ip and t4lip_p32d64 on the in-place layer at C 64 and C 32, plus t4lip_p32s16d64s32 at C 64. That last one keeps 64-row decode tasks but runs them in 32-row sub-blocks, with a 16-row intp sub-block in prefill. Its arena is max(P·F·4 + S·F·2, SD·F·3) = 1.106 MB per worker, against 1.327 MB.
- Smoke runs (seed 1, 1 round, not in the tables):
  - QB 16 gave a t4lip_p32d64_C64 prefill peak of 21.13 MB, QB 8 gave 20.52 MB and QB 4 gave 20.51 MB, so QB 8 was kept. After that the peak sits in the gate/up phase (z + h + x2 + arena + KV).
  - The down-into-residual accumulate alone moved the peak only from 21.15 to 21.13 MB, because down is not the binding phase.
  - t4lip_p16d64s16 (arena 5.31 MB) reached 33.28 MB peak total (2.83x vs i8ip), but decode went to 36.6 ms/step against about 13 ms. 32-row decode tasks (d32) were as slow as 32-row sub-blocks (21 ms/step), so the cost is per-numpy-call GIL / dispatch overhead, not pool overhead.
- Error: each config runs twice against a float64 one-shot causal pass over all 1280 rows, checking max abs / rel, cos, and bit-identity. Memory: tracemalloc over a whole request, with the peak reset between prefill and decode; peak total = weights (codes + scales + LUT) + max phase peak. Time: one warm request per config, then 3 rounds in rotated order, over 3 seeds (XSEED 1–3); the tables give the median of the 3 per-run medians, with range. "matched layer" means i8 for old-layer configs and i8ip for ip configs.
- Command: `cd /workspace/bench1041_1130; for s in 1 2 3; do OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s python3 rq7.py run$s.json > run$s.txt 2> run$s.err; done; python3 agg.py`

## Results (3 seeds × 3 rounds)

### Time (3 seeds × 3 rotated rounds, after one warm request each)

| config | request ms, median of 3 run medians (range) | all 9 requests lo–hi | prefill ms | decode ms (256 steps) | decode step ms | request time / int8 same C, matched layer (median, range) | prefill / int8 | decode / int8 |
|---|---|---|---|---|---|---|---|---|
| i8_C64 | 3849.7 (3598.6–4099.0) | 3469.9–4104.7 | 329.3 (314.4–353.5) | 3527.3 (3289.8–3731.0) | 13.2 (12.7–13.8) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) |
| t4l_p32d64_C64 | 3836.7 (3666.2–4240.6) | 3572.9–4371.6 | 556.5 (498.4–586.2) | 3280.2 (3167.8–3681.9) | 12.6 (12.1–13.9) | 1.019x (0.997–1.035) | 1.658x (1.585–1.690) | 0.963x (0.930–0.987) |
| i8ip_C64 | 4118.1 (3796.8–4353.1) | 3664.0–4707.3 | 359.9 (333.7–386.0) | 3778.3 (3466.0–3990.5) | 14.5 (13.3–15.3) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) |
| t4lip_p32d64_C64 | 4058.4 (3899.4–4638.7) | 3664.0–4781.1 | 618.8 (605.9–754.4) | 3439.6 (3359.8–3884.4) | 13.2 (13.0–15.0) | 1.027x (0.986–1.066) | 1.816x (1.719–1.954) | 0.969x (0.910–0.973) |
| t4lip_p32s16d64s32_C64 | 6384.2 (6366.6–6584.6) | 5906.2–7131.6 | 742.9 (735.0–789.9) | 5623.7 (5586.2–5794.8) | 21.9 (21.2–22.1) | 1.546x (1.513–1.681) | 2.064x (2.046–2.202) | 1.488x (1.452–1.612) |
| i8_C32 | 4211.2 (3781.3–4362.0) | 3727.7–4654.7 | 584.5 (492.1–615.3) | 3595.2 (3289.1–3800.8) | 13.9 (12.6–14.5) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) |
| t4l_p32d64_C32 | 4449.8 (4046.6–4735.6) | 3983.7–5056.2 | 1045.1 (869.3–1085.8) | 3425.9 (3185.7–3649.8) | 13.2 (12.1–14.1) | 1.070x (1.057–1.086) | 1.766x (1.764–1.788) | 0.960x (0.953–0.969) |
| i8ip_C32 | 4145.1 (3816.1–4352.4) | 3674.6–4996.8 | 577.9 (517.0–655.5) | 3590.9 (3299.0–3702.4) | 13.6 (12.6–14.2) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) |
| t4lip_p32d64_C32 | 4290.1 (4035.2–4683.0) | 3912.0–4959.1 | 1082.8 (947.3–1143.6) | 3207.4 (3088.0–3539.4) | 12.2 (12.0–13.6) | 1.057x (1.035–1.076) | 1.832x (1.745–1.874) | 0.936x (0.893–0.956) |

### Memory and error (tracemalloc over the whole request, peak reset between prefill and decode; peak total = weights + max phase peak)

| config | weights (+LUT) MB | lean arenas (8 workers) MB | prefill peak transient MB | decode peak transient MB | peak total MB | peak phase | int8 (matched layer) / config peak total, same C | old-layer int8 / config peak total | request time / old-layer int8 | max abs / rel err vs f64 | min cos | bit-identical repeat |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i8_C64 | 69.56 | — | 30.95 | 20.98 | 100.51 | prefill | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) | 2.64e-06 / 3.93e-07 | 0.9999999999999 | True |
| t4l_p32d64_C64 | 17.46 | 10.62 | 27.03 | 18.90 | 44.49 | prefill | 2.256x (2.250–2.264) | 2.256x (2.250–2.264) | 1.019x (0.997–1.035) | 2.64e-06 / 3.93e-07 | 0.9999999999999 | True |
| i8ip_C64 | 69.56 | — | 24.25 | 20.95 | 93.81 | prefill | 1.000x (1.000–1.000) | 1.071x (1.064–1.074) | 1.062x (1.055–1.070) | 3.24e-06 / 5.02e-07 | 0.9999999999999 | True |
| t4lip_p32d64_C64 | 17.46 | 10.62 | 20.50 | 18.81 | 37.96 | prefill | 2.471x (2.470–2.471) | 2.648x (2.628–2.653) | 1.084x (1.054–1.132) | 3.24e-06 / 5.02e-07 | 0.9999999999999 | True |
| t4lip_p32s16d64s32_C64 | 17.46 | 8.85 | 18.73 | 17.04 | 36.19 | prefill | 2.592x (2.591–2.593) | 2.777x (2.757–2.784) | 1.654x (1.606–1.774) | 3.24e-06 / 5.02e-07 | 0.9999999999999 | True |
| i8_C32 | 69.56 | — | 25.66 | 20.98 | 95.22 | prefill | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) | 2.75e-06 / 4.09e-07 | 0.9999999999999 | True |
| t4l_p32d64_C32 | 17.46 | 10.62 | 22.28 | 18.90 | 39.74 | prefill | 2.401x (2.390–2.412) | 2.401x (2.390–2.412) | 1.070x (1.057–1.086) | 2.75e-06 / 4.09e-07 | 0.9999999999999 | True |
| i8ip_C32 | 69.56 | — | 22.77 | 20.95 | 92.33 | prefill | 1.000x (1.000–1.000) | 1.031x (1.030–1.033) | 0.998x (0.984–1.009) | 3.24e-06 / 5.02e-07 | 0.9999999999999 | True |
| t4lip_p32d64_C32 | 17.46 | 10.62 | 19.25 | 18.81 | 36.71 | prefill | 2.515x (2.515–2.517) | 2.594x (2.592–2.601) | 1.067x (1.019–1.074) | 3.24e-06 / 5.02e-07 | 0.9999999999999 | True |

Load: run1 load 1.99->2.66 ; run2 load 2.53->3.58 ; run3 load 3.38->3.71

## Verdict

**Viable on memory, and an improvement over c4791fa, but short of this wave's 2.5x / <=1.0x targets.**
- At C 64 with the int8 control on the same in-place layer, t4lip_p32d64 peak total is 37.96 MB against 93.81 MB for int8ip: **2.471x** (2.470–2.471). Request time is **1.027x** of matched int8 (0.986–1.066). The prefill transient fell from 27.03 MB (old-layer t4l) to 20.50 MB. Same-run old-layer t4l_p32d64 is 2.256x at 1.019x, a reproduction of c4791fa's 2.25x. So the in-place layer adds about +0.22x on a like-for-like basis.
- Against the old-layer int8 (100.51 MB, the 02:41 control) t4lip is 2.648x, but at 1.084x of that int8's time. In this run int8ip was itself 1.06x slower than the old int8 at C 64 and 1.00x at C 32, which looks like load drift (2.0→3.7) more than the layer itself.
- At C 32, t4lip_p32d64 is **2.515x** vs i8ip (36.71 vs 92.33 MB), the first config to pass 2.5x on the matched comparison, but at 1.057x of int8 time.
- t4lip_p32s16d64s32 reaches 2.592x (36.19 MB) but decode runs 1.49x slower (21.9 vs 13–14.5 ms/step), so request time is 1.55x. Decode on this numpy harness is bound by per-call GIL/dispatch overhead, so the 64-row decode task (1.327 MB/worker intp+f32 scratch, 10.62 MB for 8 workers) is now the floor. Decode transient is 18.81 MB against a prefill peak of 20.50 MB. Even with prefill pushed down to the decode floor, matched int8ip (decode floor 90.5 MB) / t4lip would top out at about 2.49x at C 64 unless the decode scratch shrinks.
- Error: max abs 3.24e-6 / rel 5.02e-7 vs float64 for both i8ip and t4lip (old layer 2.64e-6; the change comes from the einsum / reciprocal rms), cos 0.9999999999999, bit-identical repeats (t4lip and i8ip share max abs error, but their outputs differ in the last bits).

No config reaches >=2.5x at <=1.0x at C 64. Ternary stays viable on memory vs int8 (2.47x matched, 2.65x vs the old int8 layer, well over 1.5x), and this is the best matched C 64 ratio so far in the lane (c4791fa 2.25x). Caveats: one layer, synthetic weights, no RoPE / LM head, numpy kernels on a shared 8-CPU box; time ratios have about ±5% spread.

## Pair files this wave

No Trit Pack / Handshake / Quant Chief pair report for this wave reached this lane (builders idle, ROADMAP.md / BETA_TO_OS.md exhausted), so there are no pair files to link.

## Next question

With the in-place layer, the C 64 floor is the 64-row decode scratch (8 workers × 64 rows × F/4 × (8 B intp + 4 B f32) = 10.62 MB), and smaller decode tiles lose to GIL-bound per-call overhead. Can a decode path that drops the intp index buffer bring the shared arena under about 6 MB at <=1.0x of int8ip decode time? Candidates: a gather into the f32 buffer accumulated in place group by group (no full intp tile), a uint16 offset index with the intp cast done in sub-blocks inside one call per task, or fewer, wider decode tasks per worker. Success would take t4lip at C 64 to >=2.6x vs the matched int8ip.

## Script (rq7.py)

```python
#!/usr/bin/env python3
"""RQ7 (bench1041_1130, derived from bench0241_1130 rq5.py): in-place shared layer ("ip") for both int8 and t4l at C 64 / C 32.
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
python3 + numpy only, no network, nothing bound.  Usage: OPENBLAS_NUM_THREADS=1 XSEED=s python3 rq5.py out.json"""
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
rng = np.random.default_rng(1234); M = {}
for k, (o, i) in SITES.items():
    t = rng.integers(-1, 2, size=(o, i), dtype=np.int8); g = (rng.random(o).astype(np.float32) * 0.02 + 0.01)
    c8 = ((t.reshape(o, i // 8, 8).astype(np.int64) + 1) * P3).sum(-1).astype(np.uint16)
    c4 = ((t.reshape(o, i // 4, 4).astype(np.int64) + 1) * P3[:4]).sum(-1).astype(np.uint8)
    assert np.array_equal(LUT8F[c8].reshape(o, i).astype(np.int8), t) and np.array_equal(LUT4F[c4].reshape(o, i).astype(np.int8), t)
    M[k] = dict(Q=t, g=g, c8=c8, c4=c4, o=o, i=i)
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
    if fmt in ("i8", "i8ip"): np.copyto(s, m["Q"][a:b], casting="unsafe")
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
import ast
CF = ast.literal_eval(os.environ.get("CFG", "None")) or {"i8_C64": ("i8", 64, 0, 0), "t4l_p32d64_C64": ("t4l", 64, 32, 64), "i8ip_C64": ("i8ip", 64, 0, 0),
      "t4lip_p32d64_C64": ("t4lip", 64, 32, 64), "t4lip_p32s16d64s32_C64": ("t4lip", 64, 32, 64, 16, 32),
      "i8_C32": ("i8", 32, 0, 0), "t4l_p32d64_C32": ("t4l", 32, 32, 64), "i8ip_C32": ("i8ip", 32, 0, 0), "t4lip_p32d64_C32": ("t4lip", 32, 32, 64)}
WK = dict(i8=["Q"], u16=["c8"], t4h=["c4"], t4l=["c4"], i8ip=["Q"], t4lip=["c4"]); LB = dict(i8=0, u16=LUT8F.nbytes, t4h=LUT4F.nbytes, t4l=LUT4F.nbytes, i8ip=0, t4lip=LUT4F.nbytes)
def request(xs, cfg, keep=False, mem=False):
    fmt, C, rtp, rtd = CF[cfg][:4]; lp, ld = (lin_pf_l, lin_dc_l) if fmt in ("t4l", "t4lip") else (lin_pf, lin_dc)
    LY = layer_ip if fmt.endswith("ip") else layer
    if fmt in ("t4l", "t4lip"): S = CF[cfg][4] if len(CF[cfg]) > 4 else rtp; SD = CF[cfg][5] if len(CF[cfg]) > 5 else rtd; nb = lbytes(rtp, rtd, S, SD); LEAN.update(p=rtp, d=rtd, S=S, SD=SD, nb=nb, A=[np.empty(nb, np.uint8) for _ in range(W)])
    Kc = np.zeros((NT, KVH, HD), np.float32); Vc = np.zeros((NT, KVH, HD), np.float32)
    tp = dict(lin=0.0, att=0.0); td = dict(lin=0.0, att=0.0); ys = [] if keep else None; steps = []
    t0 = pc()
    for p0 in range(0, P_LEN, C):
        yp = LY(xs[p0:p0 + C], fmt, lp, Kc, Vc, p0, tp)
        if keep: ys.append(yp)
        del yp
    t_pf = pc() - t0
    if mem: pk_pf = tracemalloc.get_traced_memory()[1]; tracemalloc.reset_peak()
    t1 = pc()
    for j in range(N_DEC):
        ts = pc(); yd = LY(xs[P_LEN + j:P_LEN + j + 1], fmt, ld, Kc, Vc, P_LEN + j, td); steps.append(pc() - ts)
        if keep: ys.append(yd)
    t_dc = pc() - t1
    r = dict(pf=t_pf * 1e3, dc=t_dc * 1e3, tot=(t_pf + t_dc) * 1e3, step_med=float(np.median(steps)) * 1e3, dc_lin=td["lin"] * 1e3, dc_att=td["att"] * 1e3)
    if mem: r["pk_pf"] = pk_pf; r["pk_dc"] = tracemalloc.get_traced_memory()[1]
    LEAN.pop("A", None)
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
    res = dict(cfg={k: list(v) for k, v in CF.items()}, lean_bytes={k: lbytes(v[2], v[3], v[4] if len(v) > 4 else v[2], v[5] if len(v) > 5 else None) for k, v in CF.items() if v[0] in ("t4l", "t4lip")}, xseed=seed, numpy=np.__version__, cpus=os.cpu_count(), W=W, RT=RT, ROUNDS=ROUNDS, load0=os.getloadavg(), err={}, mem={}, time={})
    xs = np.random.default_rng(seed * 100 + 7).standard_normal((NT, D)).astype(np.float32); R = ref(xs)
    for c in CF:
        _s.clear(); r0, y0 = request(xs, c, keep=True); r1, y1 = request(xs, c, keep=True)
        res["err"][c] = dict(mab=float(np.abs(y0 - R).max()), rel=float(np.abs(y0 - R).max() / np.abs(R).max()), cos=cos(y0, R), identical=bool(np.array_equal(y0, y1)))
        print("err", c, res["err"][c], flush=True)
    del R
    for c in CF:
        _s.clear(); fmt = CF[c][0]; tracemalloc.start(); r = request(xs, c, mem=True); tracemalloc.stop()
        wb = sum(M[s][f].nbytes + M[s]["g"].nbytes for s in M for f in WK[fmt]) + LB[fmt]; pk = max(r["pk_pf"], r["pk_dc"])
        res["mem"][c] = dict(weights=wb, kv=2 * NT * KVD * 4, pk_pf=r["pk_pf"], pk_dc=r["pk_dc"], peak_transient=pk, peak_total=wb + pk, phase="prefill" if r["pk_pf"] >= r["pk_dc"] else "decode")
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

close: 12062b29954791c4
