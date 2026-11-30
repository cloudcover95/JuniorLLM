---
local: true
date: 2026-11-30
wave: "2026-11-30 14:48 fire (fired 14:48 MT, ran ~14:49–15:25 MT; no Trit Pack / Handshake / Quant Chief pair report for this wave reached this lane; Quant Chief has named no eligible item: builders idle, ROADMAP.md / BETA_TO_OS.md exhausted)"
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: "viable (on memory: passes the 2.6x target; misses the <=1.0x decode-time target). Group-blocked t4 kernels with no full-width intp tile: decode gathers per (R-row task, G-group block) into a small intp + f32 scratch and row-sums into an in-place accumulator, and prefill K-blocks the take-expand + GEMM. That shrinks the 8-worker shared arena from 10.62 MB to 5.31 MB. At C 64, t4gb_p32g864_d128g432 reaches 32.64 MB peak total vs 93.81 MB for i8ip, **2.875x** (2.874–2.875), up from 16e9257's 2.471x. But request time is 1.144x of i8ip (0.992–1.158) and decode is 1.072x (0.938–1.075), so the <=1.0x decode condition is not met. A 2.66 MB arena (g432/d64) reaches 3.125x but costs 1.93x time. A narrow (uint32/int32) index does not help: np.take allocates a hidden full-size intp cast (tracemalloc 885,064 B for a 64x1728 index) and runs about 1.6x slower. Error is max abs 3.47e-6 vs f64, cos 0.9999999999999, bit-identical repeats."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, end-to-end, request, chunked-prefill, prefill, decode, kv-cache, t-mac, activation-lut, four-trit-pack, in-place, group-blocked, k-blocked-gemm, intp-index, np-take, index-dtype, arena, tile-size, gil, thread-pool, tracemalloc, peak-memory, int8-control, int8, numpy, viable]
---

# Group-blocked t4 decode and K-blocked prefill with no full-width intp tile: at C 64, a 5.31 MB shared arena takes ternary to 2.87x lower peak total than the matched int8 (up from 2.47x), at 1.14x of its request time (decode 1.07x). Viable on memory, but the <=1.0x decode target is missed

Previous note: [[2026-11-30_1041_in-place-shared-layer-fused-gate-up-silu-tile-8-row-attention-blocks-residual-accumulate-c64-int8ip-over-t4lip-peak-total-2p47x-1p03x-of-int8-time-c32-2p52x-1p06x-viable-on-memory]]. It found that an in-place shared layer took t4lip_p32d64 at C 64 to 2.471x lower peak total than the matched int8ip (37.96 vs 93.81 MB) at 1.027x of int8 time. The floor was the 64-row decode scratch: 8 workers × 64 rows × F/4 × (8 B intp + 4 B f32) = 10.62 MB. Its next question, used as this wave's question: can a decode path that drops the full intp index buffer bring the shared arena under about 6 MB at <=1.0x of int8ip decode time, taking C 64 to >=2.6x? Earlier lane notes tried row sub-blocks (1041 s32: 1.49x slower decode), an arithmetic base-3 unpack (0547 c60dd0c, not viable) and arena/tile sizing (0241 c4791fa). None blocked the input (group) dimension, K-blocked the prefill GEMM, or measured np.take with a narrow index dtype, so this is not a repeat.

## Question

On the same chunked request as 02:41 / 05:47 / 10:41 (1024-token prefill in 64-token causal chunks + 256 B 1 decode steps, full bitnetd layer: q/k/v fused 3840x2560, o 2560x2560, gate/up fused 13824x2560, down 2560x6912, GQA 20 q / 5 kv heads × 128 over an f32 KV cache of 1280 positions, W 8 pool, in-place layer from 10:41), the question is whether a t4 decode path without the full-width (64 × i/4) intp index tile can bring the shared per-worker arena under about 6 MB total and reach >=2.6x lower peak total than i8ip at <=1.0x of i8ip decode time.

## Method

- Box: 8 CPUs, numpy 2.5.4, OPENBLAS_NUM_THREADS=1, ThreadPoolExecutor(8). Nothing is bound, there's no network, and it's python3 + numpy only with no installs or downloads. The box is shared (load 1.2–2.8 during runs), so ratios are taken within a run.
- **Micro-check first (micro.py, below)**: np.take with a uint32 or int32 index (half the intp bytes) allocates a hidden full-size intp cast inside the call. tracemalloc shows 885,064 B extra for a 64 × 1728 index (vs 280 B for an intp index), and the call takes 107 / 102 µs against 66 µs. So the "uint16/uint32 offset index" candidate shrinks nothing at peak and is slower. It was dropped. (uint16 cannot hold the offsets anyway: down has 1728 groups × 81 = 139,968 entries.) micro2.py / micro3.py (8 threads, 6912 × 1728 codes) showed that wall time tracks the number of (rows × groups) blocks, not the memory layout. A column-block-major code copy gave the same times as strided slices, and preallocated row-sum outputs did not help. With 8 threads, 64 × 1728 blocks took 4.0 ms, 64 × 432 took 9.9 ms, and 128 × 432 or 256 × 216 took 5.6–5.9 ms. Each block costs a fixed, GIL-serialized slice, so at a fixed arena area, fewer and wider tasks are as good as it gets.
- Harness: rq8.py (below) is the 10:41 rq7.py. It keeps the same weights (seeded synthetic ternary, rng 1234, per-row f32 scales), the same in-place layer, and the same f64 reference, error, tracemalloc and timing code. It adds group-blocked ("gb") kernels. The config tuple is (fmt, C, P, R, GP, GD), with one per-worker byte arena shared by both phases plus an R-float accumulator:
  - **t4gb decode**: for each R-row task and each block of GD groups (4·GD input columns), it runs `add(codes[a:b, j0:j1], off[j0:j1], out=intp R×G)`, then `take(T, out=f32 R×G)`, then a row-sum accumulated in place into acc. The final step is `acc * g`. The scratch is R × GD × 12 B instead of R × i/4 × 12 B. Blocks are split evenly (np.linspace edges), so D-input sites (640 groups) use 2 × 320 at G 432 and 1 × 640 at G 864.
  - **t4gb prefill**: for each P-row tile and each block of GP groups, it runs `copyto(codes -> intp P×G)` and `take(LUT4F) -> f32 P×4G`, then accumulates `X[:, 4j0:4j1] @ tile.T` into the n × P output (K-blocked GEMM). This keeps the prefill tile from becoming the new floor. Arena per worker = max(P·GP·24, R·GD·12) + 4R.
  - **i8gb**: an int8 control with the same K-blocking (int8 rows -> f32 tile of P × 4GP or R × 4GD). It shows what int8 itself gets from the trick. The matched comparison stays i8ip (the 10:41 control).
  - Configs at C 64: i8ip, t4lip_p32d64 (10:41 best, control), t4gb_p32g432_d64g432 (arena 2.66 MB), t4gb_p32g864_d64g864 (5.31 MB), t4gb_p32g864_d128g432 (5.31 MB, fewer and wider decode tasks), and i8gb_p64g432_d64g432 (3.54 MB).
- Error: each config runs twice against a float64 one-shot causal pass over all 1280 rows, checking max abs / rel, cos, and bit-identity. Memory: tracemalloc over a whole request, with the peak reset between prefill and decode; peak total = weights (codes + scales + LUT) + max phase peak. Time: one warm request per config, then 3 rounds in rotated order, over 3 seeds (XSEED 1–3); the tables give the median of the 3 per-run medians, with range.
- Command: `cd /workspace/bench1448_1130; OPENBLAS_NUM_THREADS=1 python3 micro.py; for s in 1 2 3; do OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s python3 rq8.py run$s.json > run$s.txt 2> run$s.err; done; python3 agg.py`

## Results (3 seeds × 3 rounds)

### Time (3 seeds × 3 rotated rounds, after one warm request each)

| config | request ms, median of 3 run medians (range) | all 9 requests lo–hi | prefill ms | decode ms (256 steps) | decode step ms | request time / i8ip (median, range) | prefill / i8ip | decode / i8ip |
|---|---|---|---|---|---|---|---|---|
| i8ip_C64 | 3877.1 (3787.6–4504.3) | 3758.6–4912.2 | 369.3 (367.8–406.7) | 3543.0 (3455.6–4097.6) | 13.4 (13.3–15.4) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) |
| t4lip_p32d64_C64 | 3898.5 (3860.4–4332.1) | 3753.1–4633.9 | 646.1 (609.7–674.0) | 3288.8 (3239.4–3658.1) | 12.6 (12.3–14.1) | 1.029x (0.857–1.117) | 1.651x (1.589–1.832) | 0.952x (0.791–1.032) |
| t4gb_p32g432_d64g432_C64 | 7310.6 (7258.5–7661.9) | 7023.6–8559.1 | 947.2 (930.1–1073.2) | 6369.6 (6328.4–6588.7) | 24.7 (24.3–25.4) | 1.930x (1.611–1.976) | 2.565x (2.287–2.918) | 1.843x (1.544–1.860) |
| t4gb_p32g864_d64g864_C64 | 4819.2 (4566.1–4863.9) | 4455.6–5535.2 | 692.8 (634.5–772.0) | 4047.2 (3931.6–4171.1) | 15.5 (15.3–16.1) | 1.206x (1.070–1.255) | 1.883x (1.718–1.898) | 1.138x (0.988–1.177) |
| t4gb_p32g864_d128g432_C64 | 4469.0 (4333.2–4488.0) | 4151.3–5199.3 | 651.9 (632.7–695.3) | 3808.4 (3704.0–3841.6) | 14.4 (14.3–14.5) | 1.144x (0.992–1.158) | 1.713x (1.603–1.890) | 1.072x (0.938–1.075) |
| i8gb_p64g432_d64g432_C64 | 4669.2 (4666.2–5418.6) | 4628.7–5595.8 | 447.0 (438.5–524.5) | 4232.9 (4219.2–4961.6) | 16.3 (16.2–18.5) | 1.204x (1.203–1.232) | 1.210x (1.192–1.290) | 1.211x (1.195–1.221) |

### Memory and error (tracemalloc over the whole request, peak reset between prefill and decode; peak total = weights + max phase peak)

| config | weights (+LUT) MB | per-request arenas (8 workers) MB | prefill peak transient MB | decode peak transient MB | peak total MB | peak phase | i8ip / config peak total | t4lip_p32d64 (16e9257 best) / config peak total | max abs / rel err vs f64 | min cos | bit-identical repeat |
|---|---|---|---|---|---|---|---|---|---|---|---|
| i8ip_C64 | 69.56 | 14.16 (64 x F f32 per worker) | 24.25 | 20.95 | 93.81 | prefill | 1.000x (1.000–1.000) | 0.405x (0.405–0.405) | 3.24e-06 / 5.02e-07 | 0.9999999999999 | True |
| t4lip_p32d64_C64 | 17.46 | 10.62 | 20.51 | 18.81 | 37.97 | prefill | 2.471x (2.471–2.471) | 1.000x (1.000–1.000) | 3.24e-06 / 5.02e-07 | 0.9999999999999 | True |
| t4gb_p32g432_d64g432_C64 | 17.46 | 2.66 | 12.56 | 10.97 | 30.02 | prefill | 3.125x (3.125–3.125) | 1.265x (1.265–1.265) | 3.28e-06 / 4.89e-07 | 0.9999999999999 | True |
| t4gb_p32g864_d64g864_C64 | 17.46 | 5.31 | 15.18 | 13.63 | 32.64 | prefill | 2.874x (2.874–2.874) | 1.163x (1.163–1.163) | 3.47e-06 / 5.53e-07 | 0.9999999999999 | True |
| t4gb_p32g864_d128g432_C64 | 17.46 | 5.31 | 15.18 | 13.63 | 32.64 | prefill | 2.875x (2.874–2.875) | 1.164x (1.163–1.164) | 3.47e-06 / 5.53e-07 | 0.9999999999999 | True |
| i8gb_p64g432_d64g432_C64 | 69.56 | 3.54 | 13.66 | 10.34 | 83.22 | prefill | 1.127x (1.127–1.127) | 0.456x (0.456–0.456) | 3.28e-06 / 4.89e-07 | 0.9999999999999 | True |

Load: run1 load 1.18->2.81 ; run2 load 2.67->2.35 ; run3 load 2.24->2.61

## Verdict

**Viable on memory: it passes the 2.6x target and beats 16e9257's 2.471x. It misses the <=1.0x decode-time target.**
- **t4gb_p32g864_d128g432** (5.31 MB arena, under the ~6 MB goal): peak total 32.64 MB vs 93.81 MB for i8ip, **2.875x** (2.874–2.875), up from 2.471x for the same-run t4lip_p32d64 control (37.97 MB; 1.164x lower peak than it). Request time is **1.144x** of i8ip (0.992–1.158) and decode is **1.072x** (0.938–1.075; 14.4 vs 13.4 ms/step). The 64-row-task variant at the same arena (d64g864) is slower: 1.206x request and 1.138x decode. Fewer, wider decode tasks recover part of the per-block cost, but not all of it.
- t4gb_p32g432_d64g432 (2.66 MB arena) reaches **3.125x** (30.02 MB), but runs at 1.93x request time and 1.84x decode (24.7 ms/step).
- The peak is still the prefill phase (15.18 MB transient at the 5.31 MB arena; decode 13.63 MB). Beyond the arena, the floor is now the 6.55 MB KV cache plus the n × F z / rms / residual activations.
- Fairness: int8 given the same K-blocking (i8gb, 3.54 MB arena) drops to 83.22 MB (1.127x lower than i8ip) but runs at 1.204x of i8ip time. Against that int8, t4gb_d128g432 is 2.55x lower peak total at 0.96x of its time. Either way, ternary stays well above 1.5x on memory.
- A narrow index dtype is not a way out. np.take casts uint32 / int32 indices to a hidden full-size intp array (tracemalloc +885,064 B per 64 × 1728 call) and is about 1.6x slower (micro.py).
- Error: max abs 3.47e-6 / rel 5.53e-7 vs float64 for the 5.31 MB configs (3.28e-6 for g432, 3.24e-6 for i8ip / t4lip). Only the K-blocked summation order changes. Cos is 0.9999999999999 and repeats are bit-identical.

The answer to the question is partial. The intp tile can be dropped and the arena halved (10.62 -> 5.31 MB), which takes C 64 to 2.875x (>=2.6x). But decode time on this numpy / 8-thread harness rises with the number of (rows × groups) blocks, because each block costs a fixed, GIL-serialized slice, and it lands at 1.07x of i8ip, not <=1.0x. Caveats: one layer, synthetic weights, no RoPE / LM head, numpy kernels on a shared 8-CPU box; time ratios have about ±5–10% spread (i8ip itself ranged 3788–4504 ms across runs).

## Pair files this wave

No Trit Pack / Handshake / Quant Chief pair report for this wave reached this lane (builders idle, ROADMAP.md / BETA_TO_OS.md exhausted), so there are no pair files to link.

## Next question

At a 5.31 MB arena the memory side is settled (2.875x), and the cost is per-block dispatch. Can the decode gather amortize more work per numpy call without growing scratch? One option is to process the gate and up rows (and q/k/v sites) of one task in a single stacked add/take/sum over a 2R-row block with a shared offset row, so each call does twice the rows at the same G. Another is to batch the four decode linears of a step into one pool round with fewer, larger tasks. The aim is t4gb at a <=5.3 MB arena with decode <=1.0x of i8ip, while keeping >=2.8x peak total at C 64.

## Micro-check (micro.py)

```python
import numpy as np, tracemalloc, time
T=np.random.rand(1728*81).astype(np.float32); c=np.random.randint(0,81,(64,1728)).astype(np.uint8); off=(np.arange(1728)*81)
for dt in (np.intp,np.uint32,np.int32):
    ib=np.empty((64,1728),dt); gb=np.empty((64,1728),np.float32)
    np.add(c,off.astype(dt),out=ib)
    tracemalloc.start(); np.take(T,ib,out=gb,mode="clip"); pk=tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    ts=[]
    for _ in range(200): t=time.perf_counter(); np.take(T,ib,out=gb,mode="clip"); ts.append(time.perf_counter()-t)
    print(dt.__name__, "take peak extra", pk, "idx bytes", ib.nbytes, "us", np.median(ts)*1e6)
# group-block: 8 blocks
ib=np.empty((64,216),np.intp); gb=np.empty((64,216),np.float32); ts=[]
for _ in range(200):
    t=time.perf_counter()
    for j in range(0,1728,216): np.add(c[:,j:j+216],off[j:j+216],out=ib); np.take(T,ib,out=gb,mode="clip")
    ts.append(time.perf_counter()-t)
print("blocked8 us", np.median(ts)*1e6)
ib=np.empty((64,1728),np.intp); gb=np.empty((64,1728),np.float32); ts=[]
for _ in range(200):
    t=time.perf_counter(); np.add(c,off,out=ib); np.take(T,ib,out=gb,mode="clip"); ts.append(time.perf_counter()-t)
print("full us", np.median(ts)*1e6)
```

## Script (rq8.py)

```python
#!/usr/bin/env python3
"""RQ8 (bench1448_1130, derived from bench1041_1130 rq7.py; same weights, seeds, f64 reference, tracemalloc and timing):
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
# ---- RQ8: group-blocked ("gb") kernels: no full-width intp tile; input columns processed in group blocks, partial results accumulated in place ----
GBF = ("t4gb", "i8gb")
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
import ast
CF = ast.literal_eval(os.environ.get("CFG", "None")) or {"i8ip_C64": ("i8ip", 64, 0, 0), "t4lip_p32d64_C64": ("t4lip", 64, 32, 64),
      "t4gb_p32g432_d64g432_C64": ("t4gb", 64, 32, 64, 432, 432), "t4gb_p32g864_d64g864_C64": ("t4gb", 64, 32, 64, 864, 864),
      "t4gb_p32g864_d128g432_C64": ("t4gb", 64, 32, 128, 864, 432), "i8gb_p64g432_d64g432_C64": ("i8gb", 64, 64, 64, 432, 432)}
WK = dict(t4gb=["c4"], i8gb=["Q"], i8=["Q"], u16=["c8"], t4h=["c4"], t4l=["c4"], i8ip=["Q"], t4lip=["c4"]); LB = dict(t4gb=LUT4F.nbytes, i8gb=0, i8=0, u16=LUT8F.nbytes, t4h=LUT4F.nbytes, t4l=LUT4F.nbytes, i8ip=0, t4lip=LUT4F.nbytes)
def request(xs, cfg, keep=False, mem=False):
    fmt, C, rtp, rtd = CF[cfg][:4]; lp, ld = (lin_pf_l, lin_dc_l) if fmt in ("t4l", "t4lip") else (lin_pf_gb, lin_dc_gb) if fmt in GBF else (lin_pf, lin_dc)
    LY = layer_ip if (fmt.endswith("ip") or fmt in GBF) else layer
    if fmt in GBF: _VW.clear(); nb = gb_bytes(fmt, *CF[cfg][2:6]); LEAN.update(p=rtp, d=rtd, GP=CF[cfg][4], GD=CF[cfg][5], nb=nb, A=[np.empty(nb, np.uint8) for _ in range(W)])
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
    LEAN.pop("A", None); _VW.clear()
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
    res = dict(cfg={k: list(v) for k, v in CF.items()}, lean_bytes={**{k: lbytes(v[2], v[3], v[4] if len(v) > 4 else v[2], v[5] if len(v) > 5 else None) for k, v in CF.items() if v[0] in ("t4l", "t4lip")}, **{k: gb_bytes(*v[:1], *v[2:6]) for k, v in CF.items() if v[0] in GBF}}, xseed=seed, numpy=np.__version__, cpus=os.cpu_count(), W=W, RT=RT, ROUNDS=ROUNDS, load0=os.getloadavg(), err={}, mem={}, time={})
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

close: ccfb91e055a981ee
