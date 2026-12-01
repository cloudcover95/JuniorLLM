---
local: true
date: 2026-12-01
wave: "2026-12-01 05:45 fire (fired ~05:43 MT, ran ~05:43–06:10 MT; no pair reports this wave; Quant Chief has named no eligible item: builders idle, ROADMAP.md / BETA_TO_OS.md exhausted)"
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: "viable (on memory only: the pair-LUT configs that fit keep 2.828x–2.865x lower peak total than int8 at C 64). Not viable on speed, and the speed goal was NOT met. No 8-trit, 16-bit pair-code LUT decode reaches <=1.0x of i8sd decode time. The best one that keeps >=2.8x peak (t8k_gu_gb12_a512k: K-split private pair tables on gate/up only) takes 1.668x i8sd decode (1.658–1.694) and 1.505x request time at 33.17 MB (2.828x). The fastest pair config (t8k_gu_gb48_a819k) takes 1.342x i8sd decode, but its 10.6 MB of tables push peak to 43.38 MB (2.162x), and it is still slower than plain 4-trit t4sd (1.285x decode, 1.277x request, 2.865x peak). The 0306 shared-block-table + barrier design (t8p_gu_gb120) fits memory (2.865x) but takes 2.070x decode. Numpy ternary decode tops out near 0.78x of matched int8 speed (t4sd), so the win is memory only. Max abs error 3.12e-6 vs f64 for every ternary config, bit-identical repeats."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, end-to-end, request, chunked-prefill, decode, kv-cache, t-mac, activation-lut, pair-lut, eight-trit, uint16-pair-code, four-trit-pack, static-split, k-split, barrier, cache-footprint, sgemv, phase-split-arena, thread-pool, tracemalloc, peak-memory, int8-control, int8, numpy, speed-ceiling, viable]
---

# 8-trit, 16-bit pair-code LUT decode (two 4-trit uint8 codes read as one uint16 index, per-block pair tables) does not beat matched int8: best fit is 1.67x i8sd decode time at 2.83x lower peak, fastest is 1.34x but only 2.16x lower peak, and plain 4-trit t4sd (1.29x) stays the best ternary. Numpy ternary is capped near 0.78x int8 speed; viable on memory only

Previous note: [[2026-12-01_0306_static-split-decode-3-calls-per-chunk-sgemv-reduce-phase-split-arena-c64-t4sd-0p64x-of-int8ip-but-1p25x-of-matched-static-split-int8-i8sd-peak-total-2p87x-viable-on-memory-not-on-speed]]. It got t4sd_dot_split_a819k to 2.866x lower peak total than int8 at C 64 (32.72 vs 93.80 MB), but against the matched static-split int8 (i8sd) the ternary request took 1.250x the time and decode 1.293x. Its next question, used here: with i8sd as the int8 baseline, can 8-trit u16 pair codes gathering from a 6561-entry pair table per group block, shared by all workers, reach <=1.0x of i8sd decode time at >=2.8x peak total? If not, record that numpy T-MAC is capped near 0.8x of int8 speed. Earlier notes used 8-trit uint16 codes only as an expand-to-f32 weight path (the 11-29 "u16" config, take(6561 x 8 LUT) then matmul). None built per-token activation pair tables (T-MAC with 2 groups per gather) or shared them across workers, so this is not a repeat.

## Question

The workload is the same chunked request as the 11-30 and 0306 notes: a 1024-token prefill in 64-token causal chunks plus 256 B 1 decode steps, through a full bitnetd layer (q/k/v fused 3840x2560, o 2560x2560, gate/up fused 13824x2560, down 2560x6912, GQA 20 q / 5 kv heads × 128, f32 KV cache of 1280 positions), with a W 8 pool and the in-place layer. Baseline is i8sd (static-split int8 decode, 0306). Question: does an 8-trit, 16-bit pair-code LUT decode (half the gathered elements and index adds of 4-trit T-MAC) reach <=1.0x i8sd decode time while keeping >=2.8x lower peak total than int8?

## Method

- Box: 8 CPUs (Xeon, 1 thread/core, 2 MB L2 each), numpy 2.5.4, OPENBLAS_NUM_THREADS=1, ThreadPoolExecutor(8). Nothing is bound, there's no network, and it's python3 + numpy only with no installs or downloads. The box is shared (load 2.3–4.6 during the runs), so ratios are taken within a run.
- **Pair code without new weight bytes**: the stored 4-trit uint8 codes c4 (o × i/4) are read as `c4.view(uint16)` (o × i/8). Byte 2p is the lo group and byte 2p+1 the hi group, so code = lo + 256·hi. There's no re-encode and no second copy, and prefill is unchanged (t4ov kernels on c4). The pair table entry for pair p is T4[2p][lo] + T4[2p+1][hi], where T4 is the per-token 81-entry 4-group table. Three pairs are packed per 81 × 256 f32 slab (82,944 B, 27.6 KB per pair, columns 81q + lo for q = 0..2), so index = code + 81·(p%3) + 20736·(p//3) relative to the block's first pair. One broadcast `np.add(lo[:, None, :, :], hi^T[:, :, :, None], out=slabs)` builds a block. Weights stay 17.46 MB (c4 + scales + LUT4F).
- Why per block (micro2.py, below): a whole-site pair table is 8.9 MB for 2560-wide inputs and 23.9 MB for down, far over the ~0.5–1.3 MB of decode headroom under the 2.8x bar. Take from a pair table is 0.66–0.75 ns/elt up to 0.66 MB (like the 207 KB 4-trit table) but 2.1 / 3.5 / 4.3 / 5.9 ns/elt at 1.33 / 2.65 / 4.48 / 8.79 MB (out of L2). Building costs 5.1–6.5 µs per pair (0.78–0.99 ns/entry, 6561 entries). Per row-pair the pair LUT saves one int64 add and one gather (~1.4 ns), so a build only pays back above ~3500–4500 rows. Only gate/up (13824 rows) clears that; qkv (3840) is marginal and o/down (2560) lose. A threading.Barrier round-trip across the 8-worker pool costs ~156 µs (an empty pool.map ~171 µs), roughly the cost of a 1/8 gu chunk.
- New decode kernels in rq11.py (the 0306 rq10.py plus these; same weights, seeds, f64 reference, tracemalloc, timing, prefill and i8ip / i8sd / t4sd configs):
  - **t8p** (the 0306 design, shared table): for each block of GB pairs, the 8 workers build disjoint slabs of ONE shared table in parallel, wait at a barrier, gather their static row share for that block (add / take / dot-sgemv, + iadd into y after the first block), then wait again before the next build (single buffer). Config t8p_gu_gb120_a409k: gate/up only, GB 120 (3 blocks, 6 barriers per step), 3.32 MB shared table, 409,600 B arena per worker.
  - **t8k** (K-split, private tables, no barrier): worker w owns an even share of the site's PAIRS (40 for 2560-wide, 108 for down), walks it in sub-blocks of GB pairs, builds each sub-block's table in its own buffer, gathers ALL o rows in chunks of <= dbytes // (GB × 8) rows into its own o-length partial, and the main thread sums the 8 partials (one pool.map per site). Configs: t8k_gu_gb48_a819k (gu only; 8 × 1.33 MB = 10.62 MB tables + 6.55 MB arenas), t8k_gu_gb12_a512k (gu only, sized to keep >=2.8x: 8 × 0.33 MB = 2.65 MB tables + 4.19 MB arenas), t8k_all_gb48_a512k (every site).
  - "gu" configs run the other three sites with the 0306 t4sd kernel (static split, 3 calls per chunk) at the same per-worker arena. Tables, the 8 × 13824 f32 partials (0.44 MB) and decode arenas are allocated after the phase split, so tracemalloc counts them in the decode peak.
- Error: each config runs twice against a float64 one-shot causal pass over all 1280 rows, checking max abs / rel, cos, and bit-identity. Memory: tracemalloc over a whole request, with the peak reset between prefill and decode. Peak total = weights (codes + scales + LUT) + max phase peak. Time: one warm request per config, then 3 rounds in rotated order, over 3 seeds (XSEED 1–3). The tables give the median of the 3 per-run medians, with range. BLAS-internal buffers are not visible to tracemalloc (the same holds for i8ip / i8sd).
- Command: `cd /workspace/bench0545_1201; OPENBLAS_NUM_THREADS=1 python3 micro.py; OPENBLAS_NUM_THREADS=1 python3 micro2.py; OPENBLAS_NUM_THREADS=1 python3 micro3.py; bash runall.sh; python3 agg.py` where runall.sh is `for s in 1 2 3; do OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s python3 rq11.py run$s.json > run$s.txt 2> run$s.err; done`

## Results (3 seeds × 3 rounds)

### Time (3 seeds × 3 rotated rounds, after one warm request each)

| config | request ms, median of 3 run medians (range) | all 9 requests lo–hi | prefill ms | decode ms (256 steps) | decode step ms | request time / i8ip (median, range) | prefill / i8ip | decode / i8ip | request / i8sd | decode / i8sd | decode linear ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| i8ip_C64 | 4079.8 (3981.8–4384.0) | 3879.1–5043.8 | 401.5 (379.1–434.9) | 3624.0 (3597.0–3971.8) | 13.8 (13.7–15.1) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) | 1.921x (1.884–2.113) | 2.231x (2.172–2.318) | 3307.5 (3289.7–3622.3) |
| i8sd_C64 | 2113.0 (1931.1–2282.2) | 1885.0–2923.5 | 457.2 (392.9–501.9) | 1655.8 (1563.6–1780.2) | 6.4 (6.0–6.6) | 0.521x (0.473–0.531) | 1.154x (0.979–1.206) | 0.448x (0.431–0.460) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) | 1367.8 (1274.3–1473.1) |
| t4sd_dot_split_a819k_w8_C64 | 2508.0 (2466.3–2987.8) | 2408.4–3297.5 | 466.5 (457.3–538.5) | 2064.2 (2009.0–2449.3) | 7.8 (7.7–9.2) | 0.630x (0.605–0.682) | 1.231x (1.139–1.238) | 0.574x (0.554–0.617) | 1.277x (1.187–1.309) | 1.285x (1.247–1.376) | 1781.2 (1719.7–2125.9) |
| t8k_gu_gb48_a819k_C64 | 2597.9 (2593.5–2869.5) | 2503.4–3158.5 | 441.5 (440.6–488.5) | 2190.6 (2152.0–2389.8) | 8.3 (8.1–8.9) | 0.652x (0.636–0.655) | 1.123x (1.100–1.162) | 0.602x (0.594–0.609) | 1.257x (1.229–1.343) | 1.342x (1.323–1.376) | 1914.5 (1864.4–2087.7) |
| t8k_gu_gb12_a512k_C64 | 3177.7 (3129.7–3434.3) | 3086.3–3805.3 | 455.7 (443.9–473.2) | 2744.6 (2649.2–2970.1) | 10.5 (10.2–11.2) | 0.783x (0.767–0.798) | 1.135x (1.088–1.171) | 0.748x (0.731–0.763) | 1.505x (1.504–1.621) | 1.668x (1.658–1.694) | 2461.0 (2369.4–2651.8) |
| t8k_all_gb48_a512k_C64 | 3418.4 (3364.2–3908.6) | 3234.2–4114.5 | 454.9 (452.1–529.6) | 2966.3 (2901.0–3379.1) | 11.4 (11.1–12.7) | 0.859x (0.825–0.892) | 1.193x (1.133–1.218) | 0.825x (0.800–0.851) | 1.713x (1.618–1.742) | 1.855x (1.791–1.898) | 2685.2 (2613.3–3039.4) |
| t8p_gu_gb120_a409k_C64 | 3834.1 (3696.8–4252.4) | 3619.5–4533.9 | 453.8 (440.7–532.5) | 3380.3 (3250.8–3685.9) | 13.0 (12.5–14.2) | 0.963x (0.906–0.970) | 1.197x (1.098–1.224) | 0.928x (0.897–0.940) | 1.863x (1.815–1.914) | 2.070x (2.042–2.079) | 3097.3 (2965.2–3354.4) |

### Memory and error (tracemalloc over the whole request, peak reset between prefill and decode; peak total = weights + max phase peak)

| config | weights (+LUT) MB | per-request arenas (8 workers) MB | prefill peak transient MB | decode peak transient MB | peak total MB | peak phase | i8ip / config peak total | t4sd_dot_split_a819k (20bdcc1 best) / config peak total | max abs / rel err vs f64 | min cos | bit-identical repeat |
|---|---|---|---|---|---|---|---|---|---|---|---|
| i8ip_C64 | 69.56 | 14.16 (64 x F f32 per thread) | 24.25 | 20.95 | 93.81 | prefill | 1.000x (1.000–1.000) | 0.349x (0.349–0.349) | 3.24e-06 / 5.02e-07 | 0.9999999999999 | True |
| i8sd_C64 | 69.56 | 14.16 (64 x F f32 per thread) | 24.25 | 20.96 | 93.81 | prefill | 1.000x (1.000–1.000) | 0.349x (0.349–0.349) | 3.24e-06 / 5.02e-07 | 0.9999999999999 | True |
| t4sd_dot_split_a819k_w8_C64 | 17.46 | 6.55 | 15.28 | 14.79 | 32.74 | prefill | 2.865x (2.864–2.866) | 1.000x (1.000–1.000) | 3.12e-06 / 4.97e-07 | 0.9999999999999 | True |
| t8k_gu_gb48_a819k_C64 | 17.46 | 6.55 | 15.26 | 25.92 | 43.38 | decode | 2.162x (2.162–2.163) | 0.755x (0.755–0.755) | 3.12e-06 / 4.97e-07 | 0.9999999999999 | True |
| t8k_gu_gb12_a512k_C64 | 17.46 | 5.24 | 15.28 | 15.71 | 33.17 | decode | 2.828x (2.827–2.828) | 0.987x (0.987–0.987) | 3.12e-06 / 4.97e-07 | 0.9999999999999 | True |
| t8k_all_gb48_a512k_C64 | 17.46 | 5.24 | 15.28 | 23.66 | 41.12 | decode | 2.281x (2.281–2.282) | 0.796x (0.796–0.796) | 3.12e-06 / 4.97e-07 | 0.9999999999999 | True |
| t8p_gu_gb120_a409k_C64 | 17.46 | 5.24 | 15.28 | 14.86 | 32.74 | prefill | 2.865x (2.864–2.865) | 1.000x (1.000–1.000) | 3.12e-06 / 4.97e-07 | 0.9999999999999 | True |

Load: run1 load 2.34->4.08 ; run2 load 3.61->3.73 ; run3 load 3.51->4.65

Arena column note: for t8 configs it shows the prefill arenas (8 × 655,360 B). Decode allocates per worker the dbytes arena plus pair tables after the phase split: t8k_gu_gb48_a819k 6.55 MB arenas + 10.62 MB private tables (8 × 16 slabs × 82,944 B) + 0.44 MB partials; t8k_gu_gb12_a512k 4.19 MB + 2.65 MB (8 × 4 slabs) + 0.44 MB; t8k_all_gb48_a512k 4.19 MB + 10.62 MB + 0.44 MB; t8p_gu_gb120_a409k 3.28 MB arenas (the t4sd sites use the same 409,600 B) + 3.32 MB shared table (40 slabs).

## Verdict

**Viable on memory only (2.828x–2.865x lower peak total than int8 at C 64 for the pair-LUT configs that fit, above the 1.5x bar). Not viable on speed. The speed goal (<=1.0x i8sd decode time at >=2.8x peak) was NOT met by any config.**
- **Best pair-LUT config that keeps >=2.8x**: t8k_gu_gb12_a512k. Decode **1.668x** of i8sd (1.658–1.694; 10.5 vs 6.4 ms/step), request **1.505x** (1.504–1.621), peak total 33.17 vs 93.81 MB (**2.828x**). It is slower than the plain 4-trit t4sd in the same runs (decode 1.285x, request 1.277x, 2.865x).
- **Fastest pair-LUT config**: t8k_gu_gb48_a819k. Decode **1.342x** of i8sd (1.323–1.376; 8.3 ms/step), request 1.257x (1.229–1.343). That still misses 1.0x, and it is still 1.06x slower in decode than t4sd (2190.6 vs 2064.2 ms). Its 8 private 1.33 MB tables raise the decode peak to 25.92 MB, so peak total is 43.38 MB (**2.162x**, misses the 2.8x hold condition). Its request ratio looks marginally better than t4sd only because of prefill noise (both use the same prefill kernels; prefill 441.5 vs 466.5 ms).
- **The 0306 next-question design** (one shared table per group block, built in parallel, barrier-synchronized): t8p_gu_gb120_a409k fits memory (32.74 MB, 2.865x) but takes **2.070x** i8sd decode (13.0 ms/step) and 1.863x request. With tables that fit, each 1/8 block of gu work is ~0.1–0.3 ms, about the same as one ~156 µs barrier round-trip, and the 3.3 MB table spills L2 (take ~3.5 ns/elt vs 0.7). Smaller blocks fit L2 but multiply the barriers.
- **Pair LUT on every site**: t8k_all_gb48_a512k takes 1.855x i8sd decode (2.281x peak). On 2560-row sites (o, down) the 6561-entry build per pair costs more than the gathers it saves (micro3: o 1.59–2.92 ms vs 0.81 for t4sd, plus two noisy outliers up to 13.5 ms; down 2.48–7.25 ms vs 2.17).
- Why it fails: halving the gathered elements does help on gu in isolation, but in numpy (1) a pair table per token costs 6561 adds per pair, paid back only above ~3.5–4.5k rows; (2) tables small enough for L2 (<= ~0.66 MB, <= 24 pairs) need many blocks, and each block is either a barrier (shared) or a per-worker copy (private, multiplying memory by 8); (3) the narrow row-strided uint16 slice add is 1.1–3.1 ns/elt for GB <= 24 vs 0.75–0.96 for the contiguous 4-trit add. Site micro (micro3): sum over the 4 sites i8sd 4.68 ms, t4sd 6.56 ms (1.40x), best t8k 10.19 ms (2.18x).
- **Ceiling recorded**: against matched int8 (i8sd), the best numpy ternary decode is still 4-trit t4sd at 1.285x i8sd decode time (1.247–1.376), i.e. ~0.78x int8 speed, and 1.277x request time. Across 0306 and this wave, neither fewer calls nor pair LUTs close that gap. In numpy on this box, ternary's case rests on the memory win alone (2.865x peak total, 3.98x weight bytes).
- Error: max abs 3.12e-6 / rel 4.97e-7 vs float64 for every ternary config (3.24e-6 for both int8). The pair sums (T4lo + T4hi in f32, then sgemv) change the summation order but stay in the same envelope. Cos is 0.9999999999999 and repeats are bit-identical.
- Caveats: one layer, synthetic weights, no RoPE / LM head, numpy kernels on a shared 8-CPU box (load 2.3–4.6), so time ratios carry about ±5–10% spread (run 1 was slower across the board: i8sd 2282 ms, t4sd 2988 ms). A compiled kernel (no per-call GIL / barrier cost, register-resident tables) could change the pair-LUT trade-off. This note only measures numpy.

## Pair files this wave

No pair reports this wave: no Trit Pack / Handshake / Quant Chief pair report reached this lane (builders idle, ROADMAP.md / BETA_TO_OS.md exhausted), so there are no pair files to link.

## Next question

Decode speed in numpy is capped at ~0.78x of matched int8, so the next lever is the memory ratio itself. Peak total is weights + the prefill transient (15.28 MB for ternary, 24.25 MB for int8), and the f32 KV cache (6.55 MB) is identical in both, which holds the ratio at 2.87x against a 3.98x weight ratio. If the same KV cache quantization is applied to both i8sd and t4sd in this end-to-end harness (8-bit keys and 8-bit values with per-head-row scales, or K8V4 per the 11-19 bench), does the matched peak-total ratio rise to >=3.2x at <=1.3x i8sd request time with min cos >= 0.999 vs f64? The 11-19 K8V4 result came from a separate decode-only multi-stream bench, not this chunked-request harness with matched int8.

## Micro-checks

### micro.py (per-site decode, t8p shared-table row-split vs i8sd / t4sd; output micro.txt)

```python
# per-site decode micro (W 8 pool, OPENBLAS 1 thread): i8sd (copyto int8->f32 + sgemv, 64xF f32 arena) vs t4sd (4-trit T-MAC, add/take/dot, 819,200 B/worker)
# vs t8p: 8-trit pair LUT. index = c4.view(uint16) (= lo code + 256*hi code, no re-encode, same weight bytes) + block offset 81*(p%3) + 20736*(p//3)
# (3 pairs packed per 81 x 256 slab, 27.6 KB/pair), table for one group block of GB pairs shared by all workers, slabs built in parallel,
# threading.Barrier between build and gather (nbuf 2 = double-buffered tables, 1 barrier per block; nbuf 1 = 2 barriers per block)
import numpy as np, time, threading, sys
from concurrent.futures import ThreadPoolExecutor
W=8; pool=ThreadPoolExecutor(W); rng=np.random.default_rng(0)
P3=3**np.arange(4); LUT4F=((np.arange(81)[:,None]//P3[None,:])%3-1).astype(np.float32)
def plan(o,nw,R):
    e=np.linspace(0,o,nw+1).round().astype(int); out=[]
    for w in range(nw):
        n=e[w+1]-e[w]; q=-(-n//R); s=np.linspace(e[w],e[w+1],q+1).round().astype(int); out.append(list(zip(s[:-1],s[1:])))
    return out
SL=81*256
def mk(o,i):
    t=rng.integers(-1,2,(o,i)).astype(np.int8); c4=((t.reshape(o,i//4,4).astype(np.int64)+1)*P3).sum(-1).astype(np.uint8); return t,c4
def run_i8(Q,x,y):
    o,i=Q.shape; R=64*6912//i; A=[np.empty(64*6912,np.float32) for _ in range(W)]; pl=plan(o,W,R)
    def job(w):
        for a,b in pl[w]: s=A[w][:(b-a)*i].reshape(b-a,i); np.copyto(s,Q[a:b],casting="unsafe"); np.dot(s,x,out=y[a:b])
    return lambda: list(pool.map(job,range(W)))
def run_t4(c4,x,y,db=819200):
    o,ng=c4.shape; R=db//(ng*8); A=[np.empty(db,np.uint8) for _ in range(W)]; pl=plan(o,W,R); off=np.arange(ng,dtype=np.int64)*81; one=np.ones(ng,np.float32)
    def go():
        T=(x.reshape(-1,4)@LUT4F.T).ravel()
        def job(w):
            for a,b in pl[w]:
                r=b-a; ib=A[w][:r*ng*8].view(np.intp).reshape(r,ng); gb=A[w][:r*ng*4].view(np.float32).reshape(r,ng)
                np.add(c4[a:b],off,out=ib); np.take(T,ib,out=gb,mode="clip"); np.dot(gb,one,out=y[a:b])
        list(pool.map(job,range(W)))
    return go
def run_t8(c4,x,y,GB,db,nbuf=2):
    o,ng=c4.shape; P=ng//2; c16=c4.view(np.uint16); assert GB%3==0
    blocks=[(j,min(j+GB,P)) for j in range(0,P,GB)]; Ppad=-(-P//3)*3; nslmax=GB//3
    TB=[np.empty(nslmax*SL,np.float32) for _ in range(nbuf)]
    TV=[t.reshape(nslmax,81,256)[:,:,:243].reshape(nslmax,81,3,81) for t in TB]
    offb=(81*(np.arange(GB)%3)+SL*(np.arange(GB)//3)).astype(np.int64)
    R=db//(GB*8); A=[np.empty(db,np.uint8) for _ in range(W)]; pl=plan(o,W,R); tmp=[np.empty(R,np.float32) for _ in range(W)]
    Tp=np.zeros((Ppad,2,81),np.float32); bar=threading.Barrier(W); one=np.ones(GB,np.float32)
    bsl=[]
    for j0,j1 in blocks:
        nsl=-(-(j1-j0)//3); e=np.linspace(0,nsl,W+1).round().astype(int); bsl.append((nsl,e))
    def go():
        np.matmul(x.reshape(-1,4),LUT4F.T,out=Tp[:P].reshape(2*P,81))
        def job(w):
            for k,(j0,j1) in enumerate(blocks):
                nsl,e=bsl[k]; s0,s1=e[w],e[w+1]; V=TV[k%nbuf]; nb=j1-j0
                if s1>s0:
                    lo=Tp[j0+3*s0:j0+3*s1,0,:].reshape(s1-s0,3,81); hi=Tp[j0+3*s0:j0+3*s1,1,:].reshape(s1-s0,3,81)
                    np.add(lo[:,None,:,:],hi.transpose(0,2,1)[:,:,:,None],out=V[s0:s1])
                bar.wait()
                for a,b in pl[w]:
                    r=b-a; ib=A[w][:r*nb*8].view(np.intp).reshape(r,nb); gb=A[w][:r*nb*4].view(np.float32).reshape(r,nb)
                    np.add(c16[a:b,j0:j1],offb[:nb],out=ib); np.take(TB[k%nbuf],ib,out=gb,mode="clip")
                    if k==0: np.dot(gb,one[:nb],out=y[a:b])
                    else: t=tmp[w][:r]; np.dot(gb,one[:nb],out=t); y[a:b]+=t
                if nbuf==1: bar.wait()
        list(pool.map(job,range(W)))
    return go
def med(f,n=40):
    f(); ts=[]
    for _ in range(n): t=time.perf_counter(); f(); ts.append(time.perf_counter()-t)
    return np.median(ts)*1e3, min(ts)*1e3, max(ts)*1e3
for name,o,i in (("gu",13824,2560),("qkv",3840,2560),("o",2560,2560),("down",2560,6912)):
    t,c4=mk(o,i); x=rng.standard_normal(i).astype(np.float32); ref=t.astype(np.float64)@x.astype(np.float64)
    cands=[("i8sd",run_i8,(t,)),("t4sd_a819k",run_t4,(c4,)),]
    for GB,db,nb in ((96,262144,2),(120,409600,1),(60,409600,2),(162,262144,1),(321 if i==2560 else 864,0,1)):
        if GB%3: continue
        if db==0: continue
        cands.append((f"t8p_gb{GB}_a{db//1024}k_buf{nb}",run_t8,(c4,),dict(GB=GB,db=db,nbuf=nb)))
    for c in cands:
        nm,fn,args=c[:3]; kw=c[3] if len(c)>3 else {}
        y=np.zeros(o,np.float32); g=fn(*args,x,y,**kw); m,lo,hi=med(g); err=np.abs(y-ref).max()
        print(f"{name:5s} {nm:24s} ms med {m:7.3f} lo {lo:7.3f} hi {hi:7.3f}  maxabs {err:.2e}",flush=True)
```

```
gu    i8sd                     ms med   2.564 lo   2.029 hi   7.957  maxabs 5.79e-05
gu    t4sd_a819k               ms med   3.558 lo   3.030 hi   4.399  maxabs 3.87e-05
gu    t8p_gb96_a256k_buf2      ms med   8.972 lo   8.502 hi  10.442  maxabs 1.87e-05
gu    t8p_gb120_a400k_buf1     ms med   7.838 lo   7.093 hi  12.916  maxabs 2.14e-05
gu    t8p_gb60_a400k_buf2      ms med   8.471 lo   7.764 hi   9.755  maxabs 1.98e-05
gu    t8p_gb162_a256k_buf1     ms med   8.568 lo   7.553 hi   9.550  maxabs 1.95e-05
qkv   i8sd                     ms med   1.032 lo   0.883 hi   1.340  maxabs 4.97e-05
qkv   t4sd_a819k               ms med   1.480 lo   1.101 hi   2.115  maxabs 3.13e-05
qkv   t8p_gb96_a256k_buf2      ms med   4.186 lo   3.633 hi   5.605  maxabs 1.56e-05
qkv   t8p_gb120_a400k_buf1     ms med   4.214 lo   3.598 hi   6.011  maxabs 1.52e-05
qkv   t8p_gb60_a400k_buf2      ms med   4.095 lo   3.763 hi   5.013  maxabs 1.86e-05
qkv   t8p_gb162_a256k_buf1     ms med   3.864 lo   3.508 hi   5.269  maxabs 2.27e-05
o     i8sd                     ms med   0.763 lo   0.640 hi   1.389  maxabs 5.01e-05
o     t4sd_a819k               ms med   1.001 lo   0.856 hi   1.640  maxabs 3.13e-05
o     t8p_gb96_a256k_buf2      ms med   3.063 lo   2.653 hi   3.685  maxabs 1.63e-05
o     t8p_gb120_a400k_buf1     ms med   3.166 lo   2.825 hi   4.669  maxabs 1.65e-05
o     t8p_gb60_a400k_buf2      ms med   3.882 lo   3.361 hi   4.706  maxabs 1.61e-05
o     t8p_gb162_a256k_buf1     ms med   2.862 lo   2.558 hi   4.112  maxabs 1.72e-05
down  i8sd                     ms med   1.378 lo   1.182 hi   2.531  maxabs 8.67e-05
down  t4sd_a819k               ms med   2.340 lo   2.147 hi   3.095  maxabs 7.75e-05
down  t8p_gb96_a256k_buf2      ms med   6.901 lo   6.349 hi   8.075  maxabs 3.33e-05
down  t8p_gb120_a400k_buf1     ms med   7.838 lo   7.124 hi   9.906  maxabs 3.60e-05
down  t8p_gb60_a400k_buf2      ms med   9.271 lo   8.641 hi  10.752  maxabs 3.45e-05
down  t8p_gb162_a256k_buf1     ms med   8.025 lo   7.352 hi   9.144  maxabs 3.38e-05
```

### micro2.py (single-thread op costs vs pair-table size, build cost, barrier round-trip; output micro2.txt)

```python
# single-thread op breakdown for the 8-trit pair LUT vs 4-trit T-MAC (gu shape 13824 x 2560): per-element cost of
# index add, take vs table size (L2 = 2 MB), table build per pair, barrier round-trip in the W 8 pool
import numpy as np, time, threading
from concurrent.futures import ThreadPoolExecutor
rng=np.random.default_rng(0); SL=81*256
def med(f,n=30):
    f(); ts=[]
    for _ in range(n): t=time.perf_counter(); f(); ts.append(time.perf_counter()-t)
    return np.median(ts)
r=256; o=13824
c4=rng.integers(0,81,(o,640)).astype(np.uint8); c16=c4.view(np.uint16)
T4=rng.random(640*81).astype(np.float32); off4=np.arange(640,dtype=np.int64)*81
ib=np.empty((r,640),np.intp); gb=np.empty((r,640),np.float32)
t=med(lambda: np.add(c4[:r],off4,out=ib)); print(f"t4 add u8+i64 (r {r} x 640)  {t*1e9/(r*640):.2f} ns/elt")
t=med(lambda: np.take(T4,ib,out=gb,mode='clip')); print(f"t4 take 207 KB table       {t*1e9/(r*640):.2f} ns/elt")
for GB in (6,12,24,48,96,162,318):
    GB=GB-GB%3 or 3; nsl=GB//3; TB=rng.random(nsl*SL).astype(np.float32); off=(81*(np.arange(GB)%3)+SL*(np.arange(GB)//3)).astype(np.int64)
    rr=max(1,r*640//(2*GB)) if GB<320 else r; rr=min(rr,o)
    ib2=np.empty((rr,GB),np.intp); gb2=np.empty((rr,GB),np.float32)
    ta=med(lambda: np.add(c16[:rr,:GB],off,out=ib2)); tt=med(lambda: np.take(TB,ib2,out=gb2,mode='clip'))
    one=np.ones(GB,np.float32); y=np.empty(rr,np.float32); td=med(lambda: np.dot(gb2,one,out=y))
    V=TB.reshape(nsl,81,256)[:,:,:243].reshape(nsl,81,3,81); lo=rng.random((nsl,3,81)).astype(np.float32); hi=rng.random((nsl,3,81)).astype(np.float32)
    tb=med(lambda: np.add(lo[:,None,:,:],hi.transpose(0,2,1)[:,:,:,None],out=V))
    print(f"t8 GB {GB:3d} table {nsl*SL*4/1e6:5.2f} MB rows {rr:5d}: add {ta*1e9/(rr*GB):.2f} ns/elt take {tt*1e9/(rr*GB):.2f} ns/elt dot {td*1e9/(rr*GB):.2f} ns/elt build {tb*1e9/GB/1e3:.2f} us/pair ({tb*1e9/(GB*6561):.2f} ns/entry)")
pool=ThreadPoolExecutor(8); bar=threading.Barrier(8)
def job(w):
    for _ in range(100): bar.wait()
t=med(lambda: list(pool.map(job,range(8))),10); print(f"barrier round-trip W8: {t/100*1e6:.1f} us")
t=med(lambda: list(pool.map(lambda w: None,range(8))),200); print(f"pool.map W8 empty: {t*1e6:.1f} us")
```

```
t4 add u8+i64 (r 256 x 640)  0.96 ns/elt
t4 take 207 KB table       0.74 ns/elt
t8 GB   6 table  0.17 MB rows 13653: add 3.12 ns/elt take 0.67 ns/elt dot 0.12 ns/elt build 5.47 us/pair (0.83 ns/entry)
t8 GB  12 table  0.33 MB rows  6826: add 1.22 ns/elt take 0.66 ns/elt dot 0.16 ns/elt build 5.30 us/pair (0.81 ns/entry)
t8 GB  24 table  0.66 MB rows  3413: add 1.13 ns/elt take 0.75 ns/elt dot 0.10 ns/elt build 5.32 us/pair (0.81 ns/entry)
t8 GB  48 table  1.33 MB rows  1706: add 1.08 ns/elt take 2.10 ns/elt dot 0.09 ns/elt build 5.14 us/pair (0.78 ns/entry)
t8 GB  96 table  2.65 MB rows   853: add 0.85 ns/elt take 3.49 ns/elt dot 0.10 ns/elt build 6.43 us/pair (0.98 ns/entry)
t8 GB 162 table  4.48 MB rows   505: add 0.76 ns/elt take 4.25 ns/elt dot 0.11 ns/elt build 6.48 us/pair (0.99 ns/entry)
t8 GB 318 table  8.79 MB rows   257: add 0.80 ns/elt take 5.92 ns/elt dot 0.08 ns/elt build 8.49 us/pair (1.29 ns/entry)
barrier round-trip W8: 155.9 us
pool.map W8 empty: 170.7 us
```

### micro3.py (per-site decode, t8k K-split private tables vs i8sd / t4sd; output micro3.txt)

```python
# K-split 8-trit pair LUT ("t8k"): worker w owns an even share of the site's PAIRS (not rows), builds its own private pair tables
# (one sub-block of GB pairs at a time, 3 pairs per 81 x 256 slab, index = c4.view(uint16) + 81*(p%3) + 20736*(p//3)), gathers ALL o rows
# for those pairs in chunks of <= R rows, sgemv-reduces into its own o-length partial; main thread sums the W partials (no barrier, one pool.map)
# vs i8sd / t4sd (same as micro.py). W 8, OPENBLAS 1 thread, 40 reps per config, median / lo / hi ms per full site
import numpy as np, time
from concurrent.futures import ThreadPoolExecutor
W=8; pool=ThreadPoolExecutor(W); rng=np.random.default_rng(0); SL=81*256
P3=3**np.arange(4); LUT4F=((np.arange(81)[:,None]//P3[None,:])%3-1).astype(np.float32)
src=open("micro.py").read(); exec(src[src.index("def plan"):src.index("def run_t8")])
def run_t8k(c4,x,y,GB,db):
    o,ng=c4.shape; P=ng//2; c16=c4.view(np.uint16); e=np.linspace(0,P,W+1).round().astype(int)
    sub=[[(j,min(j+GB,e[w+1])) for j in range(e[w],e[w+1],GB)] for w in range(W)]
    nsl=-(-GB//3); TB=[np.empty(nsl*SL,np.float32) for _ in range(W)]; TV=[t.reshape(nsl,81,256)[:,:,:243].reshape(nsl,81,3,81) for t in TB]
    offb=(81*(np.arange(GB)%3)+SL*(np.arange(GB)//3)).astype(np.int64); R=min(o,db//(GB*8)); rows=plan(o,1,R)[0]
    A=[np.empty(db,np.uint8) for _ in range(W)]; tmp=[np.empty(R,np.float32) for _ in range(W)]; Yp=np.empty((W,o),np.float32)
    Tp=np.zeros((P+3,2,81),np.float32); one=np.ones(GB,np.float32)
    def go():
        np.matmul(x.reshape(-1,4),LUT4F.T,out=Tp[:P].reshape(2*P,81))
        def job(w):
            Yw=Yp[w]; V=TV[w]; T=TB[w]
            for k,(j0,j1) in enumerate(sub[w]):
                nb=j1-j0; ns=-(-nb//3)
                lo=Tp[j0:j0+3*ns,0,:].reshape(ns,3,81); hi=Tp[j0:j0+3*ns,1,:].reshape(ns,3,81)
                np.add(lo[:,None,:,:],hi.transpose(0,2,1)[:,:,:,None],out=V[:ns])
                for a,b in rows:
                    r=b-a; ib=A[w][:r*nb*8].view(np.intp).reshape(r,nb); gb=A[w][:r*nb*4].view(np.float32).reshape(r,nb)
                    np.add(c16[a:b,j0:j1],offb[:nb],out=ib); np.take(T,ib,out=gb,mode="clip")
                    if k==0: np.dot(gb,one[:nb],out=Yw[a:b])
                    else: t=tmp[w][:r]; np.dot(gb,one[:nb],out=t); Yw[a:b]+=t
        list(pool.map(job,range(W))); np.sum(Yp,axis=0,out=y)
    return go
def med(f,n=40):
    f(); ts=[]
    for _ in range(n): t=time.perf_counter(); f(); ts.append(time.perf_counter()-t)
    return np.median(ts)*1e3, min(ts)*1e3, max(ts)*1e3
tot={}
for name,o,i in (("gu",13824,2560),("qkv",3840,2560),("o",2560,2560),("down",2560,6912)):
    t,c4=mk(o,i); x=rng.standard_normal(i).astype(np.float32); ref=t.astype(np.float64)@x.astype(np.float64)
    cands=[("i8sd",run_i8,(t,),{}),("t4sd_a819k",run_t4,(c4,),{})]+[(f"t8k_gb{GB}_a{db//1024}k",run_t8k,(c4,),dict(GB=GB,db=db)) for GB in (6,12,24,48) for db in (262144,524288)]
    for nm,fn,args,kw in cands:
        y=np.zeros(o,np.float32); g=fn(*args,x,y,**kw); m,lo,hi=med(g); err=np.abs(y-ref).max(); tot[nm]=tot.get(nm,0)+m
        print(f"{name:5s} {nm:18s} ms med {m:7.3f} lo {lo:7.3f} hi {hi:7.3f}  maxabs {err:.2e}",flush=True)
print("sum of 4 site medians (ms):"," | ".join(f"{k} {v:.2f} ({v/tot['i8sd']:.2f}x i8sd)" for k,v in tot.items()))
```

```
gu    i8sd               ms med   2.064 lo   1.894 hi   5.625  maxabs 5.79e-05
gu    t4sd_a819k         ms med   2.644 lo   2.391 hi   3.524  maxabs 3.87e-05
gu    t8k_gb6_a256k      ms med   7.402 lo   6.783 hi   8.237  maxabs 2.09e-05
gu    t8k_gb6_a512k      ms med   6.279 lo   5.607 hi   7.816  maxabs 2.09e-05
gu    t8k_gb12_a256k     ms med   6.487 lo   5.934 hi   7.745  maxabs 1.89e-05
gu    t8k_gb12_a512k     ms med   4.313 lo   3.678 hi   4.993  maxabs 1.89e-05
gu    t8k_gb24_a256k     ms med   5.524 lo   5.062 hi   6.673  maxabs 1.86e-05
gu    t8k_gb24_a512k     ms med   3.753 lo   3.501 hi   4.402  maxabs 1.86e-05
gu    t8k_gb48_a256k     ms med   5.032 lo   4.614 hi   6.164  maxabs 1.95e-05
gu    t8k_gb48_a512k     ms med   3.446 lo   3.122 hi   4.271  maxabs 1.95e-05
qkv   i8sd               ms med   0.768 lo   0.629 hi   1.049  maxabs 4.97e-05
qkv   t4sd_a819k         ms med   0.933 lo   0.821 hi   1.170  maxabs 3.13e-05
qkv   t8k_gb6_a256k      ms med   2.734 lo   2.413 hi   3.225  maxabs 2.11e-05
qkv   t8k_gb6_a512k      ms med   2.757 lo   2.472 hi   3.226  maxabs 2.11e-05
qkv   t8k_gb12_a256k     ms med   2.780 lo   2.424 hi   3.695  maxabs 1.92e-05
qkv   t8k_gb12_a512k     ms med   2.220 lo   1.854 hi   2.730  maxabs 1.92e-05
qkv   t8k_gb24_a256k     ms med   2.392 lo   2.064 hi   3.197  maxabs 1.66e-05
qkv   t8k_gb24_a512k     ms med   1.921 lo   1.644 hi   2.720  maxabs 1.66e-05
qkv   t8k_gb48_a256k     ms med   2.087 lo   1.847 hi   2.767  maxabs 1.77e-05
qkv   t8k_gb48_a512k     ms med   1.686 lo   1.466 hi   1.978  maxabs 1.77e-05
o     i8sd               ms med   0.623 lo   0.569 hi   1.281  maxabs 5.01e-05
o     t4sd_a819k         ms med   0.808 lo   0.756 hi   0.991  maxabs 3.13e-05
o     t8k_gb6_a256k      ms med   2.880 lo   2.351 hi   4.623  maxabs 1.68e-05
o     t8k_gb6_a512k      ms med   2.924 lo   2.436 hi   3.347  maxabs 1.68e-05
o     t8k_gb12_a256k     ms med   1.746 lo   1.588 hi   2.072  maxabs 1.86e-05
o     t8k_gb12_a512k     ms med   1.807 lo   1.607 hi   2.398  maxabs 1.86e-05
o     t8k_gb24_a256k     ms med   1.586 lo   1.456 hi   1.834  maxabs 1.95e-05
o     t8k_gb24_a512k     ms med   5.884 lo   1.208 hi  15.894  maxabs 1.95e-05
o     t8k_gb48_a256k     ms med  13.543 lo   5.305 hi  25.012  maxabs 1.74e-05
o     t8k_gb48_a512k     ms med   2.288 lo   1.541 hi  15.170  maxabs 1.74e-05
down  i8sd               ms med   1.224 lo   1.077 hi   1.628  maxabs 8.67e-05
down  t4sd_a819k         ms med   2.173 lo   1.873 hi   3.597  maxabs 7.75e-05
down  t8k_gb6_a256k      ms med   7.249 lo   6.471 hi   8.731  maxabs 3.32e-05
down  t8k_gb6_a512k      ms med   6.481 lo   5.915 hi   7.717  maxabs 3.32e-05
down  t8k_gb12_a256k     ms med   3.618 lo   3.187 hi   4.292  maxabs 3.33e-05
down  t8k_gb12_a512k     ms med   3.784 lo   3.534 hi   4.439  maxabs 3.33e-05
down  t8k_gb24_a256k     ms med   3.628 lo   3.278 hi   4.017  maxabs 3.33e-05
down  t8k_gb24_a512k     ms med   2.477 lo   2.285 hi   3.107  maxabs 3.33e-05
down  t8k_gb48_a256k     ms med   3.928 lo   3.606 hi   4.606  maxabs 2.89e-05
down  t8k_gb48_a512k     ms med   2.771 lo   2.537 hi   3.359  maxabs 2.89e-05
sum of 4 site medians (ms): i8sd 4.68 (1.00x i8sd) | t4sd_a819k 6.56 (1.40x i8sd) | t8k_gb6_a256k 20.27 (4.33x i8sd) | t8k_gb6_a512k 18.44 (3.94x i8sd) | t8k_gb12_a256k 14.63 (3.13x i8sd) | t8k_gb12_a512k 12.12 (2.59x i8sd) | t8k_gb24_a256k 13.13 (2.81x i8sd) | t8k_gb24_a512k 14.04 (3.00x i8sd) | t8k_gb48_a256k 24.59 (5.26x i8sd) | t8k_gb48_a512k 10.19 (2.18x i8sd)
```

## Script (rq11.py)

```python
#!/usr/bin/env python3
"""RQ11 (bench0545_1201, derived from bench0245_1201 rq10.py; same weights, seeds, f64 reference, tracemalloc and timing, same in-place layer_ip,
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
        _VW[key] = v
    return v
def tile_pf_ov(c4, g, X, a, b, w):
    r = b - a; ng = c4.shape[1]; E = edges(ng, LEAN["GP"]); Yt = None
    for j0, j1 in zip(E[:-1], E[1:]):
        g_ = j1 - j0; s3 = ovw(w, "s3", r, g_); ib = ovw(w, "ibp", r, g_)
        np.copyto(ib, c4[a:b, j0:j1]); np.take(LUT4F, ib, axis=0, out=s3, mode="clip")
        part = (X if g_ == ng else X[:, 4 * j0:4 * j1]) @ s3.reshape(r, 4 * g_).T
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
    n = X.shape[0]; Y = np.empty((n, m["o"]), np.float32) if acc is None else acc; c4 = m["c4"]; g = m["g"]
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
        c4 = m["c4"]; g = m["g"]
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
SDF = ("t4sd", "t4sx", "i8sd", "t8k", "t8p"); T4SD = ("t4sd", "t4sx", "t8k", "t8p"); _PL = {}; _SV = {}; ONES = {ng: np.ones(ng, np.float32) for ng in (D // 4, F // 4)}; pool6 = {}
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
CF = ast.literal_eval(os.environ.get("CFG", "None")) or {"i8ip_C64": ("i8ip", 64, 0, 0), "i8sd_C64": ("i8sd", 64, 0, 0),
      "t4sd_dot_split_a819k_w8_C64": ("t4sd", 64, 64, 640, 819200, 8, 1, "dot"),
      "t8k_gu_gb48_a819k_C64": ("t8k", 64, 64, 640, 819200, 8, 1, "dot", 48, "gu"), "t8k_gu_gb12_a512k_C64": ("t8k", 64, 64, 640, 524288, 8, 1, "dot", 12, "gu"),
      "t8k_all_gb48_a512k_C64": ("t8k", 64, 64, 640, 524288, 8, 1, "dot", 48, "all"), "t8p_gu_gb120_a409k_C64": ("t8p", 64, 64, 640, 409600, 8, 1, "dot", 120, "gu")}
for _c in CF.values():
    if _c[0] == "t4ov" and _c[6]: stacked(_c[6])
WK = dict(t8k=["c4"], t8p=["c4"], t4sx=["c4"], t4sd=["c4"], i8sd=["Q"], t4ov=["c4"], t4gb=["c4"], i8gb=["Q"], i8=["Q"], u16=["c8"], t4h=["c4"], t4l=["c4"], i8ip=["Q"], t4lip=["c4"]); LB = dict(t8k=LUT4F.nbytes, t8p=LUT4F.nbytes, t4sx=LUT4F.nbytes, t4sd=LUT4F.nbytes, i8sd=0, t4ov=LUT4F.nbytes, t4gb=LUT4F.nbytes, i8gb=0, i8=0, u16=LUT8F.nbytes, t4h=LUT4F.nbytes, t4l=LUT4F.nbytes, i8ip=0, t4lip=LUT4F.nbytes)
def request(xs, cfg, keep=False, mem=False):
    fmt, C, rtp, rtd = CF[cfg][:4]; lp, ld = (lin_pf_l, lin_dc_l) if fmt in ("t4l", "t4lip") else (lin_pf_gb, lin_dc_gb) if fmt in GBF else (lin_pf_ov, lin_dc_ov) if fmt in OVF else (lin_pf_ov, lin_dc_sd) if fmt in T4SD else (lin_pf, lin_dc_sd) if fmt == "i8sd" else (lin_pf, lin_dc)
    LY = layer_ip if (fmt.endswith("ip") or fmt in GBF or fmt in OVF or fmt in SDF) else layer
    if fmt in OVF: _VW.clear(); P_, R_, GP_, GD_, U_ = CF[cfg][2:7]; nb = ov_bytes(P_, R_, GP_, GD_, U_); LEAN.update(p=P_, d=R_, GP=GP_, GD=GD_, U=U_, nb=nb, accb=2 * max(R_, 2 * U_) * 4, A=[np.empty(nb, np.uint8) for _ in range(W)])
    _SV.clear()
    if fmt in T4SD:
        _VW.clear(); P_, GP_, DB_, DW_, SP_, RD_ = CF[cfg][2:8]; nb = ov_bytes(P_, 0, GP_, 0, 0)
        if not SP_: assert DB_ <= nb and DW_ == W
        LEAN.update(p=P_, d=0, GP=GP_, GD=0, U=0, nb=nb, accb=0, dbytes=DB_, DW=DW_, split=SP_, red=RD_, A=[np.empty(nb, np.uint8) for _ in range(W)]); LEAN["AD"] = None if SP_ else LEAN["A"]
        if fmt in T8F: assert SP_; LEAN.update(fmt=fmt, GB=CF[cfg][8], t8s=CF[cfg][9])
    if fmt == "i8sd": LEAN.update(DW=W)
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
    res = dict(cfg={k: list(v) for k, v in CF.items()}, lean_bytes={**{k: lbytes(v[2], v[3], v[4] if len(v) > 4 else v[2], v[5] if len(v) > 5 else None) for k, v in CF.items() if v[0] in ("t4l", "t4lip")}, **{k: gb_bytes(*v[:1], *v[2:6]) for k, v in CF.items() if v[0] in GBF}, **{k: ov_bytes(*v[2:7]) for k, v in CF.items() if v[0] in OVF}, **{k: max(ov_bytes(v[2], 0, v[3], 0, 0), v[4] * v[5] // W) for k, v in CF.items() if v[0] in T4SD}}, xseed=seed, numpy=np.__version__, cpus=os.cpu_count(), W=W, RT=RT, ROUNDS=ROUNDS, load0=os.getloadavg(), err={}, mem={}, time={})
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

close: 2e6676d4d1f1d138
