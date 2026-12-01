---
local: true
date: 2026-12-01
wave: "2026-12-01 02:45 fire (fired ~02:47 MT, ran ~02:48–03:10 MT; no pair reports this wave; Quant Chief has named no eligible item: builders idle, ROADMAP.md / BETA_TO_OS.md exhausted)"
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: "viable (on memory only: 2.866x lower peak total than int8 at C 64). Not viable on speed. Static-split decode (one contiguous row share per worker, 3 numpy calls per chunk, BLAS sgemv reduce, scale/residual/silu once per site in the main thread, phase-split arenas) brings t4sd_dot_split_a819k to 0.640x of i8ip request time (1.56x, 0.636–0.654) and decode 0.587x, all at 32.72 vs 93.80 MB. The same restructuring applied to int8 (i8sd) cuts int8 to 0.512x of i8ip, so against the matched static-split int8 the ternary request takes 1.250x the time (1.177–1.447) and decode 1.293x. The >=1.5x win over i8ip is mostly an int8-baseline call-overhead artifact. Max abs error 3.12e-6 vs f64, bit-identical repeats."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, end-to-end, request, chunked-prefill, decode, kv-cache, t-mac, activation-lut, four-trit-pack, aliased-scratch, static-split, numpy-call-count, gil, sgemv, phase-split-arena, thread-pool, tracemalloc, peak-memory, int8-control, int8-baseline-correction, int8, numpy, viable]
---

# Static-split decode (3 numpy calls per chunk, sgemv reduce, phase-split arena) gets ternary to 0.64x of the old int8 request time at 2.87x lower peak. But int8 given the same restructuring (i8sd) runs at 0.51x, so ternary is 1.25x slower than matched int8. Viable on memory, not on speed

Previous note: [[2026-11-30_1845_aliased-take-scratch-intp-index-shares-f32-output-full-width-128x640-decode-64x640-prefill-blocks-c64-int8ip-over-t4ov-peak-total-2p87x-5p25mb-arena-0p79x-of-int8-time-decode-0p76x-viable-on-memory-meets-time]]. It got t4ov_p64g640_d128g640 to 2.865x lower peak total than i8ip at C 64 (32.75 vs 93.81 MB, 5.25 MB arena), with request 0.790x and decode 0.760x of i8ip. Its next question, used here: can fewer down-projection calls or larger prefill matmuls reach >=1.5x request speed vs int8 while keeping >=2.8x peak-memory win at C 64? This wave targets the decode call count for every site, not only down. Down becomes one full-width 1728-group block per chunk, with no 3 × 576 split. Gate and up become one 13824-row site, and scale, residual and silu move out of the workers. Earlier lane notes changed tiles (0241), unpack arithmetic (0547), layer buffers (1041), group blocking (1448) and aliased scratch (1845). None changed the decode work split, the reduction op, or the phase lifetime of the arena, and none restructured the int8 control, so this is not a repeat.

## Question

The workload is the same chunked request as the 11-30 notes: a 1024-token prefill in 64-token causal chunks plus 256 B 1 decode steps, through a full bitnetd layer (q/k/v fused 3840x2560, o 2560x2560, gate/up fused 13824x2560, down 2560x6912, GQA 20 q / 5 kv heads × 128, f32 KV cache of 1280 positions), with a W 8 pool and the in-place layer. Two questions:

1. Can a decode restructuring that minimizes numpy calls per worker take ternary to <=0.667x of i8ip request time (>=1.5x speed) while keeping >=2.8x lower peak total?
2. Since the restructuring is format-agnostic, does it still hold against an int8 control that gets the same restructuring?

## Method

- Box: 8 CPUs (Xeon, 1 thread/core, 2 MB L2 each), numpy 2.5.4, OPENBLAS_NUM_THREADS=1, ThreadPoolExecutor(8). Nothing is bound, there's no network, and it's python3 + numpy only with no installs or downloads. The box is shared (load 2.9–4.0 during the runs), so ratios are taken within a run.
- **Why call count (micro3.py / micro4.py, below)**: on the 13824 × 640 gate/up decode shape in 128-row blocks, each op stops scaling at 2–4 threads. add(u8+i64) takes 6.15 → 1.53 ms going from 1 to 8 threads, take 5.38 → 1.34, and sum(axis 1) 2.23 → 1.08 at 4 threads but 1.39 at 8. With ~336 calls per site, the per-call GIL-held overhead (~10 µs under contention) is the floor. A dot(gb, ones) sgemv reduce is 0.46 ms vs 2.23 for sum on 1 thread. A static even split with chunks of <=R rows gives 2.8–3.0 ms with dot vs 3.2–3.5 ms with sum (W 8, R 128). Fewer workers with taller blocks at the same total scratch don't help: W 4 × R 256 takes 3.3–3.4 ms and W 2 × R 512 6.3–7.2 ms. W 6 × R 170 (2.5 ms) was only marginally better and was dropped after a smoke run (smoke.json: 2708 ms vs 2584 ms for the W 8 split config).
- Harness: rq10.py (below) is the 18:45 rq9.py. It keeps the same weights (seeded synthetic ternary, rng 1234, per-row f32 scales), the same in-place layer, the same t4ov prefill kernels (P 64 × 640 groups, aliased index) and the same f64 reference, error, tracemalloc and timing code. New decode kernels:
  - **t4sd** (static-split T-MAC decode): each of the 8 workers gets one contiguous, even share of a site's rows, walked in near-equal chunks of <= R = dbytes // (groups × 8) rows. Every site is always full width, so down is one 1728-group block. Each chunk is exactly 3 calls: `add(codes, off, out=intp)`, `take(T, out=f32 aliased over the index front)`, and a reduce straight into `y[a:b]` (`dot(gb, ones)` sgemv, or `sum(axis 1)` for the `sum` control). After the pool, the main thread does `y *= g` once per site, `x2 += y` for down, and silu(gate)·up once over the whole 6912 vector (gate and up are one 13824-row site). Calls per worker per decode step: 84 at dbytes 655,360 (chunks 4/3/14/7 for qkv/o/gu/down, R 128 / 47 for down), vs about 179 for t4ov (5 per qkv/o task, ~15 per gate+up task, ~13 per 3-block down task).
  - **split=1** (phase-split arena): the 8 prefill arenas (655,360 B each) are freed before decode and 8 decode arenas of dbytes are allocated after, so decode can use 819,200 B/worker (R 160 / 59, 66 calls per step) while the decode peak (14.79 MB) stays under the prefill peak (15.26 MB).
  - **t4sx** (control): same split, but decode expands codes to f32 rows (`copyto` u8 → intp in the back half, `take(LUT4F, axis 0)`) and does one sgemv per chunk. This is the int8 recipe with 4-trit codes; at 16 B per group-row, R is 80 / 29 (132 calls).
  - **i8sd** (new matched int8 control): exactly the i8ip weights, prefill and arena (the same per-thread 64 × F f32 arena, 14.16 MB), with the same static split and main-thread scale. Each chunk is `copyto(int8 → f32 view)` + `dot(s, x, out=y[a:b])`, with R 172 rows for 2560-wide inputs and 64 for down (42 calls per step). i8ip (unchanged, 64-row round-robin tiles) stays as the legacy baseline that the 11-30 notes used.
- Error: each config runs twice against a float64 one-shot causal pass over all 1280 rows, checking max abs / rel, cos, and bit-identity. Memory: tracemalloc over a whole request, with the peak reset between prefill and decode (with split=1, the prefill arenas are freed before the reset and the decode arenas allocated after it). Peak total = weights (codes + scales + LUT) + max phase peak. Time: one warm request per config, then 3 rounds in rotated order, over 3 seeds (XSEED 1–3); the tables give the median of the 3 per-run medians, with range. BLAS-internal buffers are not visible to tracemalloc (the same holds for i8ip / i8sd).
- Command: `cd /workspace/bench0245_1201; OPENBLAS_NUM_THREADS=1 python3 micro.py; OPENBLAS_NUM_THREADS=1 python3 micro3.py; OPENBLAS_NUM_THREADS=1 python3 micro4.py; bash runall.sh; python3 agg.py` where runall.sh is `for s in 1 2 3; do OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s python3 rq10.py run$s.json > run$s.txt 2> run$s.err; done`

## Results (3 seeds × 3 rounds)

### Time (3 seeds × 3 rotated rounds, after one warm request each)

| config | request ms, median of 3 run medians (range) | all 9 requests lo–hi | prefill ms | decode ms (256 steps) | decode step ms | request time / i8ip (median, range) | prefill / i8ip | decode / i8ip | request / i8sd | decode / i8sd | decode linear ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| i8ip_C64 | 3930.3 (3890.9–4338.3) | 3773.8–4409.9 | 397.3 (364.1–431.1) | 3566.1 (3493.6–3882.3) | 13.6 (13.4–14.8) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) | 1.953x (1.850–2.211) | 2.205x (2.141–2.539) | 3263.4 (3187.9–3542.8) |
| i8sd_C64 | 2012.2 (1961.9–2103.1) | 1891.1–2151.7 | 424.0 (394.8–424.4) | 1617.4 (1528.9–1632.0) | 6.0 (5.9–6.1) | 0.512x (0.452–0.541) | 1.067x (0.985–1.084) | 0.454x (0.394–0.467) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) | 1343.6 (1238.1–1348.8) |
| t4ov_p64g640_d128g640_C64 | 3317.5 (3155.9–3461.2) | 3036.7–4032.9 | 460.7 (451.4–479.3) | 2856.8 (2724.0–2981.9) | 10.5 (10.5–11.6) | 0.811x (0.798–0.844) | 1.136x (1.112–1.265) | 0.780x (0.768–0.801) | 1.649x (1.501–1.764) | 1.766x (1.669–1.950) | 2587.1 (2448.3–2673.8) |
| t4sd_sum_a655k_w8_C64 | 2884.1 (2842.5–2907.6) | 2676.5–3557.8 | 441.5 (411.7–489.1) | 2418.5 (2410.2–2482.8) | 9.4 (9.3–9.6) | 0.731x (0.670–0.734) | 1.131x (1.111–1.135) | 0.690x (0.623–0.696) | 1.433x (1.352–1.482) | 1.535x (1.477–1.582) | 2131.8 (2130.7–2207.6) |
| t4sd_dot_a655k_w8_C64 | 2795.8 (2678.5–3116.9) | 2478.7–3230.2 | 444.9 (435.7–550.3) | 2363.3 (2239.2–2566.6) | 9.0 (8.6–9.9) | 0.718x (0.682–0.719) | 1.222x (1.097–1.277) | 0.661x (0.628–0.676) | 1.331x (1.329–1.589) | 1.448x (1.384–1.679) | 2076.6 (1963.1–2239.6) |
| t4sd_dot_split_a819k_w8_C64 | 2515.9 (2475.9–2839.3) | 2391.5–2862.5 | 482.6 (427.0–483.4) | 2091.7 (2009.9–2327.4) | 7.9 (7.8–8.9) | 0.640x (0.636–0.654) | 1.173x (1.121–1.215) | 0.587x (0.575–0.600) | 1.250x (1.177–1.447) | 1.293x (1.232–1.522) | 1810.6 (1729.3–2038.8) |
| t4sx_split_a819k_w8_C64 | 3163.4 (3152.5–3290.6) | 3010.2–3401.1 | 509.0 (462.6–513.1) | 2690.0 (2616.7–2810.0) | 10.2 (10.0–10.4) | 0.805x (0.758–0.810) | 1.190x (1.164–1.398) | 0.734x (0.724–0.770) | 1.572x (1.499–1.677) | 1.648x (1.618–1.838) | 2416.1 (2326.2–2496.0) |

### Memory and error (tracemalloc over the whole request, peak reset between prefill and decode; peak total = weights + max phase peak)

| config | weights (+LUT) MB | per-request arenas (8 workers) MB | prefill peak transient MB | decode peak transient MB | peak total MB | peak phase | i8ip / config peak total | t4ov_p64g640_d128g640 (16c4cb5 best) / config peak total | max abs / rel err vs f64 | min cos | bit-identical repeat |
|---|---|---|---|---|---|---|---|---|---|---|---|
| i8ip_C64 | 69.56 | 14.16 (64 x F f32 per thread) | 24.24 | 20.95 | 93.80 | prefill | 1.000x (1.000–1.000) | 0.349x (0.349–0.349) | 3.24e-06 / 5.02e-07 | 0.9999999999999 | True |
| i8sd_C64 | 69.56 | 14.16 (64 x F f32 per thread) | 24.24 | 20.96 | 93.80 | prefill | 1.000x (1.000–1.000) | 0.349x (0.349–0.349) | 3.24e-06 / 5.02e-07 | 0.9999999999999 | True |
| t4ov_p64g640_d128g640_C64 | 17.46 | 5.25 | 15.27 | 13.60 | 32.73 | prefill | 2.866x (2.864–2.866) | 1.000x (1.000–1.000) | 3.12e-06 / 4.97e-07 | 0.9999999999999 | True |
| t4sd_sum_a655k_w8_C64 | 17.46 | 5.24 | 15.28 | 13.50 | 32.74 | prefill | 2.865x (2.865–2.866) | 1.000x (1.000–1.001) | 3.12e-06 / 4.97e-07 | 0.9999999999999 | True |
| t4sd_dot_a655k_w8_C64 | 17.46 | 5.24 | 15.28 | 13.49 | 32.74 | prefill | 2.865x (2.863–2.866) | 1.000x (0.999–1.001) | 3.12e-06 / 4.97e-07 | 0.9999999999999 | True |
| t4sd_dot_split_a819k_w8_C64 | 17.46 | 6.55 | 15.26 | 14.79 | 32.72 | prefill | 2.866x (2.863–2.867) | 1.000x (0.999–1.001) | 3.12e-06 / 4.97e-07 | 0.9999999999999 | True |
| t4sx_split_a819k_w8_C64 | 17.46 | 6.55 | 15.26 | 13.37 | 32.72 | prefill | 2.866x (2.864–2.866) | 1.000x (0.999–1.001) | 3.12e-06 / 4.97e-07 | 0.9999999999999 | True |

Load: run1 load 2.92->3.98 ; run2 load 3.74->3.72 ; run3 load 3.50->3.83

## Verdict

**Viable on memory (2.866x lower peak total than both int8 controls at C 64, above the 1.5x bar and the 2.8x hold condition). Not viable on speed against the matched int8.**
- **t4sd_dot_split_a819k_w8** (phase-split arena: 5.24 MB in prefill, 6.55 MB in decode). Peak total is 32.72 vs 93.80 MB, **2.866x** (2.863–2.867). Request time is **0.640x** of i8ip (0.636–0.654), which is 1.56x speed and meets the >=1.5x target against the legacy baseline. Decode is 0.587x of i8ip (7.9 vs 13.6 ms/step) and prefill 1.173x. That is 0.79x of the same-run t4ov request time (2515.9 vs 3317.5 ms).
- **The int8 control gets the same gain, and more.** i8sd (same int8 weights, prefill and 14.16 MB arenas as i8ip, but static split, 2 calls per chunk, sgemv into y, main-thread scale) runs at **0.512x** of i8ip request time (0.452–0.541) and decode 0.454x (6.0 ms/step), with identical memory (93.80 MB) and error. Against i8sd, the best ternary takes **1.250x** the request time (1.177–1.447) and **1.293x** the decode time (1.232–1.522). The fastest int8 is now about 1.25x faster than the fastest ternary at 2.87x the peak memory. So the ">=1.0x decode target met" result of 16c4cb5 and the 1.56x here are mostly int8-baseline call-overhead artifacts: i8ip spent about 2x its necessary decode time in per-tile numpy / GIL overhead.
- Attribution within ternary: the static split + main-thread epilogue with sum gives 0.731x of i8ip (vs 0.811x for t4ov). The sgemv reduce adds a little (0.718x). Phase-split 819 KB decode chunks give the biggest step (0.640x; 66 vs 84 calls per step).
- t4sx (int8-style expand + sgemv with 4-trit codes) is worse than T-MAC: 0.805x of i8ip, 1.572x of i8sd. At 16 B scratch per group-row the chunks are half as tall, so it needs 132 calls per step, and the expand + sgemv pass moves 4 B per weight.
- The decode peak is still under the prefill peak (14.79 vs 15.26 MB), so the 819 KB decode arena costs no peak total. About 0.47 MB of decode headroom is left.
- Error: max abs 3.12e-6 / rel 4.97e-7 vs float64 for every ternary config (3.24e-6 for both int8). Cos is 0.9999999999999 and repeats are bit-identical. The dot-reduce changes the summation order versus sum (micro: max rel 3.3e-7 vs 1.2e-7) but stays within the same error envelope vs f64.
- Caveats: one layer, synthetic weights, no RoPE / LM head, numpy kernels on a shared 8-CPU box (load 2.9–4.0), so time ratios carry about ±5–10% spread. Run 2 had i8ip slower (4338 ms) and t4sd_dot_a655k slower (3117 ms). The aliased take relies on numpy reading each index before writing its output (bit-exact here, not a documented contract).

## Pair files this wave

No pair reports this wave: no Trit Pack / Handshake / Quant Chief pair report reached this lane (builders idle, ROADMAP.md / BETA_TO_OS.md exhausted), so there are no pair files to link.

## Next question

With i8sd as the matched int8 baseline (6.0 ms/step decode, 2012 ms request), numpy T-MAC ternary decode is about 1.3x slower. Each chunk does an int64 index add plus a gather per 4 weights, while int8 does one cast plus an sgemv. Can ternary decode reach <=1.0x of i8sd decode time at >=2.8x peak total at C 64? One option is 8-trit u16 pair codes (same bytes) that gather from a 6561-entry pair table built only for one group block at a time and shared by all workers (block-major site order, using the ~0.47 MB decode headroom), which halves the gathered elements and the index adds. Alternatively, a smaller prefill peak (n × F activations) could free more decode headroom. If neither closes the gap, the lane should record that numpy T-MAC is capped near 0.8x of int8 speed, so the ternary case rests on the memory win alone.

## Micro-checks

### micro.py (single-thread decode op costs, output micro.txt)

```python
# decode-kernel micro-check (1 thread, 128 x 640 aliased block; and down 80 x 864): add(u8,i64->intp) vs copyto+iadd; take; sum vs matmul-ones
import numpy as np, time, tracemalloc
rng=np.random.default_rng(0)
def med(f,n=400):
    ts=[]
    for _ in range(n): t=time.perf_counter(); f(); ts.append(time.perf_counter()-t)
    return np.median(ts)*1e6
for R,G in ((128,640),(80,864),(128,576)):
    T=rng.random(G*81).astype(np.float32); c=rng.integers(0,81,(R,G)).astype(np.uint8); off=np.arange(G,dtype=np.int64)*81
    A=np.empty(R*G*8,np.uint8); ia=A.view(np.intp).reshape(R,G); ga=A[:R*G*4].view(np.float32).reshape(R,G); acc=np.empty(R,np.float32); one=np.ones(G,np.float32)
    ref=T[c.astype(np.intp)+off].sum(1)
    a1=lambda: np.add(c,off,out=ia)
    a2=lambda: (np.copyto(ia,c), np.add(ia,off,out=ia))
    tk=lambda: np.take(T,ia,out=ga,mode="clip")
    s1=lambda: np.sum(ga,1,out=acc)
    s2=lambda: np.matmul(ga,one,out=acc)
    a1();tk();s1();x1=acc.copy(); a2();tk();s2();x2=acc.copy()
    print(R,G,"exact add1/add2+sum:",np.allclose(x1,ref,rtol=1e-5),np.allclose(x2,ref,rtol=1e-5),"sum==ref bits",np.array_equal(x1,ref.astype(np.float32)))
    for nm,f in (("add u8+i64",a1),("copyto+iadd",a2),("take",lambda:(a1(),tk())),("sum",s1),("matmul ones",s2)):
        tracemalloc.start(); f(); pk=tracemalloc.get_traced_memory()[1]; tracemalloc.stop(); print(f"  {nm:12s} {med(f):8.1f} us  extra B {pk}")
```

```
128 640 exact add1/add2+sum: True True sum==ref bits True
  add u8+i64       51.3 us  extra B 123984
  copyto+iadd      43.5 us  extra B 62544
  take             99.7 us  extra B 123984
  sum              19.2 us  extra B 972
  matmul ones       4.6 us  extra B 416
80 864 exact add1/add2+sum: True True sum==ref bits True
  add u8+i64       39.0 us  extra B 125520
  copyto+iadd      34.5 us  extra B 63312
  take             82.0 us  extra B 125520
  sum              13.4 us  extra B 900
  matmul ones       3.1 us  extra B 416
128 576 exact add1/add2+sum: True True sum==ref bits True
  add u8+i64       43.4 us  extra B 130128
  copyto+iadd      37.1 us  extra B 65616
  take             80.0 us  extra B 130128
  sum              16.0 us  extra B 900
  matmul ones       3.8 us  extra B 416
```

### micro3.py (per-op thread scaling, output micro3.txt)

```python
# per-op thread scaling (each op alone; 13824 x 640 gate/up decode shape in 128-row blocks, separate intp / f32 buffers with valid data), W = 1/2/4/8, ms per full site
import numpy as np, time
from concurrent.futures import ThreadPoolExecutor
rng=np.random.default_rng(0); O,G,R=13824,640,128; c=rng.integers(0,81,(O,G)).astype(np.uint8); off=np.arange(G,dtype=np.int64)*81; T=rng.random(G*81).astype(np.float32)
one=np.ones(G,np.float32); y=np.empty(O,np.float32)
OPS={"add_u8_i64":lambda ib,gb,a,b: np.add(c[a:b],off,out=ib),
     "copyto_u8":lambda ib,gb,a,b: np.copyto(ib,c[a:b]),
     "iadd_i64":lambda ib,gb,a,b: np.add(ib,off,out=ib),
     "take":lambda ib,gb,a,b: np.take(T,ib,out=gb,mode="clip"),
     "sum_ax1":lambda ib,gb,a,b: np.sum(gb,1,out=y[a:b]),
     "add_reduce":lambda ib,gb,a,b: np.add.reduce(gb,axis=1,out=y[a:b]),
     "matmul_ones":lambda ib,gb,a,b: np.matmul(gb,one,out=y[a:b]),
     "dot_ones":lambda ib,gb,a,b: np.dot(gb,one,out=y[a:b]),
     "noop":lambda ib,gb,a,b: None}
for W in (1,2,4,8):
    pool=ThreadPoolExecutor(W)
    B=[(np.empty((R,G),np.intp),np.empty((R,G),np.float32)) for _ in range(W)]
    for ib,gb in B: np.add(c[:R],off,out=ib); np.take(T,ib,out=gb)
    tl=[(r,r+R) for r in range(0,O,R)]; P=[tl[w::W] for w in range(W)]; line=f"W{W}"
    for nm,op in OPS.items():
        def job(w):
            ib,gb=B[w]
            for a,b in P[w]: op(ib,gb,a,b)
            if nm=="iadd_i64": np.add(c[:R],off,out=ib)
        ts=[]
        for _ in range(30 if W>1 else 8):
            t=time.perf_counter(); list(pool.map(job,range(W))); ts.append(time.perf_counter()-t)
        line+=f" | {nm} {np.median(ts)*1e3:.2f}"
    print(line,flush=True); pool.shutdown()
```

```
W1 | add_u8_i64 6.15 | copyto_u8 1.90 | iadd_i64 3.27 | take 5.38 | sum_ax1 2.23 | add_reduce 2.06 | matmul_ones 0.63 | dot_ones 0.46 | noop 0.03
W2 | add_u8_i64 3.42 | copyto_u8 1.18 | iadd_i64 2.09 | take 2.92 | sum_ax1 1.39 | add_reduce 1.29 | matmul_ones 0.59 | dot_ones 0.60 | noop 0.05
W4 | add_u8_i64 1.74 | copyto_u8 0.70 | iadd_i64 1.40 | take 1.52 | sum_ax1 1.08 | add_reduce 0.72 | matmul_ones 0.65 | dot_ones 0.83 | noop 0.08
W8 | add_u8_i64 1.53 | copyto_u8 0.94 | iadd_i64 1.04 | take 1.34 | sum_ax1 1.39 | add_reduce 1.07 | matmul_ones 0.90 | dot_ones 0.98 | noop 0.15
```

### micro4.py (fixed total scratch: workers x block height, sum vs sgemv, static split; output micro4.txt)

```python
# fixed total decode scratch (8 x 655,360 B = 5.24 MB, aliased 8 B/elt): fewer workers with taller blocks (fewer numpy calls) vs W 8 x 128 rows,
# gate/up shape 13824 x 640; reduce = sum(axis 1) or dot(gb, ones) (BLAS sgemv); static even split, chunks <= R rows
import numpy as np, time, sys
from concurrent.futures import ThreadPoolExecutor
rng=np.random.default_rng(0); O,G=13824,640; c=rng.integers(0,81,(O,G)).astype(np.uint8); off=np.arange(G,dtype=np.int64)*81; T=rng.random(G*81).astype(np.float32)
one=np.ones(G,np.float32); y=np.empty(O,np.float32); ref=T[c.astype(np.intp)+off].astype(np.float64).sum(1)
TOT=8*655360
def plan(W,R):
    e=np.linspace(0,O,W+1).round().astype(int); out=[]
    for w in range(W):
        n=e[w+1]-e[w]; k=-(-n//R); s=np.linspace(e[w],e[w+1],k+1).round().astype(int); out.append(list(zip(s[:-1],s[1:])))
    return out
for rep in range(2):
  for W in (8,6,4,3,2):
    R=TOT//W//(G*8); pool=ThreadPoolExecutor(W); A=[np.empty(R*G*8,np.uint8) for _ in range(W)]; P=plan(W,R)
    for red in ("sum","dot"):
        def job(w):
            for a,b in P[w]:
                r=b-a; ib=A[w][:r*G*8].view(np.intp).reshape(r,G); gb=A[w][:r*G*4].view(np.float32).reshape(r,G)
                np.add(c[a:b],off,out=ib); np.take(T,ib,out=gb,mode="clip")
                if red=="sum": np.sum(gb,1,out=y[a:b])
                else: np.dot(gb,one,out=y[a:b])
        ts=[]
        for _ in range(40):
            t=time.perf_counter(); list(pool.map(job,range(W))); ts.append(time.perf_counter()-t)
        print(f"W{W} R{R} calls/site {3*sum(len(p) for p in P)} {red}: ms med {np.median(ts)*1e3:.3f} lo {min(ts)*1e3:.3f} hi {max(ts)*1e3:.3f} maxrel {np.abs(y-ref).max()/np.abs(ref).max():.1e}",flush=True)
    pool.shutdown()
```

```
W8 R128 calls/site 336 sum: ms med 3.527 lo 2.997 hi 7.957 maxrel 1.2e-07
W8 R128 calls/site 336 dot: ms med 2.993 lo 2.720 hi 4.835 maxrel 3.3e-07
W6 R170 calls/site 252 sum: ms med 3.122 lo 2.761 hi 4.116 maxrel 1.2e-07
W6 R170 calls/site 252 dot: ms med 2.641 lo 2.338 hi 4.341 maxrel 2.4e-07
W4 R256 calls/site 168 sum: ms med 3.794 lo 3.530 hi 4.445 maxrel 1.2e-07
W4 R256 calls/site 168 dot: ms med 3.387 lo 3.130 hi 5.345 maxrel 3.3e-07
W3 R341 calls/site 126 sum: ms med 4.925 lo 4.574 hi 7.057 maxrel 1.2e-07
W3 R341 calls/site 126 dot: ms med 4.405 lo 3.992 hi 6.170 maxrel 2.4e-07
W2 R512 calls/site 84 sum: ms med 7.257 lo 6.993 hi 8.887 maxrel 1.2e-07
W2 R512 calls/site 84 dot: ms med 7.165 lo 6.460 hi 8.830 maxrel 3.1e-07
W8 R128 calls/site 336 sum: ms med 3.198 lo 2.981 hi 6.117 maxrel 1.2e-07
W8 R128 calls/site 336 dot: ms med 2.827 lo 2.590 hi 3.583 maxrel 3.3e-07
W6 R170 calls/site 252 sum: ms med 2.910 lo 2.645 hi 3.874 maxrel 1.2e-07
W6 R170 calls/site 252 dot: ms med 2.462 lo 2.228 hi 3.923 maxrel 2.4e-07
W4 R256 calls/site 168 sum: ms med 3.722 lo 3.379 hi 5.662 maxrel 1.2e-07
W4 R256 calls/site 168 dot: ms med 3.319 lo 3.121 hi 4.664 maxrel 3.3e-07
W3 R341 calls/site 126 sum: ms med 4.826 lo 4.608 hi 7.193 maxrel 1.2e-07
W3 R341 calls/site 126 dot: ms med 4.363 lo 4.117 hi 5.005 maxrel 2.4e-07
W2 R512 calls/site 84 sum: ms med 6.936 lo 6.553 hi 9.796 maxrel 1.2e-07
W2 R512 calls/site 84 dot: ms med 6.257 lo 6.040 hi 7.142 maxrel 3.1e-07
```

## Script (rq10.py)

```python
#!/usr/bin/env python3
"""RQ10 (bench0245_1201, derived from bench1845_1130 rq9.py; same weights, seeds, f64 reference, tracemalloc and timing, same in-place layer_ip,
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
python3 + numpy only, no network, nothing bound.  Usage: OPENBLAS_NUM_THREADS=1 XSEED=s python3 rq9.py out.json"""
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
SDF = ("t4sd", "t4sx", "i8sd"); T4SD = ("t4sd", "t4sx"); _PL = {}; _SV = {}; ONES = {ng: np.ones(ng, np.float32) for ng in (D // 4, F // 4)}; pool6 = {}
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
    if fmt == "t4sd":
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
    list(pl.map(job, range(DW))); y *= m["g"]
    if acc is None: return y[None, :]
    acc[0] += y; return acc
def linz_dc_sd(fmt, X):
    y = lin_dc_sd(fmt, M["gu"], X)[0]; return silu_mul(y[:F], y[F:])[None, :]
import ast
CF = ast.literal_eval(os.environ.get("CFG", "None")) or {"i8ip_C64": ("i8ip", 64, 0, 0), "i8sd_C64": ("i8sd", 64, 0, 0),
      "t4ov_p64g640_d128g640_C64": ("t4ov", 64, 64, 128, 640, 640, 0),
      "t4sd_sum_a655k_w8_C64": ("t4sd", 64, 64, 640, 655360, 8, 0, "sum"), "t4sd_dot_a655k_w8_C64": ("t4sd", 64, 64, 640, 655360, 8, 0, "dot"),
      "t4sd_dot_split_a819k_w8_C64": ("t4sd", 64, 64, 640, 819200, 8, 1, "dot"), "t4sx_split_a819k_w8_C64": ("t4sx", 64, 64, 640, 819200, 8, 1, "dot")}
for _c in CF.values():
    if _c[0] == "t4ov" and _c[6]: stacked(_c[6])
WK = dict(t4sx=["c4"], t4sd=["c4"], i8sd=["Q"], t4ov=["c4"], t4gb=["c4"], i8gb=["Q"], i8=["Q"], u16=["c8"], t4h=["c4"], t4l=["c4"], i8ip=["Q"], t4lip=["c4"]); LB = dict(t4sx=LUT4F.nbytes, t4sd=LUT4F.nbytes, i8sd=0, t4ov=LUT4F.nbytes, t4gb=LUT4F.nbytes, i8gb=0, i8=0, u16=LUT8F.nbytes, t4h=LUT4F.nbytes, t4l=LUT4F.nbytes, i8ip=0, t4lip=LUT4F.nbytes)
def request(xs, cfg, keep=False, mem=False):
    fmt, C, rtp, rtd = CF[cfg][:4]; lp, ld = (lin_pf_l, lin_dc_l) if fmt in ("t4l", "t4lip") else (lin_pf_gb, lin_dc_gb) if fmt in GBF else (lin_pf_ov, lin_dc_ov) if fmt in OVF else (lin_pf_ov, lin_dc_sd) if fmt in T4SD else (lin_pf, lin_dc_sd) if fmt == "i8sd" else (lin_pf, lin_dc)
    LY = layer_ip if (fmt.endswith("ip") or fmt in GBF or fmt in OVF or fmt in SDF) else layer
    if fmt in OVF: _VW.clear(); P_, R_, GP_, GD_, U_ = CF[cfg][2:7]; nb = ov_bytes(P_, R_, GP_, GD_, U_); LEAN.update(p=P_, d=R_, GP=GP_, GD=GD_, U=U_, nb=nb, accb=2 * max(R_, 2 * U_) * 4, A=[np.empty(nb, np.uint8) for _ in range(W)])
    _SV.clear()
    if fmt in T4SD:
        _VW.clear(); P_, GP_, DB_, DW_, SP_, RD_ = CF[cfg][2:8]; nb = ov_bytes(P_, 0, GP_, 0, 0)
        if not SP_: assert DB_ <= nb and DW_ == W
        LEAN.update(p=P_, d=0, GP=GP_, GD=0, U=0, nb=nb, accb=0, dbytes=DB_, DW=DW_, split=SP_, red=RD_, A=[np.empty(nb, np.uint8) for _ in range(W)]); LEAN["AD"] = None if SP_ else LEAN["A"]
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
    t1 = pc()
    for j in range(N_DEC):
        ts = pc(); yd = LY(xs[P_LEN + j:P_LEN + j + 1], fmt, ld, Kc, Vc, P_LEN + j, td); steps.append(pc() - ts)
        if keep: ys.append(yd)
    t_dc = pc() - t1
    r = dict(pf=t_pf * 1e3, dc=t_dc * 1e3, tot=(t_pf + t_dc) * 1e3, step_med=float(np.median(steps)) * 1e3, dc_lin=td["lin"] * 1e3, dc_att=td["att"] * 1e3)
    if mem: r["pk_pf"] = pk_pf; r["pk_dc"] = tracemalloc.get_traced_memory()[1]
    LEAN.pop("A", None); LEAN.pop("AD", None); _VW.clear(); _SV.clear()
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

close: 4ba3aafe44b491d1
