---
local: true
date: 2026-11-30
wave: "2026-11-30 18:45 fire (fired 18:45 MT, ran ~18:46–19:20 MT; no pair reports this wave; Quant Chief has named no eligible item: builders idle, ROADMAP.md / BETA_TO_OS.md exhausted)"
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: "viable (on memory, 2.865x lower peak total than i8ip at C 64, and the <=1.0x decode-time target is now met: decode 0.760x, request 0.790x of i8ip; speed alone is 1.27x, below the 1.5x speed bar). Aliased-scratch t4ov kernels: the decode take writes its f32 output over the front of its own intp index buffer (8 B per group-row instead of 12) and the prefill intp index sits in the back half of the f32 tile (16 B instead of 24). That lets a 5.25 MB 8-worker arena hold full-width 128 x 640 decode blocks and 64 x 640 prefill tiles, so the q/k/v, o, gate and up decode tasks are one add + one take + one sum per 128 rows. t4ov_p64g640_d128g640 at C 64: 32.75 vs 93.81 MB peak total (2.865x), request 0.790x (0.721–0.803), decode 0.760x (0.683–0.774), prefill 1.088x; max abs 3.12e-6 vs f64, bit-identical. Stacked gate+up rows (u64) give no extra gain (decode 0.777x): at a fixed arena they do not cut the call count."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, end-to-end, request, chunked-prefill, prefill, decode, kv-cache, t-mac, activation-lut, four-trit-pack, in-place, aliased-scratch, np-take, intp-index, full-width-block, stacked-gate-up, numpy-call-count, arena, tile-size, gil, thread-pool, tracemalloc, peak-memory, int8-control, int8, numpy, viable]
---

# Aliased take scratch (intp index and f32 gather output share one buffer) lets a 5.25 MB arena hold full-width 128 x 640 decode blocks: at C 64 ternary keeps 2.87x lower peak total than the matched int8 and now runs at 0.79x of its request time (decode 0.76x). Viable on memory, and the <=1.0x decode target is met

Previous note: [[2026-11-30_1448_group-blocked-decode-k-blocked-prefill-no-full-width-intp-tile-c64-int8ip-over-t4gb-peak-total-2p87x-5p31mb-arena-1p14x-of-int8-time-decode-1p07x-viable-on-memory-misses-time]]. It got t4gb_p32g864_d128g432 to 2.875x lower peak total than i8ip at C 64 (32.64 vs 93.81 MB, 5.31 MB arena), but at 1.144x of i8ip request time and 1.072x decode. Its diagnosis was that decode time tracks the number of (rows × group-block) numpy calls. Its next question, used as this wave's question: can we do more work per numpy call (for example stacked gate+up add/take/sum, or wider decode tasks) and bring ternary decode to <=1.0x int8 time at <=5.3 MB shared scratch while keeping >=2.8x peak total at C 64? Earlier lane notes changed tile sizes (0241), the unpack arithmetic (0547), the layer buffers (1041) and group blocking with separate intp + f32 buffers (1448). None of them aliased the take output onto its own index buffer or stacked the gate/up rows, so this is not a repeat.

## Question

The workload is the same chunked request as 02:41 / 05:47 / 10:41 / 14:48: a 1024-token prefill in 64-token causal chunks plus 256 B 1 decode steps, through a full bitnetd layer (q/k/v fused 3840x2560, o 2560x2560, gate/up fused 13824x2560, down 2560x6912, GQA 20 q / 5 kv heads × 128 over an f32 KV cache of 1280 positions), with a W 8 pool and the in-place layer from 10:41. The question is whether cutting the scratch bytes per gathered element lets each numpy call cover a full-width block inside the same <=5.3 MB arena, and whether that brings t4 decode to <=1.0x of i8ip while keeping >=2.8x lower peak total.

## Method

- Box: 8 CPUs, numpy 2.5.4, OPENBLAS_NUM_THREADS=1, ThreadPoolExecutor(8). Nothing is bound, there's no network, and it's python3 + numpy only with no installs or downloads. The box is shared (load 1.3–3.9 during runs; run 3 ran under higher load, i8ip 5598 ms), so ratios are taken within a run.
- **Aliasing check first (micro.py, below)**: np.take with 1-D T reads index k and then writes out[k]. Decode can therefore point `out=` at an f32 view over the front of its own R×G intp index buffer. out[k] occupies bytes 4k..4k+4, and every index whose bytes it overwrites (m <= k/2) has already been read. Prefill can put the intp index in the back half of the P×G×4 f32 tile (index m at 8PG+8m; out[k] = 16k..16k+16 only overlaps m <= k). numpy checks out-vs-source overlap only, not out-vs-index, so no hidden copy is made: tracemalloc shows the same 123,984 B (ufunc cast buffers of the add) for aliased and separate decode, and 232 B for the aliased prefill take. Both outputs are bit-exact against a fancy-index reference. This is an implementation property of numpy's take loop, checked here by exact equality and by the f64 reference below, not a documented guarantee. Scratch per gathered element drops from 12 B to 8 B (decode) and from 24 B to 16 B (prefill).
- Harness: rq9.py (below) is the 14:48 rq8.py. It keeps the same weights (seeded synthetic ternary, rng 1234, per-row f32 scales), the same in-place layer, and the same f64 reference, error, tracemalloc and timing code. It adds **t4ov** kernels with config (fmt, C, P, R, GP, GD, U) and arena per worker max(P·GP·16, R·GD·8, 2U·GD·8) + 2·max(R,2U)·4 B:
  - decode: per R-row task and GD-group block, `add(codes, off, out=ib)`, then `take(T, ib, out=gb)` with gb aliased onto ib, then `sum(gb, 1, out=acc)` (a second block adds into acc), then `acc *= g`. With R 128 / GD 640, q/k/v, o, gate and up are a single full-width block (3 numpy calls per 128 rows). Down (1728 groups) gets 3 blocks of 576.
  - prefill: per P-row tile and GP-group block, `copyto(codes -> intp in the tile's back half)`, then `take(LUT4F, axis=0, out=tile)`, then `X @ tile.T` (K-blocked only when GP < groups). With P 64 / GP 640, the D-input sites are full width.
  - U>0 (stacked gate+up, the named candidate): gu codes and scales are stored row-stacked in 2U-row pairs [gate kU:(k+1)U ; up kU:(k+1)U]. This is a one-time layout with the same bytes, replacing the gu layout, and it is counted as the same weight bytes. Decode does one add/take/sum over each 2U-row pair, then silu(gate)·up.
  - Configs at C 64: i8ip (matched int8, unchanged), t4gb_p32g864_d128g432 (14:48 best, control), t4ov_p64g640_d128g640 (5.25 MB), t4ov_p64g640_d128g640_u64 (stacked gate+up, 5.25 MB), t4ov_p64g640_d64g1296 (wider-but-fewer-rows decode, down in 2 blocks, 5.31 MB), and t4ov_p32g640_d64g640 (2.63 MB).
- micro2.py (8 threads, the 13824 × 640 gate/up decode shape, 60 reps × 2 orders) isolates the effect. With 128-row tasks, 2 × 320-group blocks with separate buffers (the t4gb layout, 0.49 MB/worker) take 7.8–8.1 ms. One 640-group block with separate buffers (0.98 MB/worker, over the budget) takes 4.6–5.5 ms, and one aliased 640-group block (0.66 MB/worker) takes 4.7 ms. So the speed comes from fewer calls per row (full-width blocks), and the aliasing is what lets those blocks fit in the 5.3 MB budget. The aliasing itself is speed-neutral.
- Error: each config runs twice against a float64 one-shot causal pass over all 1280 rows, checking max abs / rel, cos, and bit-identity. Memory: tracemalloc over a whole request, with the peak reset between prefill and decode; peak total = weights (codes + scales + LUT) + max phase peak. Time: one warm request per config, then 3 rounds in rotated order, over 3 seeds (XSEED 1–3); the tables give the median of the 3 per-run medians, with range.
- Command: `cd /workspace/bench1845_1130; bash runall.sh; python3 agg.py; OPENBLAS_NUM_THREADS=1 python3 micro2.py` where runall.sh is `OPENBLAS_NUM_THREADS=1 python3 micro.py > micro.txt; for s in 1 2 3; do OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s python3 rq9.py run$s.json > run$s.txt 2> run$s.err; done`

## Results (3 seeds × 3 rounds)

### Time (3 seeds × 3 rotated rounds, after one warm request each)

| config | request ms, median of 3 run medians (range) | all 9 requests lo–hi | prefill ms | decode ms (256 steps) | decode step ms | request time / i8ip (median, range) | prefill / i8ip | decode / i8ip |
|---|---|---|---|---|---|---|---|---|
| i8ip_C64 | 4430.3 (4184.4–5598.2) | 4005.6–5739.2 | 422.7 (422.2–626.8) | 4007.6 (3816.1–4971.4) | 15.4 (14.4–18.6) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) | 1.000x (1.000–1.000) |
| t4gb_p32g864_d128g432_C64 | 4707.0 (4465.2–5537.2) | 4355.6–5560.7 | 732.2 (684.1–787.5) | 3974.8 (3798.7–4738.7) | 15.3 (14.6–18.2) | 1.062x (0.989–1.067) | 1.620x (1.256–1.732) | 0.992x (0.953–0.995) |
| t4ov_p64g640_d128g640_C64 | 3360.9 (3195.4–4420.7) | 2940.9–4560.2 | 461.9 (460.0–583.8) | 2899.0 (2735.3–3849.0) | 11.1 (10.4–14.7) | 0.790x (0.721–0.803) | 1.088x (0.931–1.094) | 0.760x (0.683–0.774) |
| t4ov_p64g640_d128g640_u64_C64 | 3452.0 (3121.6–4532.2) | 3066.5–5566.9 | 489.7 (428.9–611.0) | 2964.9 (2674.6–3923.4) | 11.5 (10.3–15.2) | 0.810x (0.705–0.825) | 1.015x (0.975–1.160) | 0.777x (0.667–0.789) |
| t4ov_p64g640_d64g1296_C64 | 4650.9 (4269.1–6059.1) | 4166.2–7523.6 | 449.4 (435.3–641.7) | 4163.1 (3833.8–5471.0) | 16.0 (14.7–20.6) | 1.082x (0.964–1.111) | 1.030x (1.024–1.064) | 1.091x (0.957–1.101) |
| t4ov_p32g640_d64g640_C64 | 4880.5 (4695.8–6815.3) | 4581.1–7306.4 | 655.3 (650.4–991.7) | 4256.5 (4037.0–5813.9) | 16.3 (15.5–22.3) | 1.166x (1.060–1.217) | 1.552x (1.539–1.582) | 1.115x (1.007–1.169) |

### Memory and error (tracemalloc over the whole request, peak reset between prefill and decode; peak total = weights + max phase peak)

| config | weights (+LUT) MB | per-request arenas (8 workers) MB | prefill peak transient MB | decode peak transient MB | peak total MB | peak phase | i8ip / config peak total | t4gb_p32g864_d128g432 (e11032d best) / config peak total | max abs / rel err vs f64 | min cos | bit-identical repeat |
|---|---|---|---|---|---|---|---|---|---|---|---|
| i8ip_C64 | 69.56 | 14.16 (64 x F f32 per worker) | 24.25 | 20.95 | 93.81 | prefill | 1.000x (1.000–1.000) | 0.348x (0.348–0.348) | 3.24e-06 / 5.02e-07 | 0.9999999999999 | True |
| t4gb_p32g864_d128g432_C64 | 17.46 | 5.31 | 15.18 | 13.63 | 32.64 | prefill | 2.874x (2.874–2.875) | 1.000x (1.000–1.000) | 3.47e-06 / 5.53e-07 | 0.9999999999999 | True |
| t4ov_p64g640_d128g640_C64 | 17.46 | 5.25 | 15.29 | 13.60 | 32.75 | prefill | 2.865x (2.864–2.866) | 0.997x (0.997–0.997) | 3.12e-06 / 4.97e-07 | 0.9999999999999 | True |
| t4ov_p64g640_d128g640_u64_C64 | 17.46 | 5.25 | 15.27 | 13.60 | 32.73 | prefill | 2.866x (2.865–2.868) | 0.997x (0.997–0.997) | 3.12e-06 / 4.97e-07 | 0.9999999999999 | True |
| t4ov_p64g640_d64g1296_C64 | 17.46 | 5.31 | 15.36 | 13.63 | 32.82 | prefill | 2.858x (2.858–2.860) | 0.994x (0.994–0.995) | 3.12e-06 / 4.97e-07 | 0.9999999999999 | True |
| t4ov_p32g640_d64g640_C64 | 17.46 | 2.63 | 12.49 | 10.98 | 29.95 | prefill | 3.132x (3.132–3.134) | 1.090x (1.090–1.090) | 3.12e-06 / 4.97e-07 | 0.9999999999999 | True |

Load: run1 load 2.76->3.89 ; run2 load 3.52->3.15 ; run3 load 2.98->3.51

## Verdict

**Viable on memory (2.865x, above both the 1.5x bar and the 2.8x hold condition), and the <=1.0x decode-time target is met. On speed alone it is 1.27x, below the 1.5x bar.**
- **t4ov_p64g640_d128g640** (5.25 MB arena, under 5.3 MB): peak total 32.75 MB vs 93.81 MB for i8ip, **2.865x** (2.864–2.866). Request time is **0.790x** of i8ip (0.721–0.803), decode is **0.760x** (0.683–0.774; 11.1 vs 15.4 ms/step), and prefill is 1.088x (0.931–1.094). Against the same-run 14:48 control t4gb_p32g864_d128g432 (2.874x, 1.062x request, 0.992x decode this run; it was 1.144x / 1.072x at 14:48, so the box ran i8ip relatively slower tonight), t4ov is 0.997x on peak memory and about 0.74x on request time. All three seeds put decode under 1.0x (0.683 / 0.760 / 0.774).
- Stacked gate+up (u64) **does not help**: decode 0.777x (0.667–0.789), request 0.810x, which is within the spread of the unstacked t4ov. At a fixed arena, a 2U-row stacked block costs the same number of add/take/sum calls as separate R = 2U gate and up tiles. The gain comes from full-width blocks, not from stacking.
- Fewer rows with wider blocks is worse. d64g1296 (64-row tasks, down in 2 × 864) gives 1.091x decode, and p32/d64 at a 2.63 MB arena gives 1.115x decode / 1.166x request, but **3.132x** peak total (29.95 MB). The task-count / call-count cost of 64-row decode tasks outweighs the wider down block.
- The peak is still the prefill phase (15.29 MB transient; decode 13.60 MB). Beyond the arena, the floor is the 6.55 MB KV cache plus the n × F z / rms / residual activations.
- Error: max abs 3.12e-6 / rel 4.97e-7 vs float64 for every t4ov config (3.24e-6 for i8ip, 3.47e-6 for t4gb). Full-width blocks remove the K-blocked summation split. Cos is 0.9999999999999 and repeats are bit-identical.
- Caveats: one layer, synthetic weights, no RoPE / LM head, numpy kernels on a shared 8-CPU box (load 1.3–3.9; run 3 slower overall). Time ratios have about ±5–10% spread. The aliasing relies on numpy's take reading each index before writing its output element. That held bit-exactly here (numpy 2.5.4) but is not a documented API contract, so a production kernel should keep an equality self-check or use a C/ctypes gather.

## Pair files this wave

No pair reports this wave: no Trit Pack / Handshake / Quant Chief pair report reached this lane (builders idle, ROADMAP.md / BETA_TO_OS.md exhausted), so there are no pair files to link.

## Next question

Decode now beats int8 (0.76x) at 2.87x lower peak, but the request-level speed win is only 1.27x, short of the 1.5x speed bar. The remaining ternary costs are the prefill (1.09x of i8ip) and the 3-block down decode (1728 groups at R 128 → 576-group blocks). Can a down-specific layout do the down site in fewer calls inside the same 5.25 MB arena? Options are R 96 × 864 down blocks with R 128 elsewhere, or splitting down's input into two halves fed by the two z halves, so each half is a full-width 864-group block. The prefill could also batch the q/k/v + o expand into fewer, larger GEMMs. The aim is >=1.5x request speed vs i8ip at C 64 with >=2.8x peak memory, or a clear statement that numpy call overhead caps it near 1.3x.

## Micro-check (micro.py, output in micro.txt)

```python
# aliasing check: np.take(out=f32 view over the front of its own intp index buffer) (decode) and
# np.take(LUT4F, axis=0, out=f32 tile) with the intp index in the back half of the same tile (prefill): correctness, hidden allocs, time
import numpy as np, tracemalloc, time
rng=np.random.default_rng(0); P3=3**np.arange(4); LUT4F=np.ascontiguousarray(((np.arange(81)[:,None]//P3[None,:])%3-1).astype(np.float32))
R,G=128,640; T=rng.random(G*81).astype(np.float32); c=rng.integers(0,81,(R,G)).astype(np.uint8); off=np.arange(G)*81
ref=T[c.astype(np.intp)+off]
def med(f,n=300):
    ts=[]
    for _ in range(n): t=time.perf_counter(); f(); ts.append(time.perf_counter()-t)
    return np.median(ts)*1e6
# separate buffers (t4gb style, 12 B/elt)
ib=np.empty((R,G),np.intp); gb=np.empty((R,G),np.float32)
def sep(): np.add(c,off,out=ib); np.take(T,ib,out=gb,mode="clip"); return gb.sum(1)
# aliased (8 B/elt)
A=np.empty(R*G*8,np.uint8); ia=A.view(np.intp).reshape(R,G); ga=A[:R*G*4].view(np.float32).reshape(R,G)
def ali(): np.add(c,off,out=ia); np.take(T,ia,out=ga,mode="clip"); return ga.sum(1)
s1=sep(); s2=ali(); print("decode alias exact:", np.array_equal(gb,ref), np.array_equal(ga,ref), np.array_equal(s1,s2))
for nm,f in (("sep",sep),("alias",ali)):
    tracemalloc.start(); f(); pk=tracemalloc.get_traced_memory()[1]; tracemalloc.stop(); print(nm,"take+add+sum peak extra B",pk,"us",round(med(f),1))
# prefill: f32 tile P x G x 4, index intp in the back half
P=64; cp=rng.integers(0,81,(P,G)).astype(np.uint8); rp=LUT4F[cp]
B=np.empty(P*G*16,np.uint8); s3=B.view(np.float32).reshape(P,G,4); ibp=B[P*G*8:].view(np.intp).reshape(P,G)
def pal(): np.copyto(ibp,cp); np.take(LUT4F,ibp,axis=0,out=s3,mode="clip")
pal(); print("prefill alias exact:", np.array_equal(s3,rp))
tracemalloc.start(); pal(); print("prefill alias peak extra B",tracemalloc.get_traced_memory()[1]); tracemalloc.stop()
s3b=np.empty((P,G,4),np.float32); ibb=np.empty((P,G),np.intp)
def psep(): np.copyto(ibb,cp); np.take(LUT4F,ibb,axis=0,out=s3b,mode="clip")
print("prefill us sep",round(med(psep),1),"alias",round(med(pal),1))
```

micro.txt:

```
decode alias exact: True True True
sep take+add+sum peak extra B 123984 us 128.6
alias take+add+sum peak extra B 123984 us 121.2
prefill alias exact: True
prefill alias peak extra B 232
prefill us sep 34.6 alias 35.6
```

## Isolation (micro2.py, output in micro2.txt)

```python
# 8-thread isolation on the gate/up decode shape (13824 x 640 codes): which part of the t4ov gain is the single full-width block (fewer calls)
# and which is the 8 B aliased scratch?  per (128-row task): sep2 = t4gb 2 x 320-group blocks with separate intp + f32 (12 B, 0.49 MB/worker),
# sep1 = one 640-group block with separate buffers (12 B, 0.98 MB/worker, over budget), ali1 = one 640-group block aliased (8 B, 0.66 MB/worker)
import numpy as np, time
from concurrent.futures import ThreadPoolExecutor
rng=np.random.default_rng(0); O,G,R,W=13824,640,128,8; c=rng.integers(0,81,(O,G)).astype(np.uint8); off=np.arange(G)*81; T=rng.random(G*81).astype(np.float32)
pool=ThreadPoolExecutor(W); y=np.empty(O,np.float32)
def mk(kind):
    if kind=="ali1": A=np.empty(R*G*8,np.uint8); return [(A.view(np.intp).reshape(R,G),A[:R*G*4].view(np.float32).reshape(R,G))]
    if kind=="sep1": return [(np.empty((R,G),np.intp),np.empty((R,G),np.float32))]
    return [(np.empty((R,G//2),np.intp),np.empty((R,G//2),np.float32))]
def task(kind,bufs,ts):
    for a in ts:
        if kind=="sep2":
            ib,gb=bufs[0]; acc=np.empty(R,np.float32)
            for j in (0,G//2): np.add(c[a:a+R,j:j+G//2],off[j:j+G//2],out=ib); np.take(T,ib,out=gb,mode="clip"); (np.sum(gb,1,out=acc) if j==0 else acc.__iadd__(gb.sum(1)))
            y[a:a+R]=acc
        else:
            ib,gb=bufs[0]; np.add(c[a:a+R],off,out=ib); np.take(T,ib,out=gb,mode="clip"); np.sum(gb,1,out=y[a:a+R])
for kind in ("sep2","sep1","ali1")*2:
    B=[mk(kind) for _ in range(W)]; tl=list(range(0,O,R)); parts=[tl[w::W] for w in range(W)]; ts=[]
    for _ in range(60): t=time.perf_counter(); list(pool.map(lambda w: task(kind,B[w],parts[w]),range(W))); ts.append(time.perf_counter()-t)
    print(kind,"ms med %.3f lo %.3f hi %.3f"%(np.median(ts)*1e3,min(ts)*1e3,max(ts)*1e3), flush=True)
```

micro2.txt:

```
sep2 ms med 7.779 lo 6.448 hi 20.933
sep1 ms med 4.574 lo 3.426 hi 6.951
ali1 ms med 4.716 lo 3.958 hi 16.621
sep2 ms med 8.052 lo 7.211 hi 11.993
sep1 ms med 5.454 lo 4.347 hi 13.150
ali1 ms med 4.742 lo 4.136 hi 8.182
```

## Script (rq9.py)

```python
#!/usr/bin/env python3
"""RQ9 (bench1845_1130, derived from bench1448_1130 rq8.py; same weights, seeds, f64 reference, tracemalloc and timing, same in-place layer_ip):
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
    if fmt in OVF: return linz_pf_ov(X)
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
import ast
CF = ast.literal_eval(os.environ.get("CFG", "None")) or {"i8ip_C64": ("i8ip", 64, 0, 0), "t4gb_p32g864_d128g432_C64": ("t4gb", 64, 32, 128, 864, 432),
      "t4ov_p64g640_d128g640_C64": ("t4ov", 64, 64, 128, 640, 640, 0), "t4ov_p64g640_d128g640_u64_C64": ("t4ov", 64, 64, 128, 640, 640, 64),
      "t4ov_p64g640_d64g1296_C64": ("t4ov", 64, 64, 64, 640, 1296, 0), "t4ov_p32g640_d64g640_C64": ("t4ov", 64, 32, 64, 640, 640, 0)}
for _c in CF.values():
    if _c[0] == "t4ov" and _c[6]: stacked(_c[6])
WK = dict(t4ov=["c4"], t4gb=["c4"], i8gb=["Q"], i8=["Q"], u16=["c8"], t4h=["c4"], t4l=["c4"], i8ip=["Q"], t4lip=["c4"]); LB = dict(t4ov=LUT4F.nbytes, t4gb=LUT4F.nbytes, i8gb=0, i8=0, u16=LUT8F.nbytes, t4h=LUT4F.nbytes, t4l=LUT4F.nbytes, i8ip=0, t4lip=LUT4F.nbytes)
def request(xs, cfg, keep=False, mem=False):
    fmt, C, rtp, rtd = CF[cfg][:4]; lp, ld = (lin_pf_l, lin_dc_l) if fmt in ("t4l", "t4lip") else (lin_pf_gb, lin_dc_gb) if fmt in GBF else (lin_pf_ov, lin_dc_ov) if fmt in OVF else (lin_pf, lin_dc)
    LY = layer_ip if (fmt.endswith("ip") or fmt in GBF or fmt in OVF) else layer
    if fmt in OVF: _VW.clear(); P_, R_, GP_, GD_, U_ = CF[cfg][2:7]; nb = ov_bytes(P_, R_, GP_, GD_, U_); LEAN.update(p=P_, d=R_, GP=GP_, GD=GD_, U=U_, nb=nb, accb=2 * max(R_, 2 * U_) * 4, A=[np.empty(nb, np.uint8) for _ in range(W)])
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
    res = dict(cfg={k: list(v) for k, v in CF.items()}, lean_bytes={**{k: lbytes(v[2], v[3], v[4] if len(v) > 4 else v[2], v[5] if len(v) > 5 else None) for k, v in CF.items() if v[0] in ("t4l", "t4lip")}, **{k: gb_bytes(*v[:1], *v[2:6]) for k, v in CF.items() if v[0] in GBF}, **{k: ov_bytes(*v[2:7]) for k, v in CF.items() if v[0] in OVF}}, xseed=seed, numpy=np.__version__, cpus=os.cpu_count(), W=W, RT=RT, ROUNDS=ROUNDS, load0=os.getloadavg(), err={}, mem={}, time={})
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

close: 885346f25ac6dff8
