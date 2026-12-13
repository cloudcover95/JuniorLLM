---
local: true
date: 2026-12-12
wave: "2026-12-12 18:46 fire (bench 18:48-18:51 MT, 5 seeds x 2 fresh-process reps per mode plus 1 profiled process per mode per seed, 25 timed warm steps after 3 warm-ups, mode order rotated per seed, seed start gated to 1-min load < 2.0; observed load 1.50-2.93). No quant pair reports reached this run. Question = the 14:49 note's next question."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: not-viable
verdict_detail: "Target was t5sx step <= 1.3x i8sd persy (table build included) at total peak >= 3.0x below it, max rel err <= 1e-6. A T-MAC-style activation LUT (Tx = x5 @ LUT5^T, n5 x 256 f32 per site per step, then one gather of n5 per row and a ones-dot sum) is slower than today's t5f: tm (rows sized to an 820k f32 n5 tile) 2.16x i8sd at 2.07x lower peak; tm2 (t5f-sized tiles) 2.38x at 3.59x lower peak; t5f 1.77x at 3.26x. Error is fine (3.0e-7). The gather count drops 5x but the scalar take plus code+offset index add cost more than t5f's 5-wide row take; table build is only ~0.653 ms/step."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, decode, t-mac, activation-lut, t5sx, int8, i8sd, take, b1, numpy, not-viable]
---

# B 1, one bitnetd layer: T-MAC-style activation LUT (n5 x 256 f32 table, one gather of n5 per row, no weight tile). tm 2.16x i8sd, tm2 2.38x at 3.59x lower peak, vs t5f 1.77x. Not viable

Previous note: [[2026-12-12_1449_b1-t5sx-per-op-split-take-51pct-two-stage-int8-take-2p20x-i8sd-byte-pair-lut10-2p32x-misses-1p3x-not-viable]]. It found the LUT take is 51% of t5sx worker time and the take costs about the same per index whatever the element width, and asked to drop the weight-side take for a T-MAC-style activation LUT.

Not a repeat: no earlier note built an activation-side table or removed the f32 weight tile and dot from the t5sx path.

## Question

One bitnetd decoder layer (D 2560, F 6912; q, k, v, o, gate+up, down), B 1, 8 workers, persistent tiles and preallocated Y/XT (persy). Per site per step, build Tx[g, c] = dot(LUT5[c], x[5g:5g+5]) for the 256 code slots of each 5-column group (n5 x 256 f32). Each output row is y[r] = sum_g Tx[g, code[r, g]]. Does this bring t5sx to step <= 1.3x i8sd persy (build included) at total peak >= 3.0x below it, with max rel err <= 1e-6?

## Method

- Codes: the local code set symlinked from `/workspace/bench1449_1212/codes` (same as 14:49). numpy only, no downloads, nothing bound, no network.
- Kernels:
  - `i8`: i8sd persy (int8 rows -> f32 tile -> dot, 900k arena).
  - `t5f`: t5sx today (uint8 codes -> intp copy -> take 256x5 f32 LUT -> f32 tile -> dot, 820k arena).
  - `tm`: build Tx once per site per step on the main thread (`np.dot(x.reshape(n5,5), LUT5F.T, out=Tx)`, shared by all workers, max 1.42 MB for down). Per tile: `np.add(codes, 256*g, out=intp_tile)`, then `np.take(Tx.ravel(), idx, out=f32_tile)` into an (r, n5) tile, then `np.dot(tile, ones(n5,1))` for the row sum. Rows sized so the f32 n5 tile is 820k, which makes tiles 5x taller than t5f.
  - `tm2`: same as tm with t5f-sized rows (820k / (5*n5*4)), so scratch matches t5f.
- Total peak = VmHWM minus VmRSS before weight load (the Tx table is inside it). Step ratios are medians of per-seed ratios, with ranges in brackets.
- Per-op times come from separate profiled processes and are used only for shares.
- Seeds 12121847-12121851. Error = max rel vs a float64 int8 reference on gate+up, down and q.

Command, from `/workspace/bench1846_1212`:

```
./run.sh   # for each seed 1..5, rotated mode order over "i8 t5f tm tm2": 2x python3 rq47.py MODE 1212184{6+s}, then 1x python3 rq47.py MODE SEED prof
```

Core of the tm kernel (rq47.py):

```python
np.dot(XT[:, 0].reshape(n5, 5), LUT5FT, out=tx)          # per site per step, Tx n5 x 256
np.add(w[a:b], off, out=ib[:r], casting="unsafe")        # idx = code + 256*g
np.take(txf, ib[:r], out=s[:r], mode="clip")             # (r, n5) f32
np.dot(s[:r], one, out=Y[a:b])                           # row sums
```

## Results

| mode | weights MB | table MB | step median ms (min-max) | step vs i8 (paired) | vs t5f | scratch peak MB | total peak MB | i8 peak / mode peak | max rel err |
|---|---|---|---|---|---|---|---|---|---|
| i8 (i8sd persy) | 69.47 | 0 | 6.23 (5.74-7.99) | 1.00x (1.00-1.00) | 0.56x | 7.57 | 77.07 | 1.00x | 4.0e-7 |
| t5f (t5sx today) | 13.9 | 0 | 10.87 (9.53-15.13) | 1.77x (1.57-1.96) | 1.00x | 9.73 | 23.65 | 3.26x | 3.9e-7 |
| tm (activation LUT, tall tiles) | 13.9 | 1.42 | 14.22 (12.59-18.63) | 2.16x (1.90-2.90) | 1.21x | 23.32 | 37.24 | 2.07x | 3.0e-7 |
| tm2 (activation LUT, t5f tiles) | 13.9 | 1.42 | 14.76 (13.36-20.97) | 2.38x (2.23-2.64) | 1.42x | 7.57 | 21.48 | 3.59x | 3.0e-7 |

Per-op worker time, ms per step per worker (share), medians of 5 profiled processes; table build is main-thread ms per step:

| mode | idx (copy or code+offset) | take | dot / row sum | Tx build |
|---|---|---|---|---|
| i8 (copyto counted as take) | 0 (0%) | 3.28 (58%) | 2.4 (42%) | 0 |
| t5f | 1.93 (20%) | 5.9 (62%) | 1.68 (18%) | 0 |
| tm | 3.07 (41%) | 3.29 (44%) | 1.12 (15%) | 0.653 |
| tm2 | 4.1 (38%) | 4.73 (44%) | 2.01 (19%) | 0.675 |

| target | result | status |
|---|---|---|
| step <= 1.3x i8sd persy | best tm 2.16x, tm2 2.38x; t5f 1.77x | missed |
| total peak >= 3.0x below i8sd | tm2 3.59x, t5f 3.26x, tm 2.07x | met by tm2 and t5f |
| max rel err <= 1e-6 | 3.0e-7 | met |

## Verdict

**Not viable.** The activation LUT is slower than today's t5sx path, not faster.
- The gather count drops 5x (n5 per row instead of 5*n5), but numpy's scalar take does not get 5x cheaper per row than t5f's 5-wide row take, and the code+offset index pass (`np.add` uint8 + intp) costs more than t5f's plain intp copy.
- Building Tx is cheap (~0.653 ms per step for all sites), and error is better than t5f (3.0e-7).
- tm2 gives the best memory seen on this line (21.48 MB total, 3.59x below i8sd, 1.10x below t5f), but at 2.38x step that is not worth it. Keep `t5f` as the t5sx kernel. In pure numpy the take-based t5sx line now looks closed for speed: every variant tried (LUT width, two-stage, byte pairs, activation LUT) lands at 1.77-2.6x i8sd.

## Pair files this wave

No quant pair reports reached this run, so there are no pair files to link. The latest ledger entry seen is JuniorHome `docs/ledger/2026-12-12_0505.md`.

## Next question

The numpy take line is closed for B 1 decode, and the sign-bitplane expand (12-10 02:42) and the B 8-48 sweep (12-10 18:48) are done. Test prefill instead, where one t5sx expand is shared by many tokens: one bitnetd layer, prompt chunks of B 128, 256 and 512 tokens, t5f expand-per-tile vs i8sd persy, 8 workers. Target: t5sx prefill step <= 1.1x i8sd at total peak >= 3.0x below it, max rel err <= 1e-6.

close: 311770bfe949b769
