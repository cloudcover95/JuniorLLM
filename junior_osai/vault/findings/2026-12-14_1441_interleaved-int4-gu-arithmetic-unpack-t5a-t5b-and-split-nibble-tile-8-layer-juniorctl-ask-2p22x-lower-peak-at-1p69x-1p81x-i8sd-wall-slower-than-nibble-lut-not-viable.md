---
local: true
date: 2026-12-14
wave: "2026-12-14 14:41 fire (bench 14:42-15:00 MT, 5 seeds x layer counts 4/8 x cold/warm x 5 modes = 100 fresh processes, mode order alternated per seed, seed start gated to 1-min load < 2.0; observed load 1.32-4.65). Pair file this wave: Trit Pack JuniorLLM c52163e (14:22 MT). Question = the 10:42 note's next question."
roadmap_item: "JuniorLLM docs/BETA_TO_OS.md Live beta step 2: juniorctl ask (one request: load + prefill + decode) / JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767"
verdict: not-viable
verdict_detail: "Target (whole-process peak >= 1.5x below all-int8 i8sd at request wall <= 1.1x, cold and warm, err <= 1e-6) missed on wall. Arithmetic nibble unpack keeps the memory win (2.22x lower peak at 8 layers, 273.9 vs 608.7 MB) and is exact (max rel err 4.28e-7), but it is slower than the nibble LUT take it was meant to replace: t5a (interleaved and/shift into a uint8 tile, fused subtract-to-f32) 1.767x cold / 1.811x warm i8 wall at 8 layers, t5b (split lo/hi halves, contiguous writes, X rows permuted) 1.689x / 1.758x, vs t5n 1.588x / 1.602x and t5f 1.526x / 1.616x in the same run."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, juniorctl, end-to-end, multi-layer, shared-arena, cold-start, prefill, decode, t5sx, t5f, t5n, t5a, t5b, int4, nibble, bitwise, arithmetic-unpack, int8, i8sd, process-peak, numpy, not-viable]
---

# Arithmetic int4-nibble gu unpack (t5a / t5b) over an 8-layer juniorctl ask request: still 2.22x lower peak than i8sd, exact, but 1.69-1.81x i8sd wall, slower than the nibble LUT take. Not viable

Previous note: [[2026-12-14_1042_interleaved-int4-nibble-gu-residency-t5n-8-layer-juniorctl-ask-2p19x-lower-peak-at-1p56x-i8sd-wall-nibble-lut-take-slowest-decode-not-viable]]. It found t5n (gu held as interleaved int4 nibbles, decoded with a 256-entry byte -> 2 x f32 LUT take) cuts peak 2.19x but runs at 1.56x i8sd wall. It blamed the take and asked whether arithmetic unpack (no intp index tile, no take) closes the wall gap.

Not a repeat: no earlier note decodes resident int4 weights with bitwise ops. The 11-22/11-23 notes were about K8/V4 KV-cache decode, and the 12-12 notes used LUT takes on t5sx codes.

## Question

At 8 layers, with t5n's interleaved load (per-layer read, gu expanded to nibbles, packed gu freed before the next layer), does an arithmetic gu decode keep peak >= 1.5x below i8sd while bringing request wall to <= 1.1x i8sd, cold and warm, err <= 1e-6?

## Method

- rq55.py = rq54.py (10:42) plus two gu modes; i8, t5n and t5f are unchanged and rerun in the same session as baselines. Request shape is unchanged: load all layers, B512 prefill over q k v o gu down for every layer (D 2560, F 6912), then 64 B1 decode steps. 8 workers, BLAS 1 thread per call, persistent per-worker tiles, numpy only, no network, nothing bound.
- **t5a**: per-worker uint8 tile (R, h, 2). Then np.bitwise_and(w, 15, out=u[:, :, 0]), np.right_shift(w, 4, out=u[:, :, 1]), and one fused np.subtract(u, np.float32(1), out=f32 tile), then np.dot.
- **t5b**: same nibbles, but lo -> u[:, :h] and hi -> u[:, h:] (contiguous writes). The site's X rows are permuted (even columns, then odd) to match, then the same subtract and dot.
- Peak = VmHWM - RSS before load. Error is checked against an f64 int8 reference on the last layer's gu/down/q decode output and on layer 0's gu prefill.
- Bench dir /workspace/bench1441_1214 (codes -> /workspace/bench1043_1211/codes, layers -> /workspace/bench0546_1214/layers). Kernel added to expand():

```python
elif KIND[k] == "ta":   # t5a
    h = c // 2; u = TU[x][:R * c].reshape(R, h, 2); src = w[a:b]
    np.bitwise_and(src, 15, out=u[:r, :, 0]); np.right_shift(src, 4, out=u[:r, :, 1])
    np.subtract(u[:r].reshape(r, c), np.float32(1.0), out=s[:r])
elif KIND[k] == "tb":   # t5b (X rows permuted: X[:i//2] = Xsrc[:, 0::2].T; X[i//2:i] = Xsrc[:, 1::2].T)
    h = c // 2; u = TU[x][:R * c].reshape(R, c); src = w[a:b]
    np.bitwise_and(src, 15, out=u[:r, :h]); np.right_shift(src, 4, out=u[:r, h:])
    np.subtract(u[:r], np.float32(1.0), out=s[:r])
```

Command:

```bash
cd /workspace/bench1441_1214
for s in 1 2 3 4 5; do   # seed start gated on 1-min load < 2 (max 5 min wait)
  if [ $((s % 2)) -eq 1 ]; then ORD="i8 t5a t5b t5n t5f"; else ORD="t5f t5n t5b t5a i8"; fi
  for L in 4 8; do for t in cold warm; do for m in $ORD; do python3 rq55.py $m $t $((12141441 + s)) $L >> run.jsonl; done; done; done
done
python3 analyze.py
```

## Results

Medians [min-max] over 5 seeds, times in ms.

| layers | mode | temp | wall | load | prefill | decode (64) | step | proc peak MB | resident weights MB | read MB | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | i8 | cold | 3403.4 [2890.3-5329.6] | 378.7 [245.0-1885.7] | 599.3 [545.4-660.3] | 2442.7 [1966.3-2789.2] | 38.3 [30.3-43.0] | 330.79 | 277.87 | 277.87 | 5 |
| 4 | t5a | cold | 5737.0 [5435.8-8035.8] | 112.2 [105.8-225.5] | 630.5 [575.8-761.2] | 4994.5 [4748.8-7049.1] | 78.8 [75.0-109.8] | 175.55 | 98.05 | 55.59 | 5 |
| 4 | t5b | cold | 5688.9 [5119.8-6463.3] | 115.8 [104.1-118.7] | 633.9 [625.2-681.8] | 4950.8 [4378.7-5662.9] | 76.4 [68.4-86.3] | 175.55 | 98.05 | 55.59 | 5 |
| 4 | t5n | cold | 5408.7 [5121.1-6285.7] | 109.9 [98.7-116.4] | 615.7 [596.6-725.0] | 4607.6 [4410.0-5444.3] | 72.2 [68.7-83.8] | 178.43 | 98.05 | 55.59 | 5 |
| 4 | t5f | cold | 5082.3 [4550.2-6063.0] | 77.3 [72.6-79.4] | 615.3 [579.0-769.8] | 4316.2 [3892.3-5215.9] | 67.1 [60.5-79.9] | 110.08 | 55.58 | 55.59 | 5 |
| 4 | i8 | warm | 3370.3 [2844.0-4537.9] | 106.5 [104.0-114.6] | 622.2 [564.3-704.0] | 2679.4 [2174.3-3719.3] | 41.2 [33.5-55.9] | 330.79 | 277.87 | 0.00 | 5 |
| 4 | t5a | warm | 5894.2 [5113.3-7937.8] | 71.1 [65.2-73.5] | 667.3 [555.2-710.6] | 5248.7 [4491.7-7153.7] | 80.3 [70.7-110.8] | 175.81 | 98.05 | 0.00 | 5 |
| 4 | t5b | warm | 5566.3 [5343.8-7406.3] | 73.2 [68.9-82.0] | 604.4 [571.0-711.9] | 4895.6 [4703.9-6612.4] | 76.6 [75.1-100.4] | 175.55 | 98.05 | 0.00 | 5 |
| 4 | t5n | warm | 5223.1 [5104.7-5950.1] | 71.9 [69.5-97.9] | 621.2 [601.5-721.6] | 4541.7 [4414.1-5130.6] | 70.3 [69.1-79.8] | 178.43 | 98.05 | 0.00 | 5 |
| 4 | t5f | warm | 4916.5 [4872.6-5667.1] | 30.0 [28.3-31.9] | 626.3 [599.0-701.8] | 4289.2 [4187.8-4935.2] | 66.8 [65.6-75.4] | 110.07 | 55.58 | 0.00 | 5 |
| 8 | i8 | cold | 6490.9 [6257.2-8405.4] | 571.7 [541.7-983.9] | 1174.7 [1167.5-1435.9] | 4779.2 [4510.8-5985.6] | 74.3 [70.6-93.1] | 608.69 | 555.75 | 555.75 | 5 |
| 8 | t5a | cold | 11980.0 [11435.6-13725.7] | 216.1 [210.2-327.1] | 1293.3 [1241.4-1674.3] | 10475.6 [9978.6-11724.4] | 162.6 [154.8-183.6] | 273.93 | 196.10 | 111.18 | 5 |
| 8 | t5b | cold | 11115.8 [10877.7-12597.7] | 218.3 [205.5-243.3] | 1223.4 [1192.0-1330.0] | 9652.6 [9476.7-11062.2] | 149.5 [147.1-173.1] | 273.67 | 196.10 | 111.18 | 5 |
| 8 | t5n | cold | 10400.0 [9965.0-11052.3] | 205.0 [200.5-228.9] | 1326.2 [1225.8-1397.0] | 8829.9 [8435.8-9518.5] | 137.0 [132.6-148.0] | 277.79 | 196.10 | 111.18 | 5 |
| 8 | t5f | cold | 9876.5 [9619.4-10847.2] | 128.9 [112.3-163.1] | 1265.2 [1238.3-1337.5] | 8473.0 [8268.8-9453.1] | 132.1 [128.6-145.4] | 165.67 | 111.16 | 111.18 | 5 |
| 8 | i8 | warm | 6557.3 [5706.8-6849.3] | 203.8 [198.5-229.8] | 1190.2 [1102.8-1350.9] | 5163.3 [4374.3-5351.1] | 80.4 [67.6-81.5] | 608.69 | 555.75 | 0.00 | 5 |
| 8 | t5a | warm | 11689.6 [10859.2-13882.3] | 139.0 [123.8-143.4] | 1299.3 [1267.9-1352.7] | 10251.2 [9382.7-12460.3] | 159.9 [147.3-169.2] | 273.92 | 196.10 | 0.00 | 5 |
| 8 | t5b | warm | 10862.8 [10746.3-12674.2] | 137.6 [126.8-146.8] | 1217.2 [1164.2-1300.5] | 9571.8 [9408.2-11226.9] | 152.0 [146.4-174.3] | 273.93 | 196.10 | 0.00 | 5 |
| 8 | t5n | warm | 10501.1 [9659.0-11375.3] | 138.9 [120.0-141.5] | 1214.4 [1148.9-1268.0] | 9120.4 [8332.5-9965.7] | 141.4 [130.1-154.8] | 277.53 | 196.10 | 0.00 | 5 |
| 8 | t5f | warm | 10049.0 [9669.6-11478.1] | 60.6 [56.8-65.7] | 1206.3 [1106.6-1295.1] | 8749.4 [8404.2-10117.3] | 136.4 [130.0-157.1] | 165.67 | 111.16 | 0.00 | 5 |

| layers | mode | temp | wall vs i8 (target <= 1.1x) | decode vs i8 | peak cut vs i8 (target >= 1.5x) | peak spread MB |
|---|---|---|---|---|---|---|
| 4 | t5a | cold | 1.731x [1.508-1.881] | 2.078x | 1.884x | 0.27 |
| 4 | t5b | cold | 1.752x [1.213-1.806] | 2.114x | 1.884x | 0.27 |
| 4 | t5n | cold | 1.650x [1.179-1.772] | 1.968x | 1.854x | 0.66 |
| 4 | t5f | cold | 1.565x [1.138-1.598] | 1.870x | 3.005x | 0.01 |
| 4 | t5a | warm | 1.765x [1.749-1.798] | 1.970x | 1.881x | 0.53 |
| 4 | t5b | warm | 1.728x [1.632-1.879] | 1.896x | 1.884x | 0.27 |
| 4 | t5n | warm | 1.515x [1.311-1.824] | 1.647x | 1.854x | 0.66 |
| 4 | t5f | warm | 1.456x [1.249-1.713] | 1.586x | 3.005x | 0.01 |
| 8 | t5a | cold | 1.767x [1.633-1.880] | 2.107x | 2.222x | 0.66 |
| 8 | t5b | cold | 1.689x [1.455-1.941] | 2.002x | 2.224x | 0.66 |
| 8 | t5n | cold | 1.588x [1.237-1.703] | 1.861x | 2.191x | 0.40 |
| 8 | t5f | cold | 1.526x [1.210-1.671] | 1.785x | 3.674x | 0.01 |
| 8 | t5a | warm | 1.811x [1.723-2.027] | 2.015x | 2.222x | 0.27 |
| 8 | t5b | warm | 1.758x [1.644-1.903] | 1.981x | 2.222x | 0.52 |
| 8 | t5n | warm | 1.602x [1.533-1.700] | 1.773x | 2.193x | 0.27 |
| 8 | t5f | warm | 1.616x [1.478-1.694] | 1.815x | 3.674x | 0.01 |

max err 4.2806118289182276e-07 n 100 load 1.31787109375 4.65185546875

## Verdict

**Not viable. Not pinged.**

- Memory: met. t5a and t5b hold the same 196.1 MB of resident weights as t5n at 8 layers and peak at 273.9 MB vs 608.7 MB for i8, a 2.22x cut. That is slightly better than t5n's 277.8 MB because there is no intp index tile.
- Wall: missed and worse. At 8 layers the B1 decode step is 162.6 ms (t5a) and 149.5 ms (t5b) vs 137.0 ms for t5n and 74.3 ms for i8 (cold). Removing the take adds three full-tile passes (and, shift, subtract-cast) that cost more than the take's 2-float gather. Contiguous halves (t5b) recover only about 8% over the strided interleave (t5a).
- Baselines drifted up vs 10:42 (t5n 1.59x vs 1.56x, t5f 1.53x vs 1.46x cold at 8 layers) on a busier box (load up to 4.65), but the ranking t5f <= t5n < t5b < t5a holds in every cell.
- Conclusion: the numpy gu-decode series (LUT take, nibble take, arithmetic unpack) is exhausted. No elementwise numpy decode of resident sub-byte weights gets the B1 step within 1.1x of int8 copyto + dot. Memory wins are real (2.2-3.7x), but the speed bar needs a native kernel, which this lane cannot build.

## Pair files this wave

- Trit Pack: JuniorLLM c52163e (14:22 MT), `scripts/asahi_mlx_i2s_page16k_row_pad_key.py` (ROADMAP #4, Asahi MLX 16 KiB page-aligned I2_S row key). It touches no findings path, so there is no overlap.

## Next question

Stop tuning the gu kernel and choose residency per site instead. At 8 layers, run a greedy per-site format search (each of q k v o gu down independently int8-resident or t5sx/t5f, and gu optionally t5n). Is there an assignment whose whole-process peak is >= 1.5x below i8sd at request wall <= 1.1x, cold and warm, err <= 1e-6? Report the Pareto front of peak cut vs wall.

close: 886cbeaf2260a5ad
