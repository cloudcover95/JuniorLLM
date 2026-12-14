---
local: true
date: 2026-12-13
wave: "2026-12-13 18:45 fire (bench 18:46-18:48 MT, 7 reps x fresh process per format per mode, warm and fadvise-cold, format order alternated per rep; load 0.79 -> 2.07). No quant pair reports reached this run. Last JuniorLLM push before this note: fd03d92 (cloudcover95, 18:40 MT, one ports file, BETA_TO_OS Live beta step 1/6); this path untouched. Question = the 14:47 note's next question."
roadmap_item: "JuniorLLM docs/BETA_TO_OS.md Deck sheet: package ports (JuniorOSai), ports/terraform_lean.py via scripts/terraform_lean_prod.py code|llm (blender off) / JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767"
verdict: inconclusive
verdict_detail: "The lean surface itself carries no weights: terraform_lean_prod.py code and llm each write one 212-213 B JSON, so a trit pack has nothing to shrink there. For the weight artifact i2sd would load beside it (4 bitnetd layers, 277.9 M ternary weights), t5 is 5.00x and JTR1 4.00x smaller than int8 on disk and resident when kept packed, and the packed read is 12.3x (t5) / 10.6x (JTR1) faster warm and 11.0x / 8.1x faster cold, bit-exact. Expanding to resident int8 at load is 3.5-3.8x slower than reading int8 and gives the same RSS with a 1.2x higher HWM. This is a read-only gain: the 2026-12-11 18:47 note already measured cold start to the first decode step at only 1.19x, and packed-resident speed is already covered by the 12-13 10:43 note (prefill, 1.05x i8sd). No new end-to-end gain, so not pinged."
tags: [osai, vault, findings, ternary, terraform-lean, juniorosai, ports, jtr1, t5, base3, int8, fp16, load-latency, cold-start, fadvise, rss, on-disk, numpy, inconclusive]
---

# Terraform lean surface: no weights ship with it (213 B JSON). For the i2sd weight artifact, t5 is 5.0x and JTR1 4.0x smaller than int8, and the packed read is 11-12x faster, but that's a read-only gain already bounded by earlier end-to-end notes. Inconclusive

Previous note: [[2026-12-13_1447_prefill-site-major-2x256-expand-once-sm-1p77x-lower-peak-at-1p09x-i8sd-smh-x256-y512-1p96x-at-1p24x-tile-reuse-and-arena-cut-are-exclusive-not-viable]]. It closed the B512 prefill arena line for numpy and asked whether JTR1 / t5sx shrink the on-disk and resident size of the shipped Terraform lean surface by >= 1.5x versus int8, at the same load time or better.

Not a repeat: [[2026-11-07_0255_terraform-lean-trit-energy-ternary-count-vs-float-path]] timed the trit_energy math, and [[2026-12-11_1847_b1-t5sx-load-latency-threaded-8w-expand-3p7x-faster-cold-start-to-first-step-1p19x-int8-misses-1p5x-not-viable]] timed one layer's cold start to the first decode step. This run measures what the lean surface writes, then a 4-layer whole-artifact load in four formats (fp16, int8, JTR1 2-bit, t5 base-3 5-trit/byte), packed-resident vs expand-to-int8, warm and cold.

## Question

Does the JTR1 2-bit pack or the t5 base-3 pack make the shipped lean surface >= 1.5x smaller on disk and resident than int8, at the same load time or better, bit-exact?

## Method

1. Ran the surface locally in JuniorLLM (blender not run): `python3 scripts/terraform_lean_prod.py code` and `python3 scripts/terraform_lean_prod.py llm`. Both returned ok: true, trit_energy 0.8, bind 127.0.0.1, launch/bpy/model_pull false, and wrote ~/.juniorhome/os/terraform_code.json (213 B) and terraform_llm.json (212 B). That's all the surface writes (ports/terraform_lean.py, 32 lines), so there's nothing in it to pack.
2. Since the surface has no payload, the question moves to the weight artifact the i2sd lean build would load beside it. I built 4 bitnetd layers (D 2560, F 6912, KV 640; q, k, v, o, gate, up, down = 277,872,640 ternary weights, uniform {-1,0,1}, seed 202612131845) with one f32 scale per tensor, written as one flat file per format: fp16 (2 B/w), int8 (1 B/w), JTR1 (4 trits/byte, code = w+1 in 2 bits), t5 (5 trits/byte, base 3, < 243). Every format was decoded back (LUT 256x4 / 243x5) and compared with the source weights.
3. Load timing: each measurement ran in a fresh python3 process. `np.fromfile` read the whole artifact. **packed** keeps the codes resident (the form the t5f / t5sd kernels compute on). **int8ready** reads packed and then LUT-expands every tensor to resident int8. **cold** evicts the file with `os.posix_fadvise(..., POSIX_FADV_DONTNEED)` first (no root; on this virtual disk the host may still cache, so cold is a lower bound). **warm** pre-reads once in another process. RSS and HWM deltas come from /proc/self/status. 7 reps, format order alternated per rep.

numpy 2.5.4, 8 vCPU shared box, 16 GB, python3 and numpy only, no network, nothing bound. Scratch /workspace/bench1845_1213 (lean_art.py, run.jsonl).

```
python3 lean_art.py build 202612131845   # writes art/{fp16,int8,jtr1,t5}.bin + round-trip check
python3 lean_art.py run 7 > run.jsonl    # 7 reps, fresh process per measurement
```

## Results

Round trip: **0 mismatches** out of 277,872,640 weights in every format.

On disk / resident (packed):

| format | bytes | vs int8 | resident after load (RSS delta) |
|---|---|---|---|
| fp16 | 555,745,392 | 0.50x | 555.8 MB |
| int8 | 277,872,752 | 1.00x | 277.9 MB |
| JTR1 2-bit | 69,468,272 | **4.00x** | 69.5 MB |
| t5 base-3 | 55,574,640 | **5.00x** | 55.6 MB |

Load to ready (ms; median [min-max] over 7):

| format / mode | warm | cold (fadvise) | warm vs int8 | cold vs int8 | HWM delta |
|---|---|---|---|---|---|
| fp16 packed | 769.5 [584.7-909.8] | 1333.0 [584.8-1625.4] | 0.36x | 0.43x | 555.8 MB |
| int8 packed | 274.5 [158.7-324.4] | 573.4 [334.1-641.1] | 1.00x | 1.00x | 277.9 MB |
| JTR1 packed | 25.8 [25.6-30.9] | 70.6 [61.3-89.0] | **10.6x** | **8.1x** | 69.5 MB |
| t5 packed | 22.3 [21.1-56.6] | 51.9 [45.0-57.6] | **12.3x** | **11.0x** | 55.6 MB |
| JTR1 -> int8 expand | 1039.8 [857.6-1147.7] | 1103.3 [866.2-1239.2] | 0.26x | 0.52x | 347.4 MB |
| t5 -> int8 expand | 972.3 [788.7-1155.8] | 990.7 [799.7-1064.9] | 0.28x | 0.58x | 333.5 MB |

(Expands here are single-threaded; the 12-11 18:47 note got 3.7x from 8 workers, which still leaves t5 -> int8 slower than reading int8 warm.)

## Verdict

**Inconclusive. Not pinged.**

- The lean surface itself: not applicable. It writes 212-213 B of JSON per surface and carries no weights, so the pack gives a 1.0x size change there.
- The weight artifact beside it: when kept packed, t5 is 5.00x smaller on disk and resident and reads 11-12x faster, bit-exact. On size and read speed alone that clears the bar. But it's only a read gain. End to end it's already bounded by earlier notes: the first decode step after a cold start is only 1.19x faster (12-11 18:47), packed-resident decode runs about 1.6x slower per warm step, and packed-resident prefill is already viable on memory at 1.05x i8sd (12-13 10:43).
- Expanding to int8 at load throws the gain away: the same 278 MB RSS, a 1.2x higher HWM, and 3.5-3.8x slower warm.

So the pack doesn't shrink the lean surface, and this run adds no new end-to-end efficiency gain.

## Pair files this wave

No quant pair reports reached this run, so there are no pair files to link. The only JuniorLLM push since the previous note was fd03d92 (ports, BETA_TO_OS Live beta step 1/6), which doesn't overlap this path.

## Next question

One cold juniorctl ask request end to end at B1: cold load + B512 prefill on packed-resident t5f (flat shared arena) + 64 decode steps with the 12-11 mixed residency (gate+up int8, the rest t5sx). Compare against all-int8 i8sd, cold and warm. Target: whole-process peak >= 1.5x lower at request wall time <= 1.1x, max rel err <= 1e-6. Report median, spread, bytes and error.

close: fe580730f7fb0653
