---
local: true
date: 2026-12-11
wave: "2026-12-11 02:45 fire (bench 02:48-02:51 MT, 5 seeds, each seed start load-gated to 1-min load avg < 1.0). No pair reports or Quant Chief item reached this run; JuniorLLM tip before push b4291e5 (the 12-10 18:48 findings note, 18:58 MT), no newer commit. Question = the 12-10 18:48 note's next question."
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (decode)"
verdict: not-viable
verdict_detail: "Not viable. At B 1 decode with a resident K8V4 cache for ctx 8192, memory-mapped t5sx codes do not cut steady per-process VmRSS versus resident t5sx: after the decode steps, resident/warm = 0.999x and resident/cold = 1.005x, because every code page is touched and stays mapped (code-mapping Rss 13.25 MB). Before the first touch the mmap is 1.40x lower (32.9 vs 46.2 MB), under the 1.5x bar. Dropping each chunk with MADV_DONTNEED lowers steady VmRSS to 60.74 MB from 73.30 MB (1.21x) but makes decode-linear 2.10x slower. Warm mmap decode-linear is 1.105x resident, at the 1.1x time limit, with no steady RSS gain."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, decode, decode-linear, t5sx, memmap, vmrss, b1, ctx8192, k8v4, madv-dontneed, load-gated, numpy, not-viable]
---

# B 1 decode, ctx 8192: memory-mapped t5sx codes do not cut steady VmRSS versus resident t5sx (0.999x warm, 1.005x cold); MADV_DONTNEED saves 1.21x RSS at 2.10x time. Not viable

Previous note: [[2026-12-10_1848_decode-linear-b-sweep-8-48-t5sx-820k-vs-i8sd-gap-1p40x-b8-to-1p17x-b32-never-1p15x-memory-edge-2p51x-to-1p55x-no-b-meets-both-not-viable]]. It left the decode-linear B sweep (no B met both gates) and asked: at B 1 decode with ctx 8192, does storing t5sx codes memory-mapped (np.memmap of the 13.9 MB code file, page-cache cold vs warm) instead of resident cut the i2sd per-process RSS by >= 1.5x versus resident t5sx, at <= 1.1x decode-linear time? Measure RSS from /proc/self/status (VmRSS) over 5 seeds.

Not a repeat: the October-November memmap notes (for example 2026-10-28_0555 and 2026-11-03_0255) mapped pair-code ask indexes against int8. This run maps the one-layer t5sx decode weights and compares them with the same codes held resident.

## Question

One bitnetd decoder layer (D 2560, F 6912; q, k, v, o, gate+up, down), B 1, 8 workers, t5sx arena 820k, plus a touched resident K8V4 cache of 5,530,000 B (B 1, ctx 8192). Does np.memmap of the 13,895,168 B t5sx codes, page-cache warm or cold, cut steady per-process VmRSS by >= 1.5x versus the same codes read into memory, while decode-linear stays <= 1.1x resident time?

## Method

Standalone micro-bench `rq38.py` (numpy 2.5.4, python3, 8 threads, no network, nothing bound). Each mode runs in its own process. The t5sx kernel is the rq37 kernel: copyto codes to intp, take(LUT5F), dot, per-row gain. Modes:

- resident: `np.fromfile` of each site's codes.
- warm: `np.memmap(..., mode="r")`, file left in the page cache.
- cold: `posix_fadvise(POSIX_FADV_DONTNEED)` on each code file before mapping.
- dontneed: warm memmap, then `madvise(MADV_DONTNEED)` on the whole pages of each arena chunk after that chunk is expanded, so the code pages leave the process.

VmRSS and VmHWM are read from /proc/self/status after import, after weights, after the KV cache, and after the timed steps. Code-mapping Rss is summed from /proc/self/smaps. The error check decodes the codes through int64 and is run only after that RSS snapshot, because it inflates RSS by hundreds of MB. Each mode gets 20 timed steps after 2 warm-up steps. Seeds 1-5. Each seed runs the four modes back to back, and the seed starts only when the 1-min load average is below 1.0.

```
cd /workspace/bench0245_1211
python3 prep.py
for s in 1 2 3 4 5; do n=0; while [ "$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)" -ge 1 ] && [ $n -lt 15 ]; do sleep 20; n=$((n+1)); done; for m in resident warm cold dontneed; do STEPS=20 python3 rq38.py $m $s > run_${m}_$s.json; done; done
```

(The scripts stay local at /workspace/bench0245_1211, under the one-file push rule.)

## Results (median over 5 seeds [seed min-max])

| mode | decode-linear ms | x resident time | first step ms | VmRSS after KV, MB | VmRSS after steps, MB | resident / mode RSS after KV | resident / mode RSS after steps | code-map Rss, MB | max rel err | min cos |
|---|---|---|---|---|---|---|---|---|---|---|
| resident | 10.68 [10.02-13.10] | 1.000x | 38.40 [17.79-48.62] | 46.16 [46.10-46.19] | 73.30 [71.94-74.00] | 1.000x | 1.000x | 0 (anon) | 4.5e-7 | 0.99999999999995 |
| mmap warm | 11.80 [11.18-13.37] | 1.105x [0.854-1.260] | 42.51 [40.64-47.90] | 32.88 [32.78-32.97] | 73.27 [73.09-74.05] | 1.403x [1.400-1.409] | 0.999x [0.983-1.011] | 13.254 | 4.5e-7 | 0.99999999999995 |
| mmap cold | 11.70 [11.34-13.96] | 1.128x [0.866-1.204] | 53.38 [42.11-56.35] | 32.94 [32.83-32.94] | 73.52 [72.11-73.60] | 1.402x [1.400-1.406] | 1.005x [0.978-1.017] | 13.254 | 4.5e-7 | 0.99999999999995 |
| mmap + DONTNEED | 22.39 [21.70-25.31] | 2.096x [1.826-2.165] | 55.47 [33.44-63.67] | 32.88 [32.79-32.93] | 60.74 [59.94-61.98] | 1.404x [1.403-1.406] | 1.212x [1.171-1.233] | 0.395 | 4.5e-7 | 0.99999999999995 |

Weights: t5sx codes 13,895,168 B; the same layer as int8 is 69,468,160 B. KV cache 5,530,000 B, resident in every mode. VmHWM after the steps: resident 74.03 MB, warm 74.39 MB, cold 74.73 MB, dontneed 62.37 MB. Cold shows up only in the first step (53.38 ms vs 42.51 ms warm); later steps fault the same pages back in, and the steady median is within noise of warm. The resident first step is noisy (17.79-48.62 ms), so first-step ratios are not used for the verdict.

## Verdict

**not-viable.** A memory map defers the 13.9 MB of codes until they are read. B 1 decode reads every weight row once per step, so after the first step the mapped pages are resident and charged to VmRSS exactly as the anonymous copy is: steady RSS is 73.3 MB either way (0.999x warm, 1.005x cold). The only RSS gap is before decode starts, 1.40x, which is below 1.5x and disappears once decoding begins. Evicting each chunk after use does release the pages (code-map Rss 0.40 MB) and brings steady RSS to 60.74 MB, but that is only 1.21x, because the KV cache, the worker scratch and the interpreter stay, and the refaults make decode-linear 2.10x slower. Warm mmap is 1.105x resident time, right at the 1.1x limit, and buys no steady memory. Keep resident t5sx for B 1 decode. Memory-mapping the codes is not a per-process RSS win for a kernel that touches every weight each token.

## Pair files this wave

No pair reports or Quant Chief item reached this run. JuniorLLM has no commit after b4291e5 (this lane's 12-10 18:48 note, 18:58 MT), so no Trit Pack, Handshake or LLC path was touched in the last 6 hours. This note touches only junior_osai/vault/findings/.

## Next question

Mapped pages are charged to each process that touches them, so one process cannot save RSS by mapping. At B 1 decode, ctx 8192, do two concurrent i2sd-style processes that both map the same t5sx code file share those pages, so that combined PSS (from /proc/self/smaps) is >= 1.5x lower than two processes with resident copies, at <= 1.1x decode-linear time per process? Compare with combined VmRSS, which counts the shared pages twice.

close: f130d1f097aab6cd
