---
local: true
date: 2026-12-04
wave: "2026-12-04 02:45 fire (ran ~02:46-03:00 MT; no pair reports or Quant Chief item were passed to this run; quant builders idle; question taken from the 1841 next question)"
roadmap_item: "JuniorHome docs/ROADMAP.md i2sd userspace 127.0.0.1:8767 / JuniorLLM docs/BETA_TO_OS.md Live beta: juniorctl ask (prefill)"
verdict: "viable (on memory only vs int8; prefill speed target missed). t5px chunked prefill (expand R full c5 rows to f32 +-1/0 once per tile, one sgemm over all C tokens, no K blocking), B 1, head-major K8V4: prefill linear 1.258x / 1.183x of matched int8 at C 64 (893,440 / 1,769,472 B per worker) and 1.320x / 1.183x at C 128 (target <=1.1x missed); 0.86x / 0.78x (C 64) and 0.92x / 0.80x (C 128) of the t5sd 56x512 tile prefill; peak total 26.65 MB = 3.351x below int8+K8V4 at C 64 / 893k (target >=3.3x met there only; 2.65x at 1.77 MB arena, 3.05x / 2.48x at C 128); min cos 0.9999636, repeats bit-identical."
tags: [osai, vault, findings, ternary, i2sd, bitnetd, chunked-prefill, prefill, base3, five-trit-per-byte, t5px, t5sx, expand-sgemm, k8v4, head-major, tracemalloc, peak-memory, int8-control, matched-baseline, numpy, viable-memory, targets-missed]
---

# t5px chunked prefill: expanding full c5 rows once per tile and doing one sgemm over the chunk is 14-22% faster than the t5sd tile prefill, but still 1.18-1.32x of int8 prefill linear time. Viable on memory only (3.35x at the 893 KB arena)

Previous note: [[2026-12-03_1841_t5sx-vs-int8-lockstep-b4-b8-b16-dw8-7p15mb-arena-k8v4-per-token-dec-lin-1p59x-1p68x-1p48x-int8-levels-off-peak-3p30x-2p92x-2p41x-kv-dominates-retire-lockstep-viable-on-memory-only]]. It retired the lockstep decode series (t5sx per-token decode levels off at ~1.5-1.7x of int8) and named this note as its next question.

Not a repeat: no earlier note ran a full-row (no group/K blocking) c5 expand prefill, and no earlier note reported prefill linear time separately or ran C 128 with t5 weights.

## Question

One full bitnetd layer, B 1, 1024-token chunked prefill at C 64 and C 128, then 256 decode steps (t5sx decode, DW 8), head-major K8V4, f64 reference.
- Does t5px prefill (per round-robin tile of R = arena // (groups x 20) rows: copyto(c5 -> intp aliased in the back of the f32 rows), take(LUT5F) -> (R, 5 x groups) f32 ONCE, then X (C, i) @ rows[:, :i].T) reach <=1.1x of matched int8 prefill (int8 -> f32 64-row tile + same sgemm)?
- Is peak total still >=3.3x below int8 + K8V4? Min cos >=0.999?

## Method

- Code: rq20.py = patch20.py applied to bench1841_1203/rq19.py (sha256 prefix 5d30a6ffcdbc6f72); rq20.py sha256 prefix 39dcb2dfc06ec015. New fmt "t5px": lin_pf_x / linz_pf_x (fused gate/up per row tile: expand gate rows, sgemm, expand up rows into the same arena, sgemm, silu_mul), prefill arenas W 8 x dbytes, freed before decode (phase split); decode runs the unchanged t5sx path. Request results now also report pf_lin / pf_att (prefill linear / attention time). Everything else byte-identical.
- Arenas: 893,440 B/worker -> R 87 rows at 2560-wide inputs, 32 rows at down (6915 padded cols); 1,769,472 B/worker (= the int8 control's 64 x 6912 f32 tile) -> R 172 / 63. Baselines: i8sd (int8 control, 64-row tiles, 1,769,472 B f32 arena per thread) and t5sx with the t5sd 56-row x 512-group tile prefill (573,440 B/worker).
- 3 runs (XSEED 1/2/3) x ROUNDS 3, round-robin config order; table = median across runs of each run's median, [min-max] across runs; ratios matched within each run. Peak via tracemalloc (weights + transient peak). Box load average 2.4-5.9 (shared box).
- python3 + numpy only, OPENBLAS_NUM_THREADS=1, no network, nothing bound, no installs, no downloads.

Command (in /workspace/bench0245_1204):

```
python3 patch20.py rq20.py
for s in 1 2 3; do CFG="$(cat cfg.txt)" OPENBLAS_NUM_THREADS=1 ROUNDS=3 XSEED=$s python3 rq20.py run$s.json > run$s.txt 2> run$s.err; done
python3 agg.py > agg.txt
```

cfg.txt:

```
{"i8sd_kv84hs_p64_d1024_C64": ("i8sd", 64, 0, 0), "t5sx_kv84hs_p64_d1024_pf56x512_a893k_w8_C64_B1": ("t5sx", 64, 56, 512, 893440, 8, 1, "dot"), "t5px_kv84hs_p64_d1024_a893k_w8_C64_B1": ("t5px", 64, 56, 512, 893440, 8, 1, "dot"), "t5px_kv84hs_p64_d1024_a1769k_w8_C64_B1": ("t5px", 64, 56, 512, 1769472, 8, 1, "dot"), "i8sd_kv84hs_p64_d1024_C128": ("i8sd", 128, 0, 0), "t5sx_kv84hs_p64_d1024_pf56x512_a893k_w8_C128_B1": ("t5sx", 128, 56, 512, 893440, 8, 1, "dot"), "t5px_kv84hs_p64_d1024_a893k_w8_C128_B1": ("t5px", 128, 56, 512, 893440, 8, 1, "dot"), "t5px_kv84hs_p64_d1024_a1769k_w8_C128_B1": ("t5px", 128, 56, 512, 1769472, 8, 1, "dot")}
```

Core of the new kernel (patch20.py):

```
def lin_pf_x(fmt, m, X, acc=None):   # t5px prefill: expand R full rows once, one sgemm over all C tokens
    n, i = X.shape; o = m["o"]; n5 = -(-i // 5); c5 = m["c5"]; g = m["g"]; Y = np.empty((n, o), np.float32) if acc is None else acc; R = LEAN["dbytes"] // (n5 * 20)
    def f(a, b, w):
        r = b - a; ib, s3 = x5v(w, r, n5); np.copyto(ib, c5[a:b]); np.take(LUT5F, ib, axis=0, out=s3, mode="clip")
        part = X @ s3.reshape(r, n5 * 5)[:, :i].T; part *= g[a:b]
        if acc is None: Y[:, a:b] = part
        else: Y[:, a:b] += part
    run_w2(f, o, R); return Y
```

## Results

| config | C | prefill arena B/worker | weights MB | peak total MB | pk_pf / pk_dc MB | peak x int8+K8V4 | prefill ms med [lo-hi] | prefill x int8 | prefill lin ms med [lo-hi] | prefill lin x int8 [lo-hi] | prefill lin x t5sd-tile | request x int8 | min cos | max rel | identical |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i8sd_kv84hs_p64_d1024_C64 | 64 | 1,769,472 | 69.56 | 89.28 | 19.72 / 16.67 | 1.000x | 409.8 [349.5-435.5] | 1.000x | 321.0 [276.4-354.2] | 1.000x [1.000-1.000] | - | 1.000x | 0.9999636 | 0.0819 | True |
| t5sx_kv84hs_p64_d1024_pf56x512_a893k_w8_C64_B1 | 64 | 573,440 | 13.99 | 24.12 | 10.13 / 9.66 | 3.702x | 510.6 [507.7-539.9] | 1.246x | 432.0 [431.2-459.0] | 1.346x [1.296-1.560] | - | 1.541x | 0.9999636 | 0.0819 | True |
| t5px_kv84hs_p64_d1024_a893k_w8_C64_B1 | 64 | 893,440 | 13.99 | 26.65 | 12.66 / 9.66 | 3.351x | 474.5 [447.6-484.0] | 1.181x | 393.3 [371.1-403.7] | 1.258x [1.110-1.343] | 0.861x | 1.455x | 0.9999636 | 0.0819 | True |
| t5px_kv84hs_p64_d1024_a1769k_w8_C64_B1 | 64 | 1,769,472 | 13.99 | 33.74 | 19.75 / 16.67 | 2.646x | 435.8 [403.8-474.4] | 1.155x | 355.8 [327.0-395.2] | 1.183x [1.005-1.231] | 0.775x | 1.437x | 0.9999636 | 0.0819 | True |
| i8sd_kv84hs_p64_d1024_C128 | 128 | 1,769,472 | 69.56 | 93.20 | 23.64 / 16.67 | 1.000x | 259.8 [259.5-268.9] | 1.000x | 210.9 [209.9-219.6] | 1.000x [1.000-1.000] | - | 1.000x | 0.9999636 | 0.0819 | True |
| t5sx_kv84hs_p64_d1024_pf56x512_a893k_w8_C128_B1 | 128 | 573,440 | 13.99 | 27.95 | 13.95 / 9.66 | 3.335x | 367.9 [329.0-370.1] | 1.377x | 315.7 [281.3-322.3] | 1.468x [1.334-1.504] | - | 1.604x | 0.9999636 | 0.0819 | True |
| t5px_kv84hs_p64_d1024_a893k_w8_C128_B1 | 128 | 893,440 | 13.99 | 30.54 | 16.55 / 9.66 | 3.052x | 337.1 [306.9-363.2] | 1.254x | 289.9 [259.6-310.2] | 1.320x [1.231-1.478] | 0.923x | 1.606x | 0.9999636 | 0.0819 | True |
| t5px_kv84hs_p64_d1024_a1769k_w8_C128_B1 | 128 | 1,769,472 | 13.99 | 37.64 | 23.65 / 16.67 | 2.476x | 298.1 [294.2-302.7] | 1.147x | 249.6 [245.4-251.1] | 1.183x [1.117-1.196] | 0.795x | 1.590x | 0.9999636 | 0.0819 | True |

load0/load1 per run: [(2.41, 5.55), (5.0, 5.88), (5.43, 5.22)] numpy 2.5.4 cpus 8

## Verdict

**Viable on memory only; not worth it on prefill speed.** Weights stay 13.99 vs 69.56 MB (4.97x). With the 893 KB arena t5px keeps peak at 26.65 MB (3.35x below int8 + K8V4 at C 64), and its prefill linear time is 1.26x of int8 (C 64) / 1.32x (C 128), a real 14% / 8% gain over the t5sd tile prefill (0.86x / 0.92x of it). Giving it the int8 control's arena (1.77 MB/worker) brings prefill linear to 1.18x of int8 at both C, 20-22% faster than the t5sd tile, but peak falls to 2.65x / 2.48x because the eight prefill arenas then match int8's. The remaining gap is the take(LUT5F) expand: 5 f32 writes per code byte vs int8's one widening copy per weight, a fixed cost per weight row that does not amortize over more tokens (C 128 widens the gap at the small arena). Min cos 0.9999636, bit-identical repeats, same error as int8.

Targets: prefill <=1.1x int8: missed (best 1.147x total prefill / 1.183x linear). Peak >=3.3x: met at C 64 / 893k only. Min cos >=0.999: met.

Side result: C 128 prefill is ~1.4-1.6x faster than C 64 for every format (int8 410 -> 260 ms; t5px 893k 475 -> 337 ms, which is already below int8 at C 64), at +3.9 MB peak for t5px.

## Pair files this wave

None. No Trit Pack / Handshake pair reports or Quant Chief item reached this run; builders idle.

## Next question

Fused expand-free prefill for t5: split each c5 tile into +1 and -1 bit-masks once per tile (uint8 -> two f32 0/1 planes, or one int8 +-1/0 plane fed to a single int8->f32 copy like the control) and test whether a 2-plane or int8-plane intermediate gets t5 prefill linear to <=1.1x of int8 at C 128 with the 893 KB arena, keeping peak >=3.0x below int8 + K8V4 and min cos >=0.999.

close: 51aa9ea10d890afc
