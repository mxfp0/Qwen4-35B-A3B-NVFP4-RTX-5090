# Changelog

All notable changes to this serving recipe on a single 32 GB RTX 5090 (SM120).
Raw benchmark JSONs and logs live under [validation/](validation); profiling
breakdowns and rejected experiments are documented in
[EXPERIMENTS.md](EXPERIMENTS.md).

## 2026-12-05 — Hybrid checkpoint, Hyperflare v0.6.1, MXFP8 draft head, and 16 streams

Replaced the `RadixArk` checkpoint and initial Hyperflare build with the
`JMNI-Labs` hybrid checkpoint and a pinned Hyperflare `v0.6.1` stack, doubling
concurrent capacity while speeding up prefill, coding-agent decode, and cold
start ([validation/2026-12-05/bench/hyperflare-v2](validation/2026-12-05/bench/hyperflare-v2)).

### Changed

- **Checkpoint:** Switched default target weights to
  `JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid@423a7ab1` (RadixArk ModelOpt NVFP4
  routed experts + calibrated MXFP8 GDN and QSA attention projections +
  calibrated FP8 KV cache scales + lossless FP8 PLE + BF16 shared experts,
  hyperconnections, indexer, vision, and `lm_head`). GPU weight footprint
  dropped from `24.00 GiB` to `23.10 GiB`.
- **Engine (`NVIDIA/hyperflare-inference`):** Upgraded to `v0.6.1` (`f46a9922`,
  bringing 2-way KV codec green contexts, grammar-transition KV preservation,
  and Selene fixes) plus pinned PRs `#732` (single-plane FP8 PLE), `#736` (zero
  reclaimed VMM-aliased snapshot pages), and `#734` (parallel startup disk scan).
- **Recipes & kernels (`local-inference-lab/hyperflare-recipes` & `flashinfer`):**
  Merged PR `#160` (SM120 fused Triton prefill kernels parameterized for Qwen4
  `H=2048, R=256`) and PR `#166` (6-way DFlash2 Triton kernel fusion, active
  draft row pre-slicing `[1:w]`, and multimodal M-RoPE alignment) onto PR `#167`,
  with `flashinfer@3c5c7b1488`. All upstream repos are fetched by immutable
  40-character commit SHA in `Dockerfile`.
- **Draft head precision:** Raised `--draft-head-quantization` from `nvfp4`
  (`83.9%` top-1 match vs BF16 in SM120 microbenchmarks) to `mxfp8` (`96.4%`
  top-1 match, `92.9%` top-16 shortlist overlap), raising coding-agent median
  accept length from `2.64` to `2.91` at unchanged step latency.
- **Concurrency:** Increased default `MAX_CONCURRENCY` from `8` to `16`
  (`107` CUDA graphs, `7,190` kernels). Exporting with `MAX_CONCURRENCY=8`
  remains supported and allocates `544,768` KV tokens (`75` snapshot slots).
- **Scripts:** Updated `serve.sh` and `install.sh` to select the newest
  exported core (`sort | tail -n 1`) when multiple cores exist in the cache.

### Measured gains (vs. previous Hyperflare v1 default)

| Metric | Previous (v1, `C=8`) | Current (`C=16`) |
| --- | ---: | ---: |
| GPU KV pool (+ 28 GiB host cache) | 450,560 (`62` snaps) | **475,136 (`65` snaps)** (`544,768` at `C=8`) |
| Peak concurrent decode (`1,024` tok) | 1,224 tok/s (`C=8`, 174/stream) | **2,143 tok/s (`C=16`, 146/stream)** |
| Prefill (`32K` / `254K`) | 23,516 / 20,621 tok/s (`12.33 s`) | **29,222 / 24,704 tok/s (`10.29 s`)** |
| Coding-agent decode (`8K / 32K / 100K`) | 362 / 346 / 328 (`8.15 ms/step`) | **408 / 404 / 422 (`7.12 ms/step`)** |
| Single-stream decode (prose / code / math) | 268 / 332 / 688 tok/s | **285 / 398 / 670 tok/s** |
| Depth decode (`1K` -> `246K`, thinking off) | 253 -> 211 tok/s | **268 -> 220 tok/s** |
| Needle retrieval (`32K–254K`) | 9/9 (`1.5–12.3 s`) | **9/9 (`1.2–10.4 s`)** |
| Cold start | ~35 s | **~24–29 s** |
| Stress peak VRAM / retries | 32,018 MiB / 0 | **31,994 MiB / 0** |
| GSM8K-200 (`T=0`) / 20-problem holdout | 197/200 (`28.7 s`) / 20/20 | **195/200 (`24.0 s`) / 20/20** (`197–198/200` on earlier runs; same 5 wording cases) |

### Tested and rejected on SM120

- **W4A4 MoE decode (`--no-force-moe-decode-a16`):** 17%–51% slower than W4A16
  across `M=4..64` in direct L2-flushed SM120 microbenchmarks.
- **W8A8 dense activations (`--native-dense-activations`):** 20%–72% slower at
  `M=4..64`, tied at `M=4096`.
- **`--autotune-effort audit`:** Tied or slightly slower than `default`.
- **Dual-stream QSA `qkv_proj` + `indexer` overlap:** `+19–25 us/layer` slower
  due to HBM saturation and stream synchronization overhead.
- **Custom GDN `_commit` Triton tuning:** Existing kernel already saturates
  sustained RTX 5090 bandwidth (`~1,450 GB/s`).
- **`--no-mtp-adaptive-verification`:** Helped on v1, but lost by 8%–19% once
  PR `#166` pre-sliced active draft rows to `[1:w]`.
- **`KV_COMPRESSION=gpu`:** Cost `-28,672` GPU KV tokens on 32 GB VRAM compared
  with `cpu` (`ZKV1`).

## 2026-12-05 — Switch from SGLang to Hyperflare (v1)

Replaced the SGLang Python runtime with Hyperflare's static Rust `flare` binary
and compiled Blackwell CUDA graphs on `RadixArk/Qwen4-35B-A3B-NVFP4`
(`b401f1d`, `80d790e`, `af7af0e`,
[validation/2026-12-05/bench/hyperflare](validation/2026-12-05/bench/hyperflare)).

- Restored vision (multi-image and cached multimodal prefixes) while growing the
  GPU KV pool from `262,144` to `450,560` tokens (`+28 GiB` compressed host DRAM
  prefix cache) and concurrency from `1` to `8` streams (`1,224 tok/s` aggregate).
- Roughly doubled cold prefill throughput (`23.5K` at 32K, `20.6K` at 254K;
  `12.33 s` vs `22.62 s` TTFT at 254K) and cut cold start to `~35 s` with flat
  static VRAM (`32,018 MiB`, `0` allocator retries).
- Added opt-in `RESPONSE_METRICS=1` (`patches/flare_response_metrics.py`) for
  llama-swap Activity Prefill/Decode timing columns.

## 2026-12-04 — SGLang DFlash2 speed patches

Added five opt-in-reversible speed patches (`SPEED_PATCHES=1` default) on
`lmsysorg/sglang:qwen4` (`e59a319`, `41aee83`, `6eac453`,
[validation/2026-12-04](validation/2026-12-04/README.md)):

- Switched attention backend to Triton (avoiding a FlashInfer host sync per
  step), enabled causal split-KV draft attention, added split-K narrow GEMV, and
  quantized draft `lm_head` and draft MLP/`o_proj` to FP8.
- Raised single-stream decode from `216 / 328 / 568` to `248 / 421 / 660` tok/s
  (prose / code / math) and cut 32K coding-agent step latency from `9.61 ms` to
  `8.26 ms` while holding GSM8K at `197/200` (`98.5%`).

## 2026-12-04 — Initial SGLang release

Initial single-RTX-5090 setup (`3d2b0eb`, `0e69013`) serving
`RadixArk/Qwen4-35B-A3B-NVFP4` with SGLang, DFlash2 block 8, FP8 KV, PLE in
pinned host RAM, and vision skipped to fit one `262,144`-token context (`C=1`).
