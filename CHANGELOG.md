# Changelog

All notable changes to this serving recipe on a single 32 GB RTX 5090 (SM120).
Raw benchmark JSONs and logs live under [validation/](validation); profiling
breakdowns and rejected experiments are documented in
[EXPERIMENTS.md](EXPERIMENTS.md).

## Unreleased — Opt-in MXFP8 target `lm_head` (`TARGET_HEAD_QUANT=mxfp8`)

### Added

- **`TARGET_HEAD_QUANT=mxfp8` (default off):** passes `--target-head-quantization mxfp8` at export, converting the BF16 target `lm_head` (`[248320, 2048]`, `970 MiB`) to MXFP8 while loading. With the default `DRAFT_HEAD_QUANT=mxfp8`, the target reuses the already-built MXFP8 draft head instead of keeping a separate BF16 copy.
- **`patches/recipes_target_head_mxfp8.patch`:** code-only backport (`hyperflare_recipes/`, no tests/docs) of two merged recipes commits onto `RECIPES_REV` `204cf3d8`. FlashInfer `b3c4a205` and Hyperflare `ef77afa6` are unchanged; the only new b12x import (`MXFP8LinearWeight`) already exists there, and `patches/nvfp4_kv_cache.py` / `patches/radixark_ple_scale.py` still apply and stay idempotent on top.

### Provenance

- Recipes [#240](https://github.com/local-inference-lab/hyperflare-recipes/pull/240) `feat(qwen38): support checkpoint-native MXFP8 lm_head`, commit [`7b8022f0`](https://github.com/local-inference-lab/hyperflare-recipes/commit/7b8022f0e3190dee58ac31327f08a41296da5278) (merged 2026-12-09).
- Recipes [#40](https://github.com/local-inference-lab/hyperflare-recipes/pull/40) `qwen38: add opt-in MXFP8 target lm_head quantization`, commit [`98d6db34`](https://github.com/local-inference-lab/hyperflare-recipes/commit/98d6db3480095ea9621b719c3f2098b3d6bb0480) (merged 2026-12-09). Upstream claims `476,774,400` bytes saved on `qwen4-35b-a3b` TP1 and `+2.7–9.0%` decode on DGX Spark GB10 (Qwen3.8-Flash-Next DFlash2); `qwen4-35b-a3b` and SM120 export/serving are still listed as unqualified in its `docs/TODO.txt`.
- Validated on the RTX 5090 on 2026-12-11 ([PR #10 validation](https://github.com/mxfp0/Qwen4-35B-A3B-NVFP4-RTX-5090/pull/10#issuecomment-7624100643)), core `gb202-tp1-202612111418` vs. v8 `gb202-tp1-202612101732` (`C=8`, NVFP4 KV):
  - **Memory:** weights `24.20 -> 23.25 GiB`, KV `997,568 -> 1,157,760` tokens (`+16.1%`).
  - **Decode:** soaked `T=0` step time `-3.0% / -4.4% / -4.6%` (prose / code / math); prefill unchanged.
  - **Precision:** teacher-forced KL `0.070` vs. a ref-vs-ref floor of `0.072`, top-1 `92.14%` vs. `92.11%`; 260-task hard suite mean `238.7` vs. `239.3` (reference alone spans `238–245`). No regression above run-to-run noise; a small effect can't be excluded.
  - **Serving:** smoke `7/7`, tool/code `10/10`, GSM8K-200 `197/200`, needle `9/9` to `254K` and `3/3` to `900K`.
  - **Follow-up ([PR #10 quality comparison](https://github.com/mxfp0/Qwen4-35B-A3B-NVFP4-RTX-5090/pull/10#issuecomment-7627630396)):** averaged over 29 teacher-forced runs, 11 hard-suite runs and 2 GSM8K passes per side, accuracy, perplexity, hard suite (`240.45` vs. `240.55`) and GSM8K (`97.50%` vs. `97.42%`) are flat; the only resolved shift is `~0.002` nats KL. Open: AIME `2024-I-3` (11/11 BF16, 7/11 MXFP8) and a wider MXFP8 hard-suite spread. Kept opt-in, default off.

## 2026-12-10b — Recipes `main` `204cf3d8` (`#202` merged), Hyperflare `ef77afa6`, FlashInfer `b3c4a205` (`33.4K` prefill, `5.40 ms/step`)

Moved the upstream pins to recipes `main` `204cf3d8` (`#202` merged), Hyperflare `main` `ef77afa6` + PR `#736`, and FlashInfer `main` `b3c4a205` (the commit before `#143`), verified 4 targeted Rust tests (`--features server`), and validated the rebuilt `C=8` NVFP4-KV core on the RTX 5090 ([validation/2026-12-10/bench/hyperflare-v8](validation/2026-12-10/bench/hyperflare-v8), [validation/2026-12-10/precision-audit/v8_vs_v7_comparison_report.json](validation/2026-12-10/precision-audit/v8_vs_v7_comparison_report.json)).

### Changed

- **Recipes:** `main` `204cf3d8` (adds merged `#202`, `#201`, `#211`, `#249`). Removed the `#202` merge step and `RECIPES_PR202_REV`.
- **FlashInfer:** `main` `b3c4a205`, the commit before `#143` (adds `#253`/`#273` QSA selection, `#262`, `#264`, `#270`, and MoE fixes `#271`, `#278`, `#280`, `#281`, `#285`). `#143`'s paged NVFP4 KV writer rewrite breaks the writer edits in `patches/nvfp4_kv_cache.py`, so recipes' locked `ffd10929` is not used yet.
- **Engine:** Hyperflare `main` `ef77afa6` (adds `#852`, `#854`, `#862`, `#867`, `#834`, `#846`, `#890` and more) plus PR `#736`; `patches/inference_pr736_merge.patch` regenerated and updated in `phase_tests.rs` for `#867`'s `HostAdmission` return type.
- **Patches:** `patches/nvfp4_kv_cache.py`, `patches/radixark_ple_scale.py`, `patches/glp_residual_steering.py` and `patches/flare_response_metrics.py` apply unchanged. Image tag bumped to `qwen4-hyperflare-rtx5090:main-20261209-nvfp4-kv`.

### Measured gains (vs. 2026-12-08b / 12-10 Hyperflare v7 NVFP4 KV)

| Metric | Previous (v7 NVFP4 KV) | Current (v8 NVFP4 KV, `C=8`) |
| --- | ---: | ---: |
| GPU KV pool (`C=8`, vision, DFlash2) | `997,568` (`15,587` pages, `77` snaps, `2,338` kernels) | **`997,568` (`15,587` pages, `77` snaps, `2,307` kernels)** |
| Cold prefill (`1K / 4K / 16K / 32K / 131K / 254K`) | `17.7K / 26.7K / 29.2K / 29.8K / 28.6K / 26.6K` | **`19.0K / 30.1K / 32.6K / 33.4K / 31.4K / 28.6K tok/s`** |
| Cold TTFT (`32K` / `254K`) | `1.10 s` / `9.54 s` | **`0.98 s` / `8.89 s` (`-10.9%` / `-6.8%`)** |
| Matched-prompt `T=0` step latency (prose / code / math) | `5.85 / 5.82 / 5.82 ms/step` | **`5.40 / 5.69 / 5.86 ms/step`** |
| Matched-prompt `T=0` decode (prose / code / math) | `398 / 436 / 814 tok/s` | **`427 / 481 / 1,015 tok/s`** |
| Single-stream `T=1` decode (prose / code / math) | `345 / 580 / 867 tok/s` | **`383 / 564 / 891 tok/s`** |
| Coding-agent decode (`8K / 32K / 100K`, 30 turns) | `501 / 465 / 432` (`463` pooled, `6.18 ms/step`) | **`482 / 500 / 418` (`463` pooled, `5.88 ms/step`)** |
| Depth decode (`1K / 8K / 32K / 131K / 246K / 500K`) | `330 / 320 / 301 / 283 / 260 / 235` | **`350 / 336 / 327 / 307 / 292 / 237 tok/s`** |
| Needle (`32K–254K`) / Ultra-long (`500K / 750K / 900K`) | `9/9` (`1.19 / 4.56 / 9.63 s`) / `21.4 / 36.0 / 45.2 s` | **`9/9` (`1.08 / 4.18 / 8.99 s`) / `20.5 / 35.5 / 45.8 s`** |
| GSM8K-200 (`T=0`) / Smoke / Peak VRAM | `197/200` (`C=16`) / `7/7` / `31,996 MiB` | **`196/200` (`C=8`, `29.2 s`) / `7/7` / `32,010 MiB` (`0` retries)** |
| Paired 260-task hard audit (`v8` vs. `v7`, `T=0`) | `241/260` (`244/260` verified: `30` BFCL, `93` CRUXEval, `97` MATH, `24` AIME) | **`245/260` (`247/260` verified: `29` BFCL, `96` CRUXEval, `99` MATH w/ `0` wrong, `23` AIME w/ `0` wrong); decode PPL Δ `+0.18%`, top-1 `92.89%`** |

## 2026-12-10 — Default `MAX_CONCURRENCY=8` (`998K` GPU KV, `900K` single-GPU needle)

Lowered the default `MAX_CONCURRENCY` in [export.sh](export.sh) from `16` to `8` on the `JMNI-Labs` v7 NVFP4-KV stack (no Docker image rebuild; `MAX_CONCURRENCY=16` remains available for 16-stream deployments):

- **GPU KV pool:** Expanded from `895,616` (`13,994` pages, `69` snaps) to **`997,568` tokens (`15,587` pages, `77` shared snapshot slots, `+101,952` tokens / `+11.4%`)**, `57` CUDA graphs (`2,338` kernels, `496 MiB` capture pool), `31,996 MiB` flat VRAM.
- **Ultra-long single-GPU retrieval:** Verified exact needle retrieval at **`900,166` prompt tokens** in **`45.19 s`** (`19.9K tok/s`).
- **Throughput & smoke:** Unchanged `32K` (`29.9K`, `1.10 s`) and `254K` (`26.7K`, `9.53 s`) cold prefill, `C=1..8` concurrency (`350 / 607 / 999 / 1,454 tok/s`, `205/stream` at `C=8`), and `7/7` smoke.

## 2026-12-08b — Recipes `main` lock set, FlashInfer `#232/#255/#272`, Hyperflare `#849/#851` (`896K` GPU KV, `5.82 ms/step`)

Moved all three upstream repositories to the coherent lock set from recipes `main` `e7b4549d` and validated the rebuilt NVFP4-KV core on the RTX 5090 ([validation/2026-12-08/bench/hyperflare-v7](validation/2026-12-08/bench/hyperflare-v7), [validation/2026-12-08/precision-audit/v7_vs_v6_comparison_report.json](validation/2026-12-08/precision-audit/v7_vs_v6_comparison_report.json)).

### Changed

- **Recipes:** `main` `e7b4549d` (adds merged `#166`, `#223`, `#226`, `#239`) plus PR `#202` (`edf9e3da`). Removed the `#166` merge step and `RECIPES_PR166_REV`.
- **FlashInfer:** `main` `36048656` (adds merged `#232` MXFP8 `tma_a16` narrow-M candidates, `#246`, `#255` `nvfp4_decode_tc` PDL prefetch + parallel FC1 epilogue, `#272` SM120 decode speedups, and TMA/64-bit fixes `#254/#258/#259`).
- **Engine:** Hyperflare `main` `60f01cb2` (adds `#715`, `#726` overlapped startup loading, `#849` 1D strip-packing capture pool compaction + ELF64 CUDA stack sizing, `#851` prefill tail chaining + batched DtoH readbacks) plus PR `#736`; `patches/inference_pr736_merge.patch` now also resolves `runtime.rs`.
- **Patches & scripts:** `patches/radixark_ple_scale.py` accepts both the old and `#223` PLE scale shape checks. `patches/nvfp4_kv_cache.py`, `patches/glp_residual_steering.py`, and `patches/flare_response_metrics.py` apply unchanged. `export.sh` sets `PYTHONFAULTHANDLER=1` and retries once on exit `139` (workaround for a cold-compile `Warm compiled forwards` segfault that passes cleanly on cached reruns). Image tag bumped to `qwen4-hyperflare-rtx5090:main-20261208b-nvfp4-kv`.

### Measured gains (vs. 2026-12-08 Hyperflare v6 NVFP4 KV)

| Metric | Previous (v6 NVFP4 KV) | Current (v7 NVFP4 KV) |
| --- | ---: | ---: |
| GPU KV pool (`C=16`, vision, DFlash2) | 851,968 (`13,312` pages, `66` snaps) | **895,616 (`13,994` pages, `69` snaps, +5.1%)** |
| Capture pool / kernels / CUDA stack limit | `560 MiB` / `2,725` / `1,024 B` | **`496 MiB` / `2,603` / `128 B` (max `112 B`)** |
| Matched-prompt `T=0` step latency (prose / code / math) | `5.99 / 6.23 / 6.44 ms/step` | **`5.85 / 5.82 / 5.82 ms/step` (`-2.3%` to `-9.6%`)** |
| Matched-prompt `T=0` decode (prose / code / math) | `387 / 410 / 799 tok/s` | **`398 / 436 / 814 tok/s`** |
| Coding-agent decode (`8K / 32K / 100K`, 30 turns) | `486 / 453 / 427` (`452` pooled) | **`501 / 465 / 432` (`463` pooled, `+2.4%`)** |
| Depth decode (`1K / 8K / 32K / 131K / 246K / 500K`) | `335 / 333 / 285 / 281 / 270 / 230` | **`330 / 320 / 301 / 283 / 260 / 235 tok/s`** |
| Needle (`32K–254K`) / Ultra-long (`500K / 750K`) | `9/9` / `21.5 s` & `36.0 s` | **`9/9` / `21.4 s` & `36.0 s`** |
| Tool/code eval / GSM8K-200 (`T=0`, `C=16`) | `8/10` / `197/200` (`22.6 s`) | **`9/10` / `197/200` (`22.0 s`)** |
| Paired 260-task hard audit (`v7` vs. `v6`, `T=0`) | `245/260` (`30` BFCL, `92` CRUXEval, `99` MATH, `24` AIME w/ 1 wrong) | **`241/260` (`244/260` verified: `30` BFCL, `93` CRUXEval, `97` MATH, `24` AIME w/ `0` wrong); decode PPL Δ `+0.70%`, top-1 `93.05%`** |
| Peak sampled VRAM (`254K` stress & `750K` needle) | `31,972 MiB` (flat, `0` retries) | **`32,030 MiB` (flat, `0` retries)** |

## 2026-12-08 — Inline NVFP4 QSA KV cache default (`852K` GPU KV, `750K` needle, `30.3K` prefill)

Added an inline 144-byte NVFP4 QSA KV cache matching Qwen4's native block-16
E2M1/E4M3 QAT format and promoted `KV_FORMAT=nvfp4` to default after full
kernel, precision-audit, long-context, and soaked serving validation
([validation/2026-12-08/bench/hyperflare-v6](validation/2026-12-08/bench/hyperflare-v6),
[validation/2026-12-08/precision-audit/comparison_report.json](validation/2026-12-08/precision-audit/comparison_report.json)).

### Changed

- **Inline NVFP4 QSA KV cache ([patches/nvfp4_kv_cache.py](patches/nvfp4_kv_cache.py)):**
  Packs each `head_dim=256` token-head into 144 contiguous bytes (`128 B` E2M1
  nibbles + `16 B` block-16 E4M3 scales, 16-byte aligned, no global scale;
  `scale = fp8_e4m3(clamp(amax / 6.0, 2^-9, 448.0))`), cutting QSA KV page size
  by 43.75% (`32,768 -> 18,432 B`) with zero Rust `flare`/`helios` changes.
  Adds SM120 `nvfp4x16_to_bfloat2x8_sm120` exact dequantization in
  `_SelectedPositionPagedForwardKernel` (preserving 4-warp `QK^T`) and bit-exact
  NVFP4 packing in `PagedKVWriteKernel`.
- **Config & export:** Added `KV_FORMAT` (`nvfp4` default; `KV_FORMAT=fp8`
  reverts to calibrated FP8 KV) in [export.sh](export.sh), applied
  `patches/nvfp4_kv_cache.py` in [Dockerfile](Dockerfile), and bumped the image
  tag in [config.sh](config.sh) to `qwen4-hyperflare-rtx5090:main-20261208-nvfp4-kv`.

### Measured gains (vs. 2026-12-07 Hyperflare v5 FP8 KV)

| Metric | Previous (v5 FP8 KV, Dec 7) | Current (v6 NVFP4 KV, Dec 8) |
| --- | ---: | ---: |
| GPU KV pool (`C=16`, vision, DFlash2) | 507,904 (`7,936` pages, `70` snaps) | **851,968 (`13,312` pages, `66` snaps, +67.7%)** |
| Host DRAM prefix cache (`28 GiB`) | 43,176 slots | **66,727 slots (+54.5%)** |
| Prefill (`1K / 4K / 16K / 32K / 131K / 254K`) | 17.8K / 26.5K / 29.3K / 29.9K / 28.7K / 26.8K | **21.0K / 27.3K / 30.0K / 30.3K / 28.8K / 26.8K** (`1.08 s` at 32K) |
| Coding-agent step latency (`8K / 32K / 100K`, 30 turns) | `6.20 ms/step` (`468` pooled, `al 2.90`) | **`6.10 ms/step`** (`452` pooled, `al 2.76`) |
| Depth decode (`1K / 8K / 32K / 131K / 246K / 500K`) | 333 / 336 / 322 / 287 / 259 / OOM | **335 / 333 / 285 / 281 / 270 / 230 tok/s** |
| Needle (`32K–254K`) / Ultra-long / DRAM restore | 9/9 / OOM >508K / — | **9/9 / 500K (`21.5 s`) & 750K (`36.0 s`) / 532K DRAM restore (`2.08 s`)** |
| Same-stack 260-task hard audit (`T=0`) | 241/260 (`29/30` BFCL, `91` CRUXEval, `96` MATH, `25` AIME) | **245/260 (`247/260` verified: `30/30` BFCL, `94` CRUXEval, `99` MATH, `24` AIME)** |
| GSM8K-200 / Peak VRAM | 196/200 (`28.6 s`) / `32,022 MiB` | **197/200 (`22.6 s`) / `31,972 MiB`** |

## 2026-12-07 — Recipes `main` lock set, fused QSA output gate, 508K KV & 2,414 tok/s at C=16

Moved all three upstream repositories to the coherent lock set from recipes
`main` `25492fac` and validated the rebuilt core on the RTX 5090
([validation/2026-12-07/bench/hyperflare-v5](validation/2026-12-07/bench/hyperflare-v5)).

### Changed

- **FlashInfer:** `main` `2041c6c4` (PR `#245` merged unchanged, plus `#229`
  varlen attention register-spill pruning and `#249` prepare-phase fixes)
  replaces the `#245` head pin.
- **Recipes:** `main` `25492fac` (adds `#108` subspace steering sidecars,
  `#164` DFlash2 fixes, `#206` fused QSA output gate and inactive-row masking,
  `#209`, `#215`) plus PR `#166` (`bd75cd50`) and PR `#202` (`b111f02f`); both
  heads now merge cleanly, so `patches/recipes_pr166_merge.patch` is removed.
- **Engine:** Hyperflare `main` `cb038670` (adds `#791` snapshot projection
  scratch reuse, `#802`, `#808`, `#812` unified device probing, `#814` string
  stops with strict grammars) plus PR `#736` (`bb64202f`);
  `patches/inference_pr736_tests.patch` is replaced by
  `patches/inference_pr736_merge.patch`, which resolves the test-module overlap
  in `cache_memory.rs` and `phase_tests.rs`.

### Measured gains (vs. 2026-12-06 Hyperflare v4)

| Metric | Previous (v4, Dec 6) | Current (v5, Dec 7) |
| --- | ---: | ---: |
| Exported CUDA graphs / kernels | 66 graphs (`2,738` kernels, `582 MiB` pool) | **66 graphs (`2,606` kernels, `560 MiB` pool)** |
| GPU KV pool (+ 28 GiB host cache) | 503,808 (`69` snaps) | **507,904 (`70` snaps)** |
| Cold `flare run` startup | 29 s | **27 s** |
| Single-stream decode (prose / code / math) | 360 / 449 / 814 tok/s | **367 / 536 / 922 tok/s** |
| Coding-agent decode (`8K / 32K / 100K`, 30 turns) | 472 / 447 / 425 (`444` pooled, `6.10 ms/step`) | **494 / 480 / 442 (`468` pooled, `6.20 ms/step`)** |
| Concurrent decode (`C=1 / 2 / 4 / 8 / 12 / 16`) | 397 / 568 / 862 / 1,330 / 1,811 / 2,206 | **353 / 589 / 935 / 1,452 / 1,867 / 2,414** |
| Depth decode (`1K / 8K / 32K / 131K / 246K`) | 346 / 330 / 325 / 281 / 272 tok/s | **333 / 336 / 322 / 287 / 259 tok/s** |
| Prefill (`4K / 16K / 32K / 131K / 254K`) | 24,697 / 28,695 / 29,940 / 28,800 / 26,803 tok/s (`9.48 s`) | **26,505 / 29,306 / 29,939 / 28,702 / 26,789 tok/s (`9.49 s`)** |
| Needle / GSM8K / Peak VRAM | 9/9 / 197/200 / `32,004 MiB` | **9/9 / 196/200 / `32,022 MiB`** |

## 2026-12-06 — Rebase onto upstream `main`, ragged packed verification, SM120 MoE PDL & 504K KV

Moved all three upstream repositories onto `main` and validated the rebuilt
core on the RTX 5090 ([validation/2026-12-06/bench/hyperflare-v4](validation/2026-12-06/bench/hyperflare-v4)).

### Changed

- **Engine (`NVIDIA/hyperflare-inference`):** Moved to `main` `20560244` (adds
  merged `#757` cold-admission retry and `#759` `b12x` device-constant
  allocator) plus PR `#736` (`bb64202f`, which wires single-GPU `Local` VMM
  snapshot KV page zeroing).
- **Recipes (`local-inference-lab/hyperflare-recipes`):** Base moved from PR
  `#167` to `main` `ad286977`, which already carries `#167`, `#160`, `#170` (as
  `#203`), `#182`, `ae3b3a0` (per-layer staged compilation and split
  tuning/forward namespaces), and `c9e2dba` (Qwen-3.8/Qwen4 ragged
  `packed_verification=True` and unified offload export). Merged PR `#166`
  (`0adbc868`, adding sparse top-k target verification, single-CTA SM120 fused
  speculative state commit, compact draft walk, and unified GDN commit) and PR
  `#202` (`a78d2b4c`, `allow_pinned=True` on retired transient fixture/bootstrap
  pools required by `#759`). Dropped `patches/recipes_pr170_kimi3.patch` and
  regenerated `patches/recipes_pr166_merge.patch` for `qwen38/bootstrap.py`.
- **FlashInfer (`local-inference-lab/flashinfer`):** Moved to `main` `ac91d92a`
  (adds `#211` BF16 GEMV split-K floor, `#234` SM120 NVFP4 M=1 decode fast
  path, `#236` `nvfp4_decode_tc` sub-capacity OOB fix, `#241` SM120 decode MoE
  PDL + 1-CTA/multi-chunk route planning) plus PR `#245` (`519d04bb`,
  `_Nvfp4DecodeTcBundle.__reduce__` pickling fix for multi-worker TorchInductor
  compilation).
- **Scripts:** Dropped the removed `--mtp-only` flag from `export.sh` (MTP-only
  is now the upstream default; opt-in non-MTP graphs use `--include-no-mtp`).
  Updated `serve.sh` so `AUTO_TRUST_LOCAL_DEV=1` checks whether the current
  `development-publisher.json` key fingerprint is already in `trust.toml`
  instead of skipping when an older `trust.toml` exists.

### Measured gains (vs. 2026-12-05 Hyperflare v3)

| Metric | Previous (v3, Dec 5) | Current (v4, Dec 6) |
| --- | ---: | ---: |
| Exported CUDA graphs / kernels | 107 graphs (`7,243` kernels, `602 MiB` pool) | **66 graphs (`2,738` kernels, `582 MiB` pool)** |
| GPU KV pool (+ 28 GiB host cache) | 479,232 (`66` snaps) | **503,808 (`69` snaps)** |
| Single-stream decode (prose / code / math) | 320 / 417 / 737 tok/s | **360 / 449 / 814 tok/s** |
| Coding-agent step latency (`8K / 32K / 100K`, 30 turns) | 6.53 ms/step (`426 / 400 / 562`, `491` pooled at `3.21` accept) | **6.10 ms/step** (`472 / 447 / 425`, `444` pooled at `2.71` accept) |
| Depth decode (`1K / 8K / 32K / 131K / 246K`) | 309 / 305 / 288 / 277 / 257 tok/s | **346 / 330 / 325 / 281 / 272 tok/s** |
| Concurrent decode (`C=1 / 2 / 4 / 8 / 12 / 16`) | 310 / 551 / 859 / 1,366 / 1,769 / 2,173 | **397 / 568 / 862 / 1,330 / 1,811 / 2,206** |
| Prefill (`32K` / `131K` / `254K`) | 29,867 / 28,369 / 25,198 tok/s (`10.09 s`) | **29,940 / 28,800 / 26,803 tok/s (`9.48 s`)** |
| Needle / GSM8K / Peak VRAM | 9/9 / 197/200 / `32,032 MiB` | **9/9 / 197/200 / `32,004 MiB`** |

## 2026-12-05 — Hyperflare v0.6.2+, SM120 `nvfp4_decode_tc` MoE, PDL hyperconnections & parallel GDN verify

Upgraded the entire Hyperflare/Recipes/FlashInfer stack to the latest SM120
Blackwell decode and prefill kernels, switched default MoE decode to the new
4-kernel PDL Tensor-Core path (`nvfp4_decode_tc`), and added multimodal M-RoPE
alignment in DFlash2 plus SM120 engine deadlock fixes
([validation/2026-12-05/bench/hyperflare-v3](validation/2026-12-05/bench/hyperflare-v3)).

### Changed

- **Engine (`NVIDIA/hyperflare-inference`):** Upgraded to `7e8da3b6` (`v0.6.2`
  + merged PRs `#732` single-plane FP8 PLE, `#734` parallel startup disk scan,
  `#742` capture buffer bound, `#746` `b12x` indexer cache seeding, and `#749`
  SM120 `async_transfer` H2D deadlock fix) plus pinned PR `#736` (`644d34dd`,
  VMM snapshot page zeroing). Dropped manual `#732`/`#734` merges from
  `Dockerfile`.
- **Recipes & FlashInfer (`local-inference-lab/hyperflare-recipes` & `flashinfer`):**
  Bumped FlashInfer to `fe69d2ee71` (PRs `#230`, `#218`, `#214`), updated
  recipes PR `#166` to `1ded66db` (bringing commit `40765483` multimodal M-RoPE
  alignment and dynamic `STATE_ROWS` `rope_delta` fixes), and merged recipes PR
  `#170` (`a81105a5`):
  - **SM120 `nvfp4_decode_tc` MoE (`#230`):** 4-kernel PDL Tensor-Core direct
    decode MoE for `M <= 24`, cutting Layer 0 MoE latency by `1.64x–2.00x`
    (`365.6 -> 200.7 us` at `M=8`) and total `B=1` MoE step time by `-37%` in
    `nsys`. Removed `--force-moe-decode-a16` from the default `export.sh` args
    (retained as opt-in `FORCE_MOE_A16=1`).
  - **SM120 3-kernel PDL decode hyperconnections (`#170`):** Fuses
    `combine_norm`, MoE `routed + shared` add, `down` GEMV, and `gate` with PDL
    overlap for Qwen4 (`H=2048, R=256`).
  - **Parallel PDL scalar-GDN fused verify (`#230` + `#170`):** Parallelizes
    scalar-GDN verify across value heads with 128-bit coalesced state loads
    (`0` ULP bit-exact), cutting GDN verify in `nsys` from `440 -> 342 us/step`
    (`-22%`).
  - **4-warp FP8 QSA `QK^T` (`#218`):** Speeds up cold long-context prefill.
- **Validation:** Added [scripts/tool_code_eval.py](scripts/tool_code_eval.py)
  (10 deterministic `T=0` tool-calling, multi-turn roundtrip, strict JSON
  schema, and static C++/Python/Rust/VRAM checks; zero model code executed).

### Measured gains (vs. previous Hyperflare v2 default)

| Metric | Previous (v2, `W4A16`) | Current (v3, `nvfp4_decode_tc`) |
| --- | ---: | ---: |
| GPU KV pool (+ 28 GiB host cache) | 475,136 (`65` snaps) | **479,232 (`66` snaps)** |
| Coding-agent decode (`8K / 32K / 100K`, pooled) | 408 / 404 / 422 (`411`, `7.12 ms/step`) | **426 / 400 / 562 (`491`, `6.53 ms/step`)** |
| Single-stream decode (prose / code / math) | 285 / 398 / 670 tok/s | **320 / 417 / 737 tok/s** |
| Depth decode (`1K / 8K / 32K / 131K / 246K`) | 268 / 255 / 250 / 253 / 220 tok/s | **309 / 305 / 288 / 277 / 257 tok/s** |
| Concurrent decode (`C=1 / 2 / 4 / 8 / 12 / 16`) | 270 / 487 / 757 / 1,251 / 1,579 / 2,143 | **310 / 551 / 859 / 1,366 / 1,769 / 2,173** (`2,288` on screen) |
| Prefill (`32K` / `254K`) | 29,222 / 24,704 tok/s (`10.29 s`) | **29,867 / 25,198 tok/s (`10.09 s`)** |
| Needle retrieval (`32K–254K`) | 9/9 (`1.2 / 4.8 / 10.2 s`) | **9/9 (`1.2 / 4.7 / 10.1 s`)** |
| GSM8K-200 (`T=0`) / Holdout (20) / Tool+Code (10) | 195/200 (`24.0 s`) / 20/20 / — | **197/200 (`19.5 s`) / 20/20 / 10/10** |
| Stress peak VRAM / retries | 31,994 MiB / 0 | **32,032 MiB / 0** |

### Tested and rejected on SM120

- **Online CSF expert scale compression (`#214` + `#218`):** Saved `682 MiB`
  VRAM bitwise-exact (`max_abs=0.0, cos=1.0`), but slowed W4A16 decode by
  `+130` to `+227 us/layer` (`+5–9 ms/step` across 40 layers).
- **Keeping `--force-moe-decode-a16` (`S3-A16`) as default:** Scored `+2.8%`
  higher 32K prefill (`30.58K` vs `29.76K`, `30 ms` difference), but lost to
  `nvfp4_decode_tc` (`S3-TC`) across every decode and concurrency point
  (`C=1..16` and coding agent `432` vs `457` tok/s pooled on soaked screens).
  Retained as opt-in `FORCE_MOE_A16=1`.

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
