# Validation, December 9, 2026 — ThinkingCap NVFP4 evaluation (not promoted)

Evaluation of [bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4](https://huggingface.co/bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4) (`0a6ccbe978b122d85a55140a711390b56fd5b735`) against the promoted `JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid` Hyperflare v7 baseline ([../2026-12-08/README.md](../2026-12-08/README.md)) on the same RTX 5090 and Docker image.

## Environment

| Item | Value |
| --- | --- |
| GPU | RTX 5090 32 GB (SM120), PCIe 4.0 x16, 32,607 MiB visible (soaked `2,962 MHz`, `68 °C`) |
| Docker image | `qwen4-hyperflare-rtx5090:main-20261208b-nvfp4-kv` (same runtime binary as v7) |
| Candidate checkpoint | `bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4@0a6ccbe978b122d85a55140a711390b56fd5b735` (`compressed-tensors` `W4A16_NVFP4` routed + MTP experts, BF16 dense/attention/shared/vision, FP8 PLE) |
| Draft | `RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` |
| Export settings | `MAX_CONCURRENCY=8`, `PREFILL_CHUNK=4096`, `SPEC=dflash2`, `KV_FORMAT=nvfp4`, `--mtp-draft-tokens 7 --online-mxfp8 --draft-head-quantization mxfp8` |

## Export and compatibility notes

- **Checkpoint schema:** All 95,849 tensors pass `qwen38` validation cleanly on pinned `hyperflare-recipes@e7b4549d` (including `compressed-tensors` `nvfp4-pack-quantized`, `tokenizer-compat/` assets, and inline NVFP4 KV without `k_scale`/`v_scale`).
- **Missing `metadata.total_size`:** ThinkingCap's `model.safetensors.index.json` omits the optional `metadata.total_size` field. Pinned `hyperflare-inference@60f01cb2` rejects this at export planning time; a small in-container fallback patch resolved it for this test, and upstream fixed it natively in [NVIDIA/hyperflare-inference#893](https://github.com/NVIDIA/hyperflare-inference/pull/893) (`24ccff8a`, merged 2026-12-09).
- **Cold-compile segfault:** Hit the known SM120 cold-compile `Warm compiled forwards` segfault ([NVIDIA/hyperflare-inference#868](https://github.com/NVIDIA/hyperflare-inference/issues/868)) after finishing `590/590` b12x kernels (`367.8s`) and `42/42` compiled forwards (`512.3s`). Re-running against the warm cache completed cleanly in `7m34s` (`57` graphs, `2,272` kernels, `498 MiB` capture pool).
- **MTP note:** `SPEC=mtp` was skipped because base DFlash2 already reached `2.47` median agent accept length and `5.42` on `T=1` reasoning. If `SPEC=mtp` is tested later on ThinkingCap, omit `--force-moe-decode-a16` (requires calibrated W4A4 experts) and `--mtp-expert-quantization nvfp4` (ThinkingCap's MTP experts are already `W4A16_NVFP4`).

## Benchmarks (`bench/thinkingcap-dflash2/` vs. `JMNI-Labs` v7)

| Measure | `JMNI-Labs` v7 (`C=16`, MXFP8 dense + W4A4 MoE) | `ThinkingCap` (`C=8`, BF16 dense + W4A16 MoE) |
| --- | ---: | ---: |
| GPU weights loaded (`flare run`) | `23.1 GiB` (`24.24 GiB` total) | `24.3 GiB` (`25.31 GiB` total) |
| GPU KV pool (NVFP4) | `895,616` (`13,994` pages, `69` snaps) | `815,552` (`12,743` pages, `63` snaps) |
| Host DRAM prefix cache (`28 GiB`) | `66,727` slots | `66,727` slots |
| Soaked `T=0` decode prose / code / math (`ms/step`, accept len) | `397.8 / 435.7 / 814.1` (`5.85 / 5.82 / 5.82 ms`, `2.33 / 2.54 / 4.74`) | `287.5 / 361.1 / 497.9` (`6.83 / 7.38 / 7.31 ms`, `1.97 / 2.67 / 3.64`) |
| `T=1` decode median prose / code / reasoning (accept len) | `344.9 / 580.4 / 866.5` (`1.92 / 3.47 / 5.17`) | `305.2 / 418.4 / 730.3` (`2.12 / 3.07 / 5.42`) |
| Cold prefill `1K / 4K / 16K / 32K / 131K / 254K`, tok/s | `17.7K / 26.7K / 29.2K / 29.8K / 28.6K / 26.6K` | `12.8K / 18.9K / 20.3K / 20.9K / 20.3K / 19.2K` |
| TTFT at `32K` / `131K` / `254K` | `1.10 s / 4.57 s / 9.54 s` | `1.58 s / 6.46 s / 13.24 s` |
| Concurrent decode (`1,024` tok), `C=1 / 2 / 4 / 8` | `370 / 612 / 940 / 1,454` | `305 / 496 / 795 / 1,314` |
| Coding-agent decode (`8K / 32K / 100K`, pooled, accept len) | `501 / 465 / 432` (`463`, `2.68`) | `405 / 354 / 361` (`371`, `2.47`) |
| Coding-agent output (`repeat 0`, 15 turns, `max_tokens=2048`) | `71,841` reasoning chars / `13,647` content chars | `52,567` reasoning chars (`-26.8%`) / `29,128` content chars (`2.1x`) |
| `tool_code_eval.py` (10 checks) | `9/10` (`4.97 s`, `5,182` reasoning chars; missed `code_ml_vram_calc`) | `9/10` (`5.26 s`, `4,342` reasoning chars, `-16.2%`; missed `code_python_mutable_default` only due to backticks around `1 3 [3]`) |
| GSM8K-200 (`T=0`) | `197/200` (`21.97 s` @ `C=16`, `43,699` tok, avg `218.5`) | `197/200` (`26.83 s` @ `C=8`, `36,908` tok, avg `184.5`, `-15.5%`) |
| Smoke / Needle (`32K / 128K / 254K`) | `7/7` / `9/9` (`1.18 / 4.55 / 9.63 s`) | `7/7` / `9/9` (`1.66 / 6.43 / 13.29 s`) |

## Decision

Keep `JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid` as the repository default. ThinkingCap cuts reasoning tokens meaningfully (`-15.5%` on GSM8K, `-16.2%` on tool/code, `-26.8%` on coding-agent reasoning chars with `2.1x` more completed answers under a 2K cap), and base DFlash2 transfers well (`2.47`–`5.42` accept length). However, because BottleCap's checkpoint leaves dense GDN/QSA projections in BF16 and routed experts in weight-only `W4A16_NVFP4` without activation scales, it loses `~29%` cold prefill throughput and `~20%` decode throughput. Revisit if a calibrated MXFP8-dense + W4A4 NVFP4 hybrid quantization of `bottlecapai/ThinkingCap-Qwen4-35B-A3B` becomes available.
