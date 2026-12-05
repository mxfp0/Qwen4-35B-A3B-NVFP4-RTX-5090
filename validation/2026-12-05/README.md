# Validation, December 5, 2026

## Environment

| Item | Value |
| --- | --- |
| GPU | RTX 5090 32 GB (SM120), PCIe 4.0 x16, 32,607 MiB visible |
| Driver | 595.99.02 (CUDA 13.2) |
| Host | 125 GiB RAM, 24 CPU cores |
| Docker | 29.1.3 with NVIDIA Container Toolkit (`nvidia/cuda:13.2.1-devel-ubuntu24.04`) |
| Hyperflare engine | `yatesdr/flare-local-inference@02ba76299910` (PR #732, single-plane `FP8_E4M3_GLOBAL` PLE) |
| Hyperflare recipes | `nero-/hyperflare-recipes@3b19a3e0f1e3` (PR #167, Qwen4-35B-A3B DFlash2 + 32 GiB Blackwell export) |
| FlashInfer | `local-inference-lab/flashinfer@6aff33c4a6` (Qwen4-35B H=2048 HC/MTP + 2:1 GDN ratio) |
| Model | `RadixArk/Qwen4-35B-A3B-NVFP4@7d83fac3c8f038eebf69d6373e332853fb5001a7` |
| Draft | `RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` |

## Export and startup

One-time `ignition export` (`MAX_CONCURRENCY=8`, `PREFILL_CHUNK=4096`, `SPEC=dflash2`, `--mtp-draft-tokens 7 --mtp-only --force-moe-decode-a16 --online-mxfp8 --draft-head-quantization nvfp4`):

- Validated all 124,267 tensors in `RadixArk/Qwen4-35B-A3B-NVFP4` after applying `patches/radixark_ple_scale.py`.
- Loaded 24.66 GB target + vision weights and 0.79 GB DFlash2 draft; prepared 19.1 GiB FP8 PLE table.
- Tuned 1,116 SM120 kernel plans, compiled 68 forward graphs, captured 83 serving CUDA graphs (7,291 kernels across 7,242 modules), and published the native core (`25.79 GB` rank 0 payload + `20.48 GB` shared PLE).
- Cold `flare run` startup ([startup.txt](bench/hyperflare/startup.txt)): ~35 s total (7.9 s GPU weights, 1.0 s kernels, 1.2 s execution, 8.0 s PLE into RAM, 6.6 s 28.0 GiB host prefix cache with 43,176 slots and lossless CPU `ZKV1` compression, 0.9 s HTTP server).
- GPU allocation: `25.56 GiB` loaded, `5.14 GiB` cache budget (`7,040` KV pages = **450,560 KV tokens**, `62` shared snapshot slots), `32,018 MiB` resident in `nvidia-smi`.

## Benchmarks (`bench/hyperflare/`)

Measured directly against `http://127.0.0.1:8041` with `scripts/smoke.py`, `scripts/bench.py`, and `scripts/agentbench.py`. Baselines from December 4, 2026 are in [../2026-12-04](../2026-12-04/README.md).

| Measure | Hyperflare (default) | Patched SGLang (Dec 4) | Stock SGLang (Dec 4) |
| --- | ---: | ---: | ---: |
| KV pool / max concurrency / vision | 450,560 / 8 / on | 262,144 / 1 / off | 262,144 / 1 / off |
| Decode prose / code / math, tok/s | 268 / 332 / 688 | 248 / 421 / 660 | 216 / 328 / 568 |
| Coding-agent decode, 8K / 32K / 100K, tok/s | 362 / 346 / 328 | 374 / 372 / 350 | 303 / 327 / 294 |
| Coding-agent time per step (all 30 turns) | **8.15 ms** | 8.26 ms | 9.61 ms |
| Prefill at 32K / 131K / 254K, tok/s | **23,516 / 22,792 / 20,621** | 11,361 / 11,795 / 11,235 | 11,355 / 11,575 / 10,936 |
| TTFT at 254K tokens | **12.33 s** | 22.62 s | 23.22 s |
| Concurrent decode (prose), 1 / 2 / 4 / 8 streams, tok/s | **252 / 443 / 798 / 1,224** | — (C=1) | — (C=1) |
| Needle retrieval (32K / 128K / 254K × 10/50/90%) | **9/9** (1.5 / 5.9 / 12.3 s) | 9/9 (3.0 / 11.5 / 23.0 s) | 9/9 |
| GSM8K, first 200 test problems (temp 0, thinking) | **197/200 (98.5%)** in 28.7 s | 197/200 (98.5%) | 197/200 (98.5%) |
| Stress peak VRAM / allocator retries | **32,018 MiB / 0** | 31,602 MiB / 16 | 32,074 MiB / 18 |

Notes:

- **Smoke checks ([smoke.jsonl](bench/hyperflare/smoke.jsonl)):** 7/7 passed (`text_reasoning`, `thinking_off`, `stream`, `tool_call`, `tool_result_roundtrip`, `image`, `concurrent_requests`). Repeat image requests hit 100/100 `cached_tokens` with `multimodal_tokens: {"image": 64}`.
- **API checks ([api-checks.json](bench/hyperflare/api-checks.json)):** `reasoning_effort` (`off`, `low`, `high`, `xhigh`) all answered correctly with monotonically increasing reasoning tokens (`0`, `17`, `18`, `29`). Two-image prompt (`red circle` + `blue square`) passed in `0.264 s` (`128` image tokens). Six-turn 60K conversation reused `59,958–60,026` cached tokens on turns 2–6 in `0.044–0.053 s` each.
- **Stress ([stress.json](bench/hyperflare/stress.json)):** Three distinct 250K–254K prompts passed 3/3 in `12.1–12.5 s` each. Three-turn 248K conversation passed 3/3 with both turn 2 (`248,057` cached) and turn 3 (`248,088` cached) answering in `0.28 s` and `0.27 s`. The `long_output_238k` step completed cleanly with 97 tokens (stopped early on its own with thinking off). Peak VRAM remained flat at `32,018 MiB` throughout.
- **Coding-agent step time vs tok/s ([agent.json](bench/hyperflare/agent.json)):** Hyperflare's per-step latency (`8.15 ms` pooled across all 30 turns) beat patched SGLang (`8.26 ms`) while running with vision and `C=8`. Its median accept length was `2.64` vs patched SGLang's `2.86` because Hyperflare's adaptive verification width trims draft width dynamically under uncertainty, and sampling at temperature 1.0 varies across runs (similarly on the three `code` decode runs: `302 / 332 / 378` tok/s at accept lengths `2.28 / 2.52 / 3.03`).
- **GSM8K ([gsm8k.json](bench/hyperflare/gsm8k.json)):** `197/200` (`98.5%`) in `28.7 s` at `--parallel 8`, missing problems 12, 16, and 147 (stock SGLang missed 12, 119, 147; patched SGLang missed 12, 119, 182).
- **Scope:** Smoke, needle, and GSM8K runs are synthetic checks, not full-context quality or long-agent reliability certification.
