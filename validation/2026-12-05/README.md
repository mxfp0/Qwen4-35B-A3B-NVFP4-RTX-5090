# Validation, December 5, 2026

## Environment

| Item | Value |
| --- | --- |
| GPU | RTX 5090 32 GB (SM120), PCIe 4.0 x16, 32,607 MiB visible |
| Driver | 595.99.02 (CUDA 13.2) |
| Host | 125 GiB RAM, 24 CPU cores |
| Docker | 29.1.3 with NVIDIA Container Toolkit (`nvidia/cuda:13.2.1-devel-ubuntu24.04`) |
| Hyperflare v2 engine | `NVIDIA/hyperflare-inference@f46a9922` (`v0.6.1`) + PRs `#732` (`02ba7629`), `#736` (`500b7746`), `#734` (`b7bd3fa9`) |
| Hyperflare v2 recipes | `local-inference-lab/hyperflare-recipes` PRs `#167` (`3b19a3e0`), `#160` (`08435fce`), `#166` (`aa5e809b`) |
| FlashInfer | `local-inference-lab/flashinfer@3c5c7b1488` |
| Model (v2 default) | `JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid@423a7ab1f0da3e3d2abbc70b5fa0db4c0c7210e7` |
| Model (v1 baseline) | `RadixArk/Qwen4-35B-A3B-NVFP4@7d83fac3c8f038eebf69d6373e332853fb5001a7` |
| Draft | `RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` |

## Export and startup (`bench/hyperflare-v2/`)

One-time `ignition export` (`MAX_CONCURRENCY=16`, `PREFILL_CHUNK=4096`, `SPEC=dflash2`, `--mtp-draft-tokens 7 --mtp-only --force-moe-decode-a16 --online-mxfp8 --draft-head-quantization mxfp8`):

- Captured 107 serving CUDA graphs (`7,190` kernels, `602 MiB` graph capture pool) for up to 16 concurrent requests.
- Cold `flare run` startup ([startup.txt](bench/hyperflare-v2/startup.txt)): `23.8–29.4 s` total (`7.4 s` GPU weights, `1.0 s` kernels, `1.5 s` execution, `8.0 s` PLE into RAM, `3.3 s` 28.0 GiB host prefix cache with 43,176 slots and lossless CPU `ZKV1` compression, `1.0 s` HTTP server).
- GPU allocation: `23.1 GiB` weights (`24.73 GiB` loaded), `5.97 GiB` cache budget (`7,424` KV pages = **475,136 KV tokens**, `65` shared snapshot slots), `31,994 MiB` resident in `nvidia-smi`.
- Optional `MAX_CONCURRENCY=8` export on the same stack allocates `544,768` KV tokens (`75` snapshot slots) with identical single-stream step latency and prefill throughput.

## Benchmarks (`bench/hyperflare-v2/` vs `bench/hyperflare/` and Dec 4 SGLang)

Measured directly against `http://127.0.0.1:8041` with `scripts/smoke.py`, `scripts/bench.py`, and `scripts/agentbench.py`. December 4 SGLang baselines are in [../2026-12-04](../2026-12-04/README.md).

| Measure | Hyperflare v2 (default) | Hyperflare v1 (RadixArk) | Patched SGLang (Dec 4) |
| --- | ---: | ---: | ---: |
| KV pool / max concurrency / vision | **475,136 / 16 / on** | 450,560 / 8 / on | 262,144 / 1 / off |
| Decode prose / code / math, tok/s | **285 / 398 / 670** | 268 / 332 / 688 | 248 / 421 / 660 |
| Coding-agent decode, 8K / 32K / 100K, tok/s | **408 / 404 / 422** | 362 / 346 / 328 | 374 / 372 / 350 |
| Coding-agent time per step (all 30 turns) | **7.12 ms** | 8.15 ms | 8.26 ms |
| Prefill at 32K / 131K / 254K, tok/s | **29,222 / 27,840 / 24,704** | 23,516 / 22,792 / 20,621 | 11,361 / 11,795 / 11,235 |
| TTFT at 254K tokens | **10.29 s** | 12.33 s | 22.62 s |
| Concurrent decode (prose, 1,024 tok), 1 / 2 / 4 / 8 / 12 / 16, tok/s | **270 / 487 / 757 / 1,251 / 1,579 / 2,143** | 252 / 443 / 798 / 1,224 / — / — | — (C=1) |
| Depth decode (thinking off), 1K / 32K / 131K / 246K, tok/s | **268 / 250 / 253 / 220** | 253 / 252 / 227 / 211 | 221 / 219 / 200 / 181 |
| Needle retrieval (32K / 128K / 254K × 10/50/90%) | **9/9** (1.2 / 4.8 / 10.2 s) | 9/9 (1.5 / 5.9 / 12.3 s) | 9/9 (3.0 / 11.5 / 23.0 s) |
| GSM8K, first 200 test problems (temp 0, thinking) | **195/200 (97.5%)** in **24.0 s** (`C=16`) | 197/200 (98.5%) in 28.7 s | 197/200 (98.5%) |
| Stress peak VRAM / allocator retries | **31,994 MiB / 0** | 32,018 MiB / 0 | 31,602 MiB / 16 |

Notes:

- **Smoke checks ([smoke.jsonl](bench/hyperflare-v2/smoke.jsonl)):** 7/7 passed (`text_reasoning`, `thinking_off`, `stream`, `tool_call`, `tool_result_roundtrip`, `image`, `concurrent_requests`).
- **API checks ([api-checks.json](bench/hyperflare-v2/api-checks.json)):** `reasoning_effort` (`off`, `low`, `high`, `xhigh`) all answered correctly with monotonically increasing reasoning tokens (`0`, `18`, `31`, `155`). Two-image prompt (`red circle` + `blue square`) passed in `0.246 s` (`128` image tokens) and hit `169/169` `cached_tokens` on repeat. Six-turn 60K conversation reused `60,020–60,104` cached tokens on turns 2–6 in `0.043–0.053 s` each.
- **Stress ([stress.json](bench/hyperflare-v2/stress.json)):** Three distinct 250K–254K prompts passed 3/3 in `10.12–10.41 s` each. Three-turn 248K conversation passed 3/3 with turn 2 (`248,057` cached) and turn 3 (`248,088` cached) answering in `0.26 s` and `0.24 s`. The `long_output_238k` step completed cleanly with 94 tokens (stopped on its own with thinking off). Peak VRAM remained flat at `31,994 MiB` throughout.
- **Coding-agent decode ([agent.json](bench/hyperflare-v2/agent.json)):** Pooled `411.1 tok/s` (`407.2` median), `7.12 ms/step`, `2.91` median accept length across 30 turns (8K / 32K / 100K × 5 tasks × 2 repeats on `vllm 0.29 wheel, site-packages/vllm/v1`), up from `342.3 tok/s` (`8.15 ms/step`, `2.64` accept length) on Hyperflare v1.
- **GSM8K and holdout ([gsm8k.json](bench/hyperflare-v2/gsm8k.json), [holdout.json](bench/hyperflare-v2/holdout.json)):** `195/200` (`97.5%`) in `24.0 s` at `--parallel 16`, missing problems 12, 16, 119, 147, and 182 (the same five wording-interpretation cases seen across the `RadixArk` / SGLang runs; earlier runs on the same core scored `198/200` at `p=8` and `197/200` at `p=16`). All 20/20 math, code-tracing, and logic holdout problems passed in `11.7 s`.
- **Scope:** Smoke, needle, holdout, and GSM8K runs are synthetic checks, not full-context quality or long-agent reliability certification.
