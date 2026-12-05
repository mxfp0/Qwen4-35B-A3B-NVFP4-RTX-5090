# Validation, December 5, 2026

## Environment

| Item | Value |
| --- | --- |
| GPU | RTX 5090 32 GB (SM120), PCIe 4.0 x16, 32,607 MiB visible |
| Driver | 595.99.02 (CUDA 13.2) |
| Host | 125 GiB RAM, 24 CPU cores |
| Docker | 29.1.3 with NVIDIA Container Toolkit (`nvidia/cuda:13.2.1-devel-ubuntu24.04`) |
| Hyperflare v3 engine (default) | `NVIDIA/hyperflare-inference@7e8da3b6` (`v0.6.2` + PRs `#732`, `#734`, `#742`, `#746`, `#749`) + PR `#736` (`644d34dd`) |
| Hyperflare v3 recipes (default) | `local-inference-lab/hyperflare-recipes` PRs `#167` (`3b19a3e0`), `#160` (`08435fce`), `#166` (`1ded66db`), `#170` (`a81105a5`) |
| FlashInfer (v3 default) | `local-inference-lab/flashinfer@fe69d2ee71` (PRs `#230`, `#218`, `#214`) |
| Model (v2/v3 default) | `JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid@423a7ab1f0da3e3d2abbc70b5fa0db4c0c7210e7` |
| Model (v1 baseline) | `RadixArk/Qwen4-35B-A3B-NVFP4@7d83fac3c8f038eebf69d6373e332853fb5001a7` |
| Draft | `RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` |

## Export and startup (`bench/hyperflare-v3/`)

One-time `ignition export` (`MAX_CONCURRENCY=16`, `PREFILL_CHUNK=4096`, `SPEC=dflash2`, `--mtp-draft-tokens 7 --mtp-only --online-mxfp8 --draft-head-quantization mxfp8`, default SM120 `nvfp4_decode_tc`):

- Captured 107 serving CUDA graphs (`7,243` kernels, `602 MiB` graph capture pool) for up to 16 concurrent requests.
- Cold `flare run` startup ([startup.txt](bench/hyperflare-v3/startup.txt)): `23.8–30.4 s` total (`7.4 s` GPU weights, `1.0 s` kernels, `1.4 s` execution, `8.3 s` PLE into RAM, `2.9 s` 28.0 GiB host prefix cache with 43,176 slots and lossless CPU `ZKV1` compression, `0.9 s` HTTP server).
- GPU allocation: `23.1 GiB` weights (`24.73 GiB` loaded), `5.97 GiB` cache budget (`7,488` KV pages = **479,232 KV tokens**, `66` shared snapshot slots), `32,032 MiB` resident in `nvidia-smi`.

## Benchmarks (`bench/hyperflare-v3/` vs `hyperflare-v2`, `v1`, and Dec 4 SGLang)

Measured directly against `http://127.0.0.1:8041` with `scripts/smoke.py`, `scripts/tool_code_eval.py`, `scripts/bench.py`, and `scripts/agentbench.py`. December 4 SGLang baselines are in [../2026-12-04](../2026-12-04/README.md).

| Measure | Hyperflare v3 (default) | Hyperflare v2 (W4A16) | Hyperflare v1 (RadixArk) | Patched SGLang (Dec 4) |
| --- | ---: | ---: | ---: | ---: |
| KV pool / max concurrency / vision | **479,232 / 16 / on** | 475,136 / 16 / on | 450,560 / 8 / on | 262,144 / 1 / off |
| Decode prose / code / math, tok/s | **320 / 417 / 737** | 285 / 398 / 670 | 268 / 332 / 688 | 248 / 421 / 660 |
| Coding-agent decode, 8K / 32K / 100K, tok/s | **426 / 400 / 562** | 408 / 404 / 422 | 362 / 346 / 328 | 374 / 372 / 350 |
| Coding-agent pooled tok/s & step latency (30 turns) | **491 tok/s (`6.53 ms`)** | 411 tok/s (`7.12 ms`) | 342 tok/s (`8.15 ms`) | 365 tok/s (`8.26 ms`) |
| Prefill at 32K / 131K / 254K, tok/s | **29,867 / 28,369 / 25,198** | 29,222 / 27,840 / 24,704 | 23,516 / 22,792 / 20,621 | 11,361 / 11,795 / 11,235 |
| TTFT at 254K tokens | **10.09 s** | 10.29 s | 12.33 s | 22.62 s |
| Concurrent decode (prose, 1,024 tok), 1 / 2 / 4 / 8 / 12 / 16 | **310 / 551 / 859 / 1,366 / 1,769 / 2,173** | 270 / 487 / 757 / 1,251 / 1,579 / 2,143 | 252 / 443 / 798 / 1,224 / — / — | — (C=1) |
| Depth decode (thinking off), 1K / 32K / 131K / 246K, tok/s | **309 / 288 / 277 / 257** | 268 / 250 / 253 / 220 | 253 / 252 / 227 / 211 | 221 / 219 / 200 / 181 |
| Needle retrieval (32K / 128K / 254K × 10/50/90%) | **9/9** (1.2 / 4.7 / 10.1 s) | 9/9 (1.2 / 4.8 / 10.2 s) | 9/9 (1.5 / 5.9 / 12.3 s) | 9/9 (3.0 / 11.5 / 23.0 s) |
| GSM8K, first 200 test problems (temp 0, thinking) | **197/200 (98.5%)** in **19.5 s** | 195/200 (97.5%) in 24.0 s | 197/200 (98.5%) in 28.7 s | 197/200 (98.5%) |
| Holdout (20) / Tool+Code eval (10) | **20/20 / 10/10** | 20/20 / — | 20/20 / — | — |
| Stress peak VRAM / allocator retries | **32,032 MiB / 0** | 31,994 MiB / 0 | 32,018 MiB / 0 | 31,602 MiB / 16 |

Notes (`hyperflare-v3`):

- **Smoke checks ([smoke.jsonl](bench/hyperflare-v3/smoke.jsonl)):** 7/7 passed (`text_reasoning`, `thinking_off`, `stream`, `tool_call`, `tool_result_roundtrip`, `image`, `concurrent_requests`).
- **API checks ([api-checks.json](bench/hyperflare-v3/api-checks.json)):** `reasoning_effort` (`off`, `low`, `high`, `xhigh`) all answered correctly; two-image prompt (`red circle` + `blue square`) passed and hit `169/169` `cached_tokens` on repeat; six-turn 60K conversation reused `60,020–60,104` cached tokens on turns 2–6.
- **Tool-calling & static code suite ([tool-code.json](bench/hyperflare-v3/tool-code.json)):** 10/10 passed at `temperature=0.0` (`tool_exact_read_lines`, `tool_typed_enum_bool`, `tool_parallel_two_calls`, `tool_abstain_arithmetic`, `tool_multiturn_roundtrip`, `json_schema_code_review`, `code_cuda_off_by_one`, `code_python_mutable_default`, `code_rust_trace_exact`, `code_ml_vram_calc`).
- **Stress ([stress.json](bench/hyperflare-v3/stress.json)):** Three distinct 250K–254K prompts passed 3/3 in `10.10–10.33 s` each. Three-turn 248K conversation passed 3/3 with turn 2 (`248,057` cached) and turn 3 (`248,088` cached) answering in `0.24 s` and `0.21 s`. The `long_output_238k` step completed cleanly with 287 tokens. Peak VRAM remained flat at `32,032 MiB` throughout.
- **Coding-agent decode ([agent.json](bench/hyperflare-v3/agent.json)):** Pooled `491.4 tok/s` (`422.9` median), `6.53 ms/step`, `3.21` pooled (`2.70` median) accept length across 30 turns (`8K / 32K / 100K × 5 tasks × 2 repeats` on `vllm 0.29 wheel, site-packages/vllm/v1`).
- **GSM8K and holdout ([gsm8k.json](bench/hyperflare-v3/gsm8k.json), [holdout.json](bench/hyperflare-v3/holdout.json)):** `197/200` (`98.5%`) in `19.53 s` at `--parallel 16`, missing only problems 12, 119, and 147 (three of the five ambiguous wording-interpretation cases seen across all checkpoints/runtimes). All 20/20 math, code-tracing, and logic holdout problems passed.
- **Scope:** Smoke, needle, tool/code, holdout, and GSM8K runs are synthetic checks, not full-context quality or long-agent reliability certification.
