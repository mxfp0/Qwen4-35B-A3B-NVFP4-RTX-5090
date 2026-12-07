# Validation, December 7, 2026

## Environment

| Item | Value |
| --- | --- |
| GPU | RTX 5090 32 GB (SM120), PCIe 4.0 x16, 32,607 MiB visible |
| Driver | 595.99.02 (CUDA 13.2) |
| Host | 125 GiB RAM, 24 CPU cores |
| Docker | 29.1.3 with NVIDIA Container Toolkit (`nvidia/cuda:13.2.1-devel-ubuntu24.04`) |
| Hyperflare v5 engine (default) | `NVIDIA/hyperflare-inference@cb038670` (`main`, incl. `#757`, `#759`, `#791`, `#802`, `#808`, `#812`, `#814`) + PR `#736` (`bb64202f`) |
| Hyperflare v5 recipes (default) | `local-inference-lab/hyperflare-recipes@25492fac` (`main`, incl. `#108`, `#164`, `#206`, `#209`, `#215`) + PRs `#166` (`bd75cd50`) and `#202` (`b111f02f`) |
| FlashInfer (v5 default) | `local-inference-lab/flashinfer@2041c6c4` (`main`, incl. `#229`, `#245` merged unchanged, `#249`) |
| Model | `JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid@423a7ab1f0da3e3d2abbc70b5fa0db4c0c7210e7` |
| Draft | `RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` |

## Export and startup (`bench/hyperflare-v5/`)

One-time `ignition export` (`MAX_CONCURRENCY=16`, `PREFILL_CHUNK=4096`, `SPEC=dflash2`, `--mtp-draft-tokens 7 --online-mxfp8 --draft-head-quantization mxfp8`, default SM120 `nvfp4_decode_tc` and ragged packed verification):

- Captured **66 serving CUDA graphs** (`2,606` kernels in `1,752` modules, `560 MiB` graph capture pool; down from `2,738` kernels / `1,801` modules / `582 MiB` pool on Dec 6) for up to 16 concurrent requests.
- Cold `flare run` startup ([startup.txt](bench/hyperflare-v5/startup.txt)): `27 s` total (`7.3 s` GPU weights, `0.5 s` kernels, `0.7 s` execution, `7.8 s` PLE into RAM, `2.9 s` 28.0 GiB host prefix cache with 43,176 slots and lossless CPU `ZKV1` compression, `0.9 s` HTTP server).
- GPU allocation: `23.1 GiB` weights (`24.46 GiB` loaded), `6.28 GiB` cache budget (`7,936` KV pages = **507,904 KV tokens**, `70` shared snapshot slots), `32,022 MiB` resident in `nvidia-smi`.

## Benchmarks (`bench/hyperflare-v5/` vs `hyperflare-v4` and `v3`)

Measured directly against `http://127.0.0.1:8041` with `scripts/smoke.py`, `scripts/tool_code_eval.py`, `scripts/bench.py`, and `scripts/agentbench.py`. Earlier baselines are in [../2026-12-06](../2026-12-06/README.md), [../2026-12-05](../2026-12-05/README.md), and [../2026-12-04](../2026-12-04/README.md).

| Measure | Hyperflare v5 (Dec 7) | Hyperflare v4 (Dec 6) | Hyperflare v3 (Dec 5) |
| --- | ---: | ---: | ---: |
| KV pool / max concurrency / vision | **507,904 / 16 / on** | 503,808 / 16 / on | 479,232 / 16 / on |
| Decode prose / code / math, tok/s | **367 / 536 / 922** | 360 / 449 / 814 | 320 / 417 / 737 |
| Coding-agent decode, 8K / 32K / 100K, tok/s | **494 / 480 / 442** | 472 / 447 / 425 | 426 / 400 / 562 |
| Coding-agent pooled tok/s & step latency (30 turns) | **468 tok/s (`6.20 ms`)** | 444 tok/s (`6.10 ms`) | 491 tok/s (`6.53 ms`) |
| Prefill at 4K / 16K / 32K / 131K / 254K, tok/s | **26,505 / 29,306 / 29,939 / 28,702 / 26,789** | 24,697 / 28,695 / 29,940 / 28,800 / 26,803 | 24,578 / 28,605 / 29,867 / 28,369 / 25,198 |
| TTFT at 254K tokens | **9.49 s** | 9.48 s | 10.09 s |
| Concurrent decode (prose, 1,024 tok), 1 / 2 / 4 / 8 / 12 / 16 | **353 / 589 / 935 / 1,452 / 1,867 / 2,414** | 397 / 568 / 862 / 1,330 / 1,811 / 2,206 | 310 / 551 / 859 / 1,366 / 1,769 / 2,173 |
| Depth decode (thinking off), 1K / 8K / 32K / 131K / 246K, tok/s | **333 / 336 / 322 / 287 / 259** | 346 / 330 / 325 / 281 / 272 | 309 / 305 / 288 / 277 / 257 |
| Needle retrieval (32K / 128K / 254K × 10/50/90%) | **9/9** (1.21 / 4.60 / 10.02 s) | 9/9 (1.20 / 4.62 / 9.97 s) | 9/9 (1.2 / 4.7 / 10.1 s) |
| GSM8K, first 200 test problems (temp 0, thinking) | **196/200 (98.0%)** in **28.6 s** | 197/200 (98.5%) in 25.2 s | 197/200 (98.5%) in 19.5 s |
| Stress peak VRAM / allocator retries | **32,022 MiB / 0** | 32,004 MiB / 0 | 32,032 MiB / 0 |

Notes (`hyperflare-v5`):

- **Smoke checks ([smoke.jsonl](bench/hyperflare-v5/smoke.jsonl)):** 7/7 passed (`text_reasoning`, `thinking_off`, `stream`, `tool_call`, `tool_result_roundtrip`, `image`, `concurrent`).
- **API checks ([api-checks.json](bench/hyperflare-v5/api-checks.json)):** `reasoning_effort` (`off`, `low`, `high`, `xhigh`) all answered correctly; two-image prompt (`Red circle, blue square.`) passed and hit `166/166` `cached_tokens` on repeat; opt-in `FLARE_RESPONSE_METRICS=1` returned `time_to_first_token_ms` and `mean_itl_ms`; Hyperflare `#814` strict JSON schema + `stop` string (`["STOP"]`) stopped cleanly with `finish_reason: "stop"`.
- **Tool-calling & static code suite ([tool-code.json](bench/hyperflare-v5/tool-code.json)):** 8/10 passed at `temperature=0.0` (all 5 tool-calling/roundtrip checks and 3/4 code checks passed; `json_schema_code_review` emitted valid schema JSON with `"symbol": "ZeroDivisionError"` rather than `"avg"`, and `code_ml_vram_calc` exhausted its 512-token output budget during reasoning as in v4).
- **Stress ([stress.json](bench/hyperflare-v5/stress.json)):** Three distinct 250K–254K prompts passed 3/3 in `10.03–10.17 s` each. Three-turn 248K conversation passed 3/3 with turn 2 (`248,057` cached) and turn 3 (`248,088` cached) answering in `0.68 s` and `0.21 s`. The `long_output_238k` step completed cleanly in `9.08 s`. Peak VRAM remained flat at `32,022 MiB` throughout.
- **Coding-agent decode ([agent.json](bench/hyperflare-v5/agent.json)):** Pooled `468.1 tok/s` (`442.5` median), `6.20 ms/step`, `2.90` pooled (`2.75` median) accept length across 30 turns (`8K / 32K / 100K × 5 tasks × 2 repeats` on `vllm 0.29 wheel, site-packages/vllm/v1`).
- **GSM8K ([gsm8k.json](bench/hyperflare-v5/gsm8k.json)):** `196/200` (`98.0%`) in `28.6 s` at `--parallel 16`, missing problems 12, 61, 119, and 147.
- **Scope:** Smoke, needle, tool/code, and GSM8K runs are synthetic checks, not full-context quality or long-agent reliability certification.
