# Validation, December 6, 2026

## Environment

| Item | Value |
| --- | --- |
| GPU | RTX 5090 32 GB (SM120), PCIe 4.0 x16, 32,607 MiB visible |
| Driver | 595.99.02 (CUDA 13.2) |
| Host | 125 GiB RAM, 24 CPU cores |
| Docker | 29.1.3 with NVIDIA Container Toolkit (`nvidia/cuda:13.2.1-devel-ubuntu24.04`) |
| Hyperflare v4 engine (default) | `NVIDIA/hyperflare-inference@20560244` (`main`, incl. `#757`, `#759`) + PR `#736` (`bb64202f`) |
| Hyperflare v4 recipes (default) | `local-inference-lab/hyperflare-recipes@ad286977` (`main`, incl. `#167`, `#160`, `#203`, `#182`, `ae3b3a0`, `c9e2dba`) + PRs `#166` (`0adbc868`) and `#202` (`a78d2b4c`) |
| FlashInfer (v4 default) | `local-inference-lab/flashinfer@519d04bb` (`main` `ac91d92a`, incl. `#211`, `#234`, `#236`, `#241`, plus PR `#245`) |
| Model | `JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid@423a7ab1f0da3e3d2abbc70b5fa0db4c0c7210e7` |
| Draft | `RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` |

## Export and startup (`bench/hyperflare-v4/`)

One-time `ignition export` (`MAX_CONCURRENCY=16`, `PREFILL_CHUNK=4096`, `SPEC=dflash2`, `--mtp-draft-tokens 7 --online-mxfp8 --draft-head-quantization mxfp8`, default SM120 `nvfp4_decode_tc` and ragged packed verification):

- Captured **66 serving CUDA graphs** (`2,738` kernels in `1,801` modules, `582 MiB` graph capture pool; down from 107 graphs / `7,243` kernels / `602 MiB` on Dec 5) for up to 16 concurrent requests.
- Cold `flare run` startup ([startup.txt](bench/hyperflare-v4/startup.txt)): `29 s` total (`7.5 s` GPU weights, `0.5 s` kernels, `0.7 s` execution, `7.9 s` PLE into RAM, `3.5 s` 28.0 GiB host prefix cache with 43,176 slots and lossless CPU `ZKV1` compression, `0.9 s` HTTP server).
- GPU allocation: `23.1 GiB` weights (`24.48 GiB` loaded), `6.25 GiB` cache budget (`7,872` KV pages = **503,808 KV tokens**, `69` shared snapshot slots), `32,004 MiB` resident in `nvidia-smi`.

## Benchmarks (`bench/hyperflare-v4/` vs `hyperflare-v3`, `v2`, and Dec 4 SGLang)

Measured directly against `http://127.0.0.1:8041` with `scripts/smoke.py`, `scripts/tool_code_eval.py`, `scripts/bench.py`, and `scripts/agentbench.py`. Earlier baselines are in [../2026-12-05](../2026-12-05/README.md) and [../2026-12-04](../2026-12-04/README.md).

| Measure | Hyperflare v4 (Dec 6) | Hyperflare v3 (Dec 5) | Hyperflare v2 (W4A16) | Patched SGLang (Dec 4) |
| --- | ---: | ---: | ---: | ---: |
| KV pool / max concurrency / vision | **503,808 / 16 / on** | 479,232 / 16 / on | 475,136 / 16 / on | 262,144 / 1 / off |
| Decode prose / code / math, tok/s | **360 / 449 / 814** | 320 / 417 / 737 | 285 / 398 / 670 | 248 / 421 / 660 |
| Coding-agent decode, 8K / 32K / 100K, tok/s | **472 / 447 / 425** | 426 / 400 / 562 | 408 / 404 / 422 | 374 / 372 / 350 |
| Coding-agent pooled tok/s & step latency (30 turns) | **444 tok/s (`6.10 ms`)** | 491 tok/s (`6.53 ms`) | 411 tok/s (`7.12 ms`) | 365 tok/s (`8.26 ms`) |
| Prefill at 32K / 131K / 254K, tok/s | **29,940 / 28,800 / 26,803** | 29,867 / 28,369 / 25,198 | 29,222 / 27,840 / 24,704 | 11,361 / 11,795 / 11,235 |
| TTFT at 254K tokens | **9.48 s** | 10.09 s | 10.29 s | 22.62 s |
| Concurrent decode (prose, 1,024 tok), 1 / 2 / 4 / 8 / 12 / 16 | **397 / 568 / 862 / 1,330 / 1,811 / 2,206** | 310 / 551 / 859 / 1,366 / 1,769 / 2,173 | 270 / 487 / 757 / 1,251 / 1,579 / 2,143 | — (C=1) |
| Depth decode (thinking off), 1K / 8K / 32K / 131K / 246K, tok/s | **346 / 330 / 325 / 281 / 272** | 309 / 305 / 288 / 277 / 257 | 268 / 255 / 250 / 253 / 220 | 221 / — / 219 / 200 / 181 |
| Needle retrieval (32K / 128K / 254K × 10/50/90%) | **9/9** (1.20 / 4.62 / 9.97 s) | 9/9 (1.2 / 4.7 / 10.1 s) | 9/9 (1.2 / 4.8 / 10.2 s) | 9/9 (3.0 / 11.5 / 23.0 s) |
| GSM8K, first 200 test problems (temp 0, thinking) | **197/200 (98.5%)** in **25.2 s** | 197/200 (98.5%) in 19.5 s | 195/200 (97.5%) in 24.0 s | 197/200 (98.5%) |
| Stress peak VRAM / allocator retries | **32,004 MiB / 0** | 32,032 MiB / 0 | 31,994 MiB / 0 | 31,602 MiB / 16 |

Notes (`hyperflare-v4`):

- **Smoke checks ([smoke.jsonl](bench/hyperflare-v4/smoke.jsonl)):** 7/7 passed (`text_reasoning`, `thinking_off`, `stream`, `tool_call`, `tool_result_roundtrip`, `image`, `concurrent`). Opt-in `FLARE_RESPONSE_METRICS=1` verified (`time_to_first_token_ms` and `mean_itl_ms` returned).
- **API checks ([api-checks.json](bench/hyperflare-v4/api-checks.json)):** `reasoning_effort` (`off`, `low`, `high`, `xhigh`) all answered correctly; two-image prompt (`red circle, blue square`) passed and hit `162/162` `cached_tokens` on repeat.
- **Tool-calling & static code suite ([tool-code.json](bench/hyperflare-v4/tool-code.json)):** 9/10 passed at `temperature=0.0` (all 6 tool/schema checks and 3/4 code checks passed; `code_ml_vram_calc` exhausted its 512-token output budget during reasoning).
- **Stress ([stress.json](bench/hyperflare-v4/stress.json)):** Three distinct 250K–254K prompts passed 3/3 in `10.04–10.18 s` each. Three-turn 248K conversation passed 3/3 with turn 2 (`248,057` cached) and turn 3 (`248,088` cached) answering in `0.38 s` and `0.25 s`. The `long_output_238k` step completed cleanly in `9.24 s`. Peak VRAM remained flat at `32,004 MiB` throughout.
- **Coding-agent decode ([agent.json](bench/hyperflare-v4/agent.json)):** Pooled `443.8 tok/s` (`419.0` median), **6.10 ms/step** (down from `6.49 ms` / `6.53 ms` in v3), `2.71` pooled (`2.52` median) accept length across 30 turns (`8K / 32K / 100K × 5 tasks × 2 repeats` on `vllm 0.29 wheel, site-packages/vllm/v1`). The lower pooled tok/s relative to v3 reflects `T=1.0` sampling accept-length variance (`2.71` vs `3.21`); per-step latency improved by `6.0%`.
- **GSM8K ([gsm8k.json](bench/hyperflare-v4/gsm8k.json)):** `197/200` (`98.5%`) in `25.2 s` at `--parallel 16`, missing only problems 12, 147, and 182.
- **Scope:** Smoke, needle, tool/code, and GSM8K runs are synthetic checks, not full-context quality or long-agent reliability certification.
