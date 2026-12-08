# Validation, December 8, 2026

## Environment

| Item | Value |
| --- | --- |
| GPU | RTX 5090 32 GB (SM120), PCIe 4.0 x16, 32,607 MiB visible |
| Driver | 595.99.02 (CUDA 13.2) |
| Host | 125 GiB RAM, 24 CPU cores |
| Docker | 29.1.3 with NVIDIA Container Toolkit (`nvidia/cuda:13.2.1-devel-ubuntu24.04`) |
| Hyperflare v7 engine (default) | `NVIDIA/hyperflare-inference@60f01cb2` (`main`, incl. `#715`, `#726`, `#849`, `#851`) + PR `#736` (`bb64202f`) |
| Hyperflare v7 recipes (default) | `local-inference-lab/hyperflare-recipes@e7b4549d` (`main`, incl. merged `#166`, `#223`, `#226`, `#239`) + PR `#202` (`edf9e3da`) + `patches/nvfp4_kv_cache.py` |
| FlashInfer (v7 default) | `local-inference-lab/flashinfer@36048656` (`main`, incl. `#232`, `#246`, `#255`, `#272`) + `patches/nvfp4_kv_cache.py` |
| Hyperflare v6 engine | `NVIDIA/hyperflare-inference@cb038670` (`main`) + PR `#736` (`bb64202f`) |
| Hyperflare v6 recipes | `local-inference-lab/hyperflare-recipes@25492fac` (`main`) + PRs `#166` (`bd75cd50`) and `#202` (`b111f02f`) + `patches/nvfp4_kv_cache.py` |
| FlashInfer (v6) | `local-inference-lab/flashinfer@2041c6c4` (`main`) + `patches/nvfp4_kv_cache.py` |
| Model | `JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid@423a7ab1f0da3e3d2abbc70b5fa0db4c0c7210e7` |
| Draft | `RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` |
| KV cache format | Inline 144-byte NVFP4 (`KV_FORMAT=nvfp4`: block-16 E2M1 + E4M3 scales, no global scale, matching Qwen4 QAT) |

## Hyperflare v7 update (`bench/hyperflare-v7/` vs. `hyperflare-v6`)

Moved all three upstream repos to the recipes `main` `e7b4549d` lock set (Hyperflare `60f01cb2` + `#736`, FlashInfer `36048656`, recipes `e7b4549d` + `#202`), verified 4 targeted Rust unit tests for `#736` and `#851`, exported a fresh NVFP4-KV core (`66` CUDA graphs, `2,603` kernels in `1,749` modules, `496 MiB` capture pool), and ran the full qualification suite plus a paired 6-suite precision audit against `hyperflare-v6`.

- **Startup & VRAM (`#849`):** ELF64 cubin stack sizing lowered per-thread CUDA stack from `1,024 B` to **`128 B`** (`max 112 B`), and capture pool dropped `560 -> 496 MiB`. Loaded VRAM fell `24.46 -> 24.24 GiB`, expanding GPU KV cache from `851,968` (`13,312` pages, `66` snaps) to **`895,616` tokens (`13,994` pages, `69` snaps, `+5.1%`)**. Resident VRAM stayed flat at `32,030 MiB` across `254K` stress and `750K` needle runs (`0` retries).
- **Matched-prompt soaked `T=0` decode (`decode-t0.json` vs. `decode-t0-v6.json`):** prose `397.8` vs. `386.8 tok/s` (`5.85` vs. `5.99 ms/step`), code `435.7` vs. `409.9 tok/s` (`5.82` vs. `6.23 ms/step`), math `814.1` vs. `798.6 tok/s` (`5.82` vs. `6.44 ms/step`) — `-2.3%` to `-9.6%` lower step latency.
- **Serving & long context:** `smoke.py` `7/7`, `tool_code_eval.py` **`9/10`** (up from `8/10`), coding-agent decode **`501 / 465 / 432 tok/s`** (`463` pooled vs. `452`), `T=1` decode `345 / 580 / 867 tok/s`, prefill `29.8K` at `32K` / `26.6K` at `254K`, concurrency `370..2,320 tok/s` (`C=1..16`), depth decode `330 / 320 / 301 / 283 / 260 / 235 tok/s` (`1K..500K`), needle `9/9` (`32K–254K`) + `2/2` ultra-long (`500K` in `21.35 s`, `750K` in `36.02 s`), GSM8K-200 **`197/200 (98.5%)`** in **`22.0 s`**.
- **Paired precision audit (`precision-audit/v7_vs_v6_comparison_report.json`, `nvfp4_v7` vs. `nvfp4_v6`):**
  - Teacher-forced decode (`M <= 24`, 1,323 steps): mean KL `0.0596` (median `0.0054`), JSD `0.0133`, top-1 agreement **`93.05%`** (`97.33%` code, `93.33%` math), shared PPL Δ **`+0.70%`** (code **`-0.30%`**, prose **`-0.91%`**), ground-truth top-1 accuracy `76.8%` vs. `76.4%`.
  - 260-task hard suite: BFCL **`30/30`** vs. `30/30`, CRUXEval-O `90/100` canonical (**`93/100`** verified; 3 exact answers with tag/quote formatting) vs. `92/100`, MATH-500 L4–L5 **`97/100`** vs. `99/100`, AIME 2024 **`24/30`** (`24/24` finished, `0` wrong, `6` cap) vs. `24/30` (`1` wrong, `5` cap) — `241/260` canonical (**`244/260 = 93.8%`** verified) vs. `245/260` (`94.2%`).

## Export and startup (`bench/hyperflare-v6/`)

One-time `ignition export` (`KV_FORMAT=nvfp4`, `MAX_CONCURRENCY=16`, `PREFILL_CHUNK=4096`, `SPEC=dflash2`, `--mtp-draft-tokens 7 --online-mxfp8 --draft-head-quantization mxfp8`):

- Captured **66 serving CUDA graphs** (`2,725` kernels in `1,745` modules, `560 MiB` graph capture pool) for up to 16 concurrent requests.
- Cold `flare run` startup ([startup.txt](bench/hyperflare-v6/startup.txt)): `~15–20 s` (`7.4 s` GPU weights, `0.5 s` kernels, `0.7 s` execution, `8.0 s` PLE into RAM, `2.8 s` 28.0 GiB host prefix cache with **66,727 slots** and lossless CPU `ZKV1` compression, `0.9 s` HTTP server).
- GPU allocation: `23.1 GiB` weights (`24.46 GiB` loaded), `6.24 GiB` cache budget (`13,312` KV pages = **851,968 KV tokens**, `66` shared snapshot slots), `31,972 MiB` resident in `nvidia-smi`.

## Benchmarks (`bench/hyperflare-v6/` vs. `hyperflare-v5` FP8 KV)

Measured directly against the promoted NVFP4-KV core with `scripts/smoke.py`, `scripts/tool_code_eval.py`, `scripts/bench.py`, and `scripts/agentbench.py`. Earlier baselines are in [../2026-12-07](../2026-12-07/README.md), [../2026-12-06](../2026-12-06/README.md), [../2026-12-05](../2026-12-05/README.md), and [../2026-12-04](../2026-12-04/README.md).

| Measure | Hyperflare v6 (NVFP4 KV, Dec 8) | Hyperflare v5 (FP8 KV, Dec 7) |
| --- | ---: | ---: |
| GPU KV pool / max concurrency / vision | **851,968 / 16 / on** (`66` snaps) | 507,904 / 16 / on (`70` snaps) |
| Host DRAM prefix cache slots (`28 GiB`) | **66,727** | 43,176 |
| Decode prose / code / math, tok/s (`T=1`) | **362 / 490 / 853** | 367 / 536 / 922 |
| Deterministic `T=0` decode (`ms/step`) | **344 / 510 / 842** (`6.14 / 5.93 / 6.26 ms`) | — |
| Coding-agent decode, 8K / 32K / 100K, tok/s | **486 / 453 / 427** | 494 / 480 / 442 |
| Coding-agent pooled tok/s & step latency (30 turns) | **452 tok/s (`6.10 ms/step`)** | 468 tok/s (`6.20 ms/step`) |
| Prefill at 1K / 4K / 16K / 32K / 131K / 254K, tok/s | **21,009 / 27,300 / 29,969 / 30,315 / 28,793 / 26,796** | 17,758 / 26,505 / 29,306 / 29,939 / 28,702 / 26,789 |
| TTFT at 32K / 254K tokens | **1.08 s / 9.49 s** | 1.10 s / 9.49 s |
| Concurrent decode (prose, 1,024 tok), 1 / 2 / 4 / 8 / 12 / 16 | **426 / 559 / 965 / 1,488 / 1,909 / 2,331** | 353 / 589 / 935 / 1,452 / 1,867 / 2,414 |
| Depth decode (thinking off), 1K / 8K / 32K / 131K / 246K / 500K, tok/s | **335 / 333 / 285 / 281 / 270 / 230** | 333 / 336 / 322 / 287 / 259 / OOM |
| Needle retrieval (32K / 128K / 254K × 10/50/90%) | **9/9** (1.19 / 4.59 / 9.63 s) | 9/9 (1.21 / 4.60 / 10.02 s) |
| Ultra-long single-GPU needle (500K / 750K) | **500K in 21.5 s / 750K in 36.0 s** | OOM above 508K |
| Host-DRAM `ZKV1` eviction & restore (`532K` prefix) | **532,017 cached tokens restored in 2.08 s** (`0` codec/CRC errors) | — |
| GSM8K, first 200 test problems (temp 0, thinking, `C=16`) | **197/200 (98.5%)** in **22.6 s** | 196/200 (98.0%) in 28.6 s |
| Stress peak VRAM / allocator retries | **31,972 MiB / 0** | 32,022 MiB / 0 |

## Same-stack precision audit (`precision-audit/comparison_report.json`)

Paired audit of `nvfp4_v5` (inline NVFP4 KV) against `fp8_v5` (calibrated FP8 KV) on the exact same v5 weights and stack (`T=0`, `C=1` for logits/greedy):

- **Teacher-forced decode (`M <= 24`, 1,326 steps):** Mean KL `0.0812` (median `0.0065`), JSD `0.0163`, top-1 agreement **`91.48%`** (`96.89%` code, `93.78%` math), top-5 overlap `83.14%`, shared PPL Δ **`+0.38%`**, bounded PPL Δ **`-0.12%`** (code PPL Δ **`-1.08%`**).
- **260-task hard suite:**
  - Multi-turn BFCL tools & strict schema (`30`): **`30/30`** vs. `29/30` (`fp8_v5`)
  - CRUXEval-O Python tracing (`100`, `2K` cap): **`94/100`** vs. `91/100`
  - MATH-500 hard (`100`: 50 L4 + 50 L5, `8K` cap): **`97/100`** canonical (**`99/100`** hand-verified, `99/99` finished, `0` wrong; the 2 non-truncated canonical misses are exact LaTeX formatting equivalents) vs. `96/100` (`2` wrong)
  - AIME 2024 Olympiad (`30`, `16K` cap): **`24/30`** (`24/24` finished, `0` wrong, `6` cap) vs. `25/30` (`25/25` finished, `5` cap)
  - **Total:** **`245/260`** canonical (**`247/260 = 95.0%`** hand-verified) vs. `241/260` (`92.7%`) on `fp8_v5`.
- **Scope:** Smoke, needle, tool/code, GSM8K, and 260-task hard evaluations verify regression safety against the calibrated FP8 baseline on quantized weights; they are not unquantized BF16 equivalence or long-agent reliability certification.
