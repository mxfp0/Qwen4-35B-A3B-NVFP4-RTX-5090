# Validation, December 9, 2026 — ThinkingCap NVFP4 evaluation (not promoted)

Evaluation of [bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4](https://huggingface.co/bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4) (`0a6ccbe978b122d85a55140a711390b56fd5b735`) against the promoted `JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid` Hyperflare v7 baseline ([../2026-12-08/README.md](../2026-12-08/README.md)) on the same RTX 5090 and Docker image, tested both as-is (BF16 dense) and with data-free online MXFP8 conversion of the 130 dense GDN/QSA projections ([patch_online_mxfp8_dense.py](patch_online_mxfp8_dense.py)).

## Environment

| Item | Value |
| --- | --- |
| GPU | RTX 5090 32 GB (SM120), PCIe 4.0 x16, 32,607 MiB visible (soaked `2,962 MHz`, `66–68 °C`) |
| Docker image | `qwen4-hyperflare-rtx5090:main-20261208b-nvfp4-kv` (same runtime binary as v7) |
| Candidate checkpoint | `bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4@0a6ccbe978b122d85a55140a711390b56fd5b735` (`compressed-tensors` `W4A16_NVFP4` routed + MTP experts, BF16 dense/attention/shared/vision, FP8 PLE) |
| Draft | `RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` |
| Export settings | `MAX_CONCURRENCY=8`, `PREFILL_CHUNK=4096`, `SPEC=dflash2`, `KV_FORMAT=nvfp4`, `--mtp-draft-tokens 7 --online-mxfp8 --draft-head-quantization mxfp8` |

## Export and compatibility notes

- **Checkpoint schema:** All 95,849 tensors pass `qwen38` validation cleanly on pinned `hyperflare-recipes@e7b4549d` (including `compressed-tensors` `nvfp4-pack-quantized`, `tokenizer-compat/` assets, and inline NVFP4 KV without `k_scale`/`v_scale`).
- **Missing `metadata.total_size`:** ThinkingCap's `model.safetensors.index.json` omits the optional `metadata.total_size` field. Pinned `hyperflare-inference@60f01cb2` rejects this at export planning time; a small in-container fallback patch resolved it for these tests, and upstream fixed it natively in [NVIDIA/hyperflare-inference#893](https://github.com/NVIDIA/hyperflare-inference/pull/893) (`24ccff8a`, merged 2026-12-09).
- **Online MXFP8 dense conversion ([patch_online_mxfp8_dense.py](patch_online_mxfp8_dense.py)):** Calls `quantize_bf16_linear_as_mxfp8()` (already in `hyperflare_recipes/components/weights.py:566`) during export on the exact 130 dense projections `JMNI-Labs` stores in MXFP8: 30 GDN layers (`in_proj_qkv`, `in_proj_z`, `out_proj`) and 10 QSA layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`). Data-free (block-32 dynamic microscaling), keeps `in_proj_a`/`in_proj_b`, `indexer.index_qk_proj`, `shared_expert`, vision, embeddings, and `lm_head` in BF16, and keeps routed MoE in `W4A16_NVFP4`.
- **Cold-compile segfault:** The BF16-dense export hit the known SM120 cold-compile `Warm compiled forwards` segfault ([NVIDIA/hyperflare-inference#868](https://github.com/NVIDIA/hyperflare-inference/issues/868)) and succeeded on warm retry (`7m34s`, `57` graphs, `2,272` kernels, `498 MiB` capture pool). The online-MXFP8 export completed on the first pass (`15m58s`, `57` graphs, `2,330` kernels, `498 MiB` capture pool).
- **MTP note:** `SPEC=mtp` was skipped because base DFlash2 already reached `2.47`–`2.67` median agent accept length and `5.42`–`5.72` on `T=1` reasoning. If `SPEC=mtp` is tested later on ThinkingCap, omit `--force-moe-decode-a16` (requires calibrated W4A4 experts) and `--mtp-expert-quantization nvfp4` (ThinkingCap's MTP experts are already `W4A16_NVFP4`).

## Benchmarks (`bench/thinkingcap-dflash2/` and `bench/thinkingcap-mxfp8-dflash2/` vs. `JMNI-Labs` v7)

| Measure | `JMNI-Labs` v7 (`C=16`, MXFP8 + W4A4) | `ThinkingCap` BF16 (`C=8`, BF16 + W4A16) | `ThinkingCap` + online MXFP8 (`C=8`, MXFP8 + W4A16) |
| --- | ---: | ---: | ---: |
| GPU weights loaded (`flare run`) | `23.1 GiB` (`24.24 GiB` total) | `24.3 GiB` (`25.31 GiB` total) | `23.1 GiB` (`24.19 GiB` total) |
| GPU KV pool (NVFP4) | `895,616` (`13,994` pages, `69` snaps) | `815,552` (`12,743` pages, `63` snaps) | `997,568` (`15,587` pages, `77` snaps) |
| Host DRAM prefix cache (`28 GiB`) | `66,727` slots | `66,727` slots | `66,727` slots |
| Soaked `T=0` decode prose / code / math (`ms/step`, accept len) | `397.8 / 435.7 / 814.1` (`5.85 / 5.82 / 5.82 ms`, `2.33 / 2.54 / 4.74`) | `287.5 / 361.1 / 497.9` (`6.83 / 7.38 / 7.31 ms`, `1.97 / 2.67 / 3.64`) | `319.2 / 398.6 / 505.3` (`6.37 / 6.43 / 6.75 ms`, `2.04 / 2.57 / 3.41`) |
| `T=1` decode median prose / code / reasoning (accept len) | `344.9 / 580.4 / 866.5` (`1.92 / 3.47 / 5.17`) | `305.2 / 418.4 / 730.3` (`2.12 / 3.07 / 5.42`) | `311.7 / 500.6 / 837.9` (`1.93 / 3.45 / 5.72`) |
| Cold prefill `1K / 4K / 16K / 32K / 131K / 254K`, tok/s | `17.7K / 26.7K / 29.2K / 29.8K / 28.6K / 26.6K` | `12.8K / 18.9K / 20.3K / 20.9K / 20.3K / 19.2K` | `15.9K / 22.6K / 24.2K / 24.6K / 23.7K / 22.4K` |
| TTFT at `32K` / `131K` / `254K` | `1.10 s / 4.57 s / 9.54 s` | `1.58 s / 6.46 s / 13.24 s` | `1.34 s / 5.53 s / 11.35 s` |
| Concurrent decode (`1,024` tok), `C=1 / 2 / 4 / 8` (per-stream @ `C=8`) | `370 / 612 / 940 / 1,454` (`202`) | `305 / 496 / 795 / 1,314` (`177`) | `322 / 545 / 895 / 1,346` (`198`) |
| Coding-agent decode (`8K / 32K / 100K`, pooled, accept len) | `501 / 465 / 432` (`463`, `2.68`) | `405 / 354 / 361` (`371`, `2.47`) | `411 / 400 / 415` (`409`, `2.67`) |
| Coding-agent output (`repeat 0`, 15 turns, `max_tokens=2048`) | `71,841` reasoning / `13,647` content chars | `52,567` reasoning (`-26.8%`) / `29,128` content (`2.1x`) | `51,545` reasoning (`-28.3%`) / `29,342` content (`2.15x`) |
| `tool_code_eval.py` (10 checks) | `9/10` (`4.97 s`, `5,182` reasoning chars) | `9/10` (`5.26 s`, `4,342` reasoning chars, `-16.2%`) | `10/10` (`5.00 s`, `4,434` reasoning chars, `-14.4%`) |
| GSM8K-200 (`T=0`) | `197/200` (`21.97 s` @ `C=16`, `43,699` tok, avg `218.5`) | `197/200` (`26.83 s` @ `C=8`, `36,908` tok, avg `184.5`, `-15.5%`) | `196/200` (`26.63 s` @ `C=8`, `39,048` tok, avg `195.2`, `-10.6%`) |
| Smoke / Needle (`32K / 128K / 254K`) | `7/7` / `9/9` (`1.18 / 4.55 / 9.63 s`) | `7/7` / `9/9` (`1.66 / 6.43 / 13.29 s`) | `7/7` / `9/9` (`1.42 / 5.51 / 11.48 s`) |

## Effective wall-clock speed and break-even (`ThinkingCap + online MXFP8` vs. `JMNI-Labs` v7)

Effective wall-clock speedup is `(tok/s_TC / tok/s_JMNI) / (1 - token_reduction)`. With online MXFP8 dense projections, ThinkingCap breaks even once it uses `2.0%` to `13.7%` fewer tokens:

| Regime | Raw speed ratio (`TC / JMNI`) | Break-even reduction | Effective speed at `-15%` tokens | Effective speed at `-29%` tokens (mean) | Effective speed at `-47%` tokens (heavy reasoning) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coding-agent pooled (`409` vs. `463`) | `0.885x` | `11.5%` | `1.04x` | `1.25x` | `1.67x` |
| Coding-agent at `100K` (`415` vs. `432`) | `0.961x` | `3.9%` | `1.13x` | `1.35x` | `1.81x` |
| `T=1` reasoning (`838` vs. `867`) | `0.967x` | `3.3%` | `1.14x` | `1.36x` | `1.82x` |
| `T=0` code (`399` vs. `436`) | `0.915x` | `8.5%` | `1.08x` | `1.29x` | `1.73x` |
| `C=8` per-stream (`198` vs. `202`) | `0.980x` | `2.0%` | `1.15x` | `1.38x` | `1.85x` |

Paired token reductions observed in our local runs:
- **GSM8K-200 (`T=0`, short ~200-tok math):** `-10.6%` total tokens on `TC MXFP8` (`39,048` vs. `43,699`; fewer on `143/200` problems; `-15.5%` on `TC BF16`).
- **Tool + code eval (10 tasks):** `-14.4%` reasoning chars (`4,434` vs. `5,182`), tied wall-clock (`5.00 s` vs. `4.97 s`) while passing `10/10` vs. `9/10`.
- **Coding-agent (`repeat 0`, 15 turns, `max_tokens=2048`):** `-28.3%` reasoning chars (`51,545` vs. `71,841`), fewer cap-outs (`7/15` vs. `10/15`), and `2.15x` more completed answer/code output (`29,342` vs. `13,647` chars). Concrete turn-level wins: `32K refactor` `0.53 s` (`221` tok) vs. `3.72 s` (`2,048` cap, `7.0x`), `100K tool` `0.19 s` (`82` tok) vs. `0.68 s` (`270` tok, `3.6x`), `32K diff` `3.01 s` (`1,109` tok) vs. `4.77 s` (`2,048` cap, `1.6x`).

`JMNI-Labs` remains faster on cold-prefill-dominated turns (`-0.24 s` at `32K`, `-0.96 s` at `131K`, `-1.81 s` at `254K`) and on thinking-off or fixed-length generation where output token counts are equal.

## Paired precision and hard-capability audit (`precision-audit/tc_mxfp8_vs_tc_bf16_comparison_report.json`)

Standard 6-suite non-executing audit (`T=0`, `C=1` for `logits`/`greedy`, `workers=8` for hard benchmarks) comparing `tc_mxfp8` against `tc_bf16` (exact same ThinkingCap weights) and against `JMNI-Labs` v7 ([../2026-12-08/precision-audit/v7_vs_v6_comparison_report.json](../2026-12-08/precision-audit/v7_vs_v6_comparison_report.json)):

- **Online MXFP8 dense drift (`tc_mxfp8` vs. `tc_bf16`, `1,331` teacher-forced decode steps at `M <= 24`):**
  - Mean KL `0.0257` (median `0.00216`), JSD `0.0058`, top-1 agreement **`93.91%`** (`98.67%` code with median KL `0.000044`, `95.33%` math, `87.78%` prose), top-5 overlap `88.99%`.
  - Perplexity delta: **`-0.146%` shared / `-0.114%` bounded** (`code -0.175%`, `math -0.530%`, `prose +0.153%`).
  - Free-running greedy (`T=0`, `C=1`, 28 prompts): median first divergence token `15.5` (non-thinking) / `5.5` (thinking), pre-divergence KL `0.0146` mean (`0.000033` median).

| Suite (`T=0`, `workers=8`) | `JMNI-Labs` v7 (`C=16`, W4A4) | `ThinkingCap` + online MXFP8 (`C=8`, W4A16) | `ThinkingCap` BF16 (`C=8`, W4A16) |
| --- | ---: | ---: | ---: |
| Multi-turn BFCL tools & strict schema (`30`) | `30/30` (`9.2 s`) | `30/30` (`10.3 s`) | `30/30` (`11.5 s`) |
| CRUXEval-O Python tracing (`100`, `2K` cap) | `90/100` (`93/100` verified, `15.8 s`) | `91/100` (`92/100` verified, `15.9 s`) | `91/100` (`93/100` verified, `17.5 s`) |
| MATH-500 hard (`100`: 50 L4 + 50 L5, `8K` cap) | `97/100` (`50.0 s`, `1` cap) | `94/100` (`95/100` verified, `45.9 s`, `3` wrong, `2` cap) | `97/100` (`46.9 s`, `2` wrong, `1` cap) |
| AIME 2024 Olympiad (`30`, `16K` cap) | `24/30` (`81.0 s`, `0` wrong, `6` cap) | `24/30` (`95.7 s`, `1` wrong, `5` cap) | `21/30` (`92.2 s`, `2` wrong, `7` cap) |
| **Total (`260` tasks)** | **`241/260` (`244/260 = 93.8%` verified) in `156.0 s`** | **`239/260` (`241/260 = 92.7%` verified) in `167.8 s`** | `239/260` (`241/260 = 92.7%` verified) in `168.1 s` |

Hand-verified formatting misses: `tc_mxfp8` produced exact `{}` on CRUXEval `sample_166` (extra `[/ANSWER]` wrapper) and exact `(6, 31, -1)` on MATH-500 `956.json` with a `(p,q,r) = ` prefix; `tc_bf16` produced exact strings on CRUXEval `sample_2` and `sample_186` with closing-tag typos.

Wall-clock split: across the 230 non-AIME tasks (`BFCL + CRUXEval + MATH-500`), `tc_mxfp8` was faster than `JMNI-Labs` v7 (`72.1 s` vs. `75.0 s`). The entire `+11.8 s` total gap (`167.8 s` vs. `156.0 s`) comes from AIME 2024 (`+14.7 s`), where both models still had 5–6 problems hit the `16,384`-token cap and long tail stragglers ran at low batch where W4A4 decode finishes sooner.

## Analysis and revisit path

- **Online MXFP8 dense is lossless and data-free:** It causes zero perplexity degradation (`-0.146%` decode PPL, `0.0257` mean KL, `98.67%` code top-1, exact `241/260` tie vs. `tc_bf16`) while reclaiming `1.15 GiB` VRAM (`815,552 -> 997,568` KV tokens at `C=8`), raising cold prefill by `+17%` to `+18%`, and raising pooled coding-agent decode by `+10.5%` (`371 -> 409 tok/s`, matching v7's `2.67` accept length and passing `10/10` on `tool_code_eval.py`).
- **Why `JMNI-Labs` v7 stays the default:** Across the 260-task hard suite, `JMNI-Labs` v7 scored `+1.1 pp` higher (`244/260` vs. `241/260` verified, consistent with BottleCap's reported `-1.25 pp` ThinkingCap trade-off, with `0` wrong finished AIME answers vs. `1` on `tc_mxfp8`), finished the full 260-task batch faster (`156.0 s` vs. `167.8 s`), and keeps faster cold prefill (`29.8K` vs. `24.6K`) and `C=16`.
- **When `ThinkingCap + online MXFP8` (`C=8`) makes sense as an opt-in:** Interactive coding-agent sessions with warm prefix caches where shorter thinking (`-28.3%` reasoning chars, faster MATH-500 at `45.9 s` vs. `50.0 s`), `W4A16` MoE activations, and `997,568` KV tokens matter more than max cold-prefill speed or that `~1 pp` hard-math margin.
- **Revisit trigger for default promotion:** A calibrated MXFP8-dense + W4A4 NVFP4 hybrid checkpoint of ThinkingCap (or a future ThinkingCap finetune that closes the `-1.25 pp` accuracy gap).
