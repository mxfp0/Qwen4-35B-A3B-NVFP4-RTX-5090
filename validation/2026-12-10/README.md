# Validation, December 10, 2026

## Environment

| Item | Value |
| --- | --- |
| GPU | RTX 5090 32 GB (SM120), PCIe 4.0 x16, 32,607 MiB visible |
| Driver | 595.99.02 (CUDA 13.2) |
| Host | 125 GiB RAM, 24 CPU cores |
| Docker | 29.1.3 with NVIDIA Container Toolkit (`nvidia/cuda:13.2.1-devel-ubuntu24.04`) |
| Hyperflare v8 engine (default) | `NVIDIA/hyperflare-inference@ef77afa6` (`main`, incl. `#852`, `#854`, `#862`, `#867`, `#834`, `#846`, `#890`) + PR `#736` (`bb64202f`) |
| Hyperflare v8 recipes (default) | `local-inference-lab/hyperflare-recipes@204cf3d8` (`main`, `#202` merged plus `#201`, `#211`, `#249`) + `patches/nvfp4_kv_cache.py` |
| FlashInfer (v8 default) | `local-inference-lab/flashinfer@b3c4a205` (`main`, incl. `#253`/`#273` QSA, `#262`, `#264`, `#270`, MoE fixes `#271`/`#280`/`#281`/`#285`; held before `#143`) + `patches/nvfp4_kv_cache.py` |
| Model | `JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid@423a7ab1f0da3e3d2abbc70b5fa0db4c0c7210e7` |
| Draft | `RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` |
| KV cache format | Inline 144-byte NVFP4 (`KV_FORMAT=nvfp4`: block-16 E2M1 + E4M3 scales, no global scale, matching Qwen4 QAT) |
| Export concurrency | `MAX_CONCURRENCY=8` (default) |

## Hyperflare v8 update (`bench/hyperflare-v8/` vs. `hyperflare-v7`)

Updated the three upstream pins to recipes `main` `204cf3d8` (`#202` merged, removing `RECIPES_PR202_REV`), Hyperflare `main` `ef77afa6` + PR `#736` (`patches/inference_pr736_merge.patch` updated for `#867`'s `HostAdmission` return type in `phase_tests.rs`), and FlashInfer `main` `b3c4a205` (the commit before `#143`). Verified 4 targeted Rust unit tests (`--features server`) for `#736` and `#867`, exported a fresh `C=8` NVFP4-KV core (`57` CUDA graphs, `2,307` kernels in `1,642` modules, `498 MiB` capture pool), and ran the full serving qualification suite plus a paired 6-suite precision audit against `hyperflare-v7` and `hyperflare-v6`.

- **Startup & VRAM (`startup.txt`):** Loaded `23.1 GiB` weights (`24.20 GiB` loaded), `2,307` kernels (`stack 160 B`, max `136 B`), `19.1 GiB` PLE into RAM (`6.1 s`), `6.53 GiB` GPU KV budget (**`997,568` tokens**, `15,587` KV pages, `77` shared snapshot slots), and `28.0 GiB` host prefix cache (`66,727` slots in `2.7 s`). Cold startup finished in `31.2 s`. Resident VRAM stayed flat at **`32,010 MiB`** across `254K` stress and `900K` needle runs (`0` retries).
- **Cold prefill (`prefill.json`):** `+7%` to `+12%` faster across the sweep: `19.0K` at `1K`, `30.1K` at `4K`, `32.6K` at `16K`, **`33.4K tok/s` (`0.984 s`)** at `32K` (vs. `29.8K` / `1.10 s` on `v7`), `31.4K` at `131K`, and **`28.6K tok/s` (`8.89 s`)** at `254K` (vs. `26.6K` / `9.54 s` on `v7`).
- **Soaked `T=0` decode (`decode-t0.json`):** Prose **`427.0 tok/s` (`5.40 ms/step`)**, code **`481.0 tok/s` (`5.69 ms/step`)**, math **`1,014.7 tok/s` (`5.86 ms/step`, `al=5.95`)** — down from `5.85 / 5.82 / 5.82 ms/step` on `v7`.
- **Serving & long context:** `smoke.py` **`7/7`**, `RESPONSE_METRICS=1` verified, `tool_code_eval.py` `8/10` (`5/5` tool calls + `json_schema_code_review`), `T=1` decode **`383 / 564 / 891 tok/s`**, concurrency (`C=1/2/4/8`) **`388 / 617 / 895 / 1,453 tok/s`** (`217/stream` at `C=8`), coding-agent decode **`482 / 500 / 418 tok/s`** (`463` pooled, **`5.88 ms/step`** vs. `6.18 ms/step` on `v7`), depth decode **`350 / 336 / 327 / 307 / 292 / 237 tok/s`** (`1K..500K`), needle **`9/9`** (`32K–254K`: `1.08 / 4.18 / 8.99 s` mean) + **`3/3`** ultra-long (**`500K` in `20.45 s`**, **`750K` in `35.53 s`**, **`900K` (`900,166` tok) in `45.75 s`**), GSM8K-200 **`196/200 (98.0%)`** in `29.2 s` (`C=8`).
- **Paired precision audit (`precision-audit/v8_vs_v7_comparison_report.json`, `nvfp4_v8` vs. `nvfp4_v7`):**
  - Teacher-forced decode (`M <= 24`, 1,323 steps): mean KL `0.0603` (median `0.0055`), JSD `0.0130`, top-1 agreement **`92.89%`** (**`98.44%`** code, **`93.11%`** math), top-5 overlap `84.91%`, shared PPL Δ **`+0.18%`** (bounded **`+0.13%`**, math **`-2.62%`**), ground-truth top-1 accuracy **`76.9%`** (vs. `76.8%` on `v7`).
  - 260-task hard suite (`T=0`): BFCL **`29/30`** (`parallel_hetero_2` emitted 1 of 2 parallel calls first), CRUXEval-O **`95/100`** canonical (**`96/100`** hand-verified; `sample_28` returned `[True][/ANSWER]` for `True`) vs. `90/100` (`93/100` verified) on `v7`, MATH-500 L4–L5 **`98/100`** canonical (**`99/100`** hand-verified; `precalculus/398` used `\tfrac` + `[4pt]` row spacing for exact gold; **`99/99` finished, `0` wrong**, `1` cap) vs. `97/100` (`2` wrong) on `v7`, AIME 2024 **`23/30`** (**`23/23` finished, `0` wrong**, `7` cap) vs. `24/30` on `v7` — **`245/260` canonical (`247/260 = 95.0%` hand-verified)** vs. `241/260` (`244/260`) on `v7`.
- **Scope:** Smoke, needle, tool/code, GSM8K, and 260-task hard evaluations verify regression safety against `v7`/`v6` on quantized weights; they are not unquantized BF16 equivalence or long-agent reliability certification.
