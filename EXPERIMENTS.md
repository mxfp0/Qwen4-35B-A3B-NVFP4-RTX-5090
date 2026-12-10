# Experiments

Evidence log of what worked, what regressed, and what was pruned while tuning
Qwen4 35B-A3B on a single 32 GB RTX 5090 (SM120, PCIe 4.0 x16). Recorded so
future runs do not re-test dead ends or misread confounders.

## Measurement notes and confounders

- **Cold vs. thermally soaked GPU clocks:** An idle RTX 5090 boosts to
  `~3,135 MHz` at `39 °C` and settles to `2,962–2,977 MHz` at `47–55 °C`
  (`13,801 MHz` memory), a `~6%` swing on identical code. Every controlled A/B
  comparison below ran after a thermal pre-soak at steady `2,962–2,977 MHz`.
- **Sampling variance under DFlash2:** At default temperature `1.0`, accept
  length shifts noticeably from run to run on the same binary (for example,
  `370 / 417 / 506 tok/s` across three `code` runs). Check `step_ms` and
  `T=0` runs alongside `T=1` throughput before calling a small delta a win.
- **GSM8K wording ambiguities:** Across every checkpoint and runtime tested
  (`RadixArk`, `JMNI-Labs`, stock SGLang, patched SGLang, Hyperflare v1, v2,
  and v3), all GSM8K-200 misses come from the same five ambiguous word-problem
  interpretations (`#12, #16, #119, #147, #182`), fluctuating between
  `195/200` and `198/200` (`197/200` on v3) as batching order changes
  floating-point tie-breaks. All runs scored `20/20` on an untouched 20-problem
  math/code/logic holdout.

## Where time went: `nsys` profiles (v1 baseline vs. v3 default)

### Hyperflare v1 (`E103`, `RadixArk`, `438,076` kernel launches)

- **Decode (`95.8%` GPU util):**
  - Dense BF16 GEMM/GEMV (all 40 layers of GDN and QSA projections in BF16):
    **`41.8%`** (`~4.37 ms/step` at `B=1, W=8`; `~3.92 ms/step` at `B=8, W=8`).
  - Routed MoE (`W4A16FusedMoeKernel`): **`28.8%`** (`2.29 ms/step` at `B=1`;
    `3.42 ms/step` at `B=8`).
  - GDN verify (`ScalarGdnFusedVerify`): `440 us/step` (`B=1`), `581 us/step`
    (`B=8`).
  - GDN `_commit` (`gdn_recovery.py`): `155 us/step` (`B=1`), `283 us/step`
    (`B=8`).
- **Cold 32K prefill (`1,373 ms`):** Dense BF16 GEMM `36.6%` (`506.6 ms`), QSA
  attention `19.7%` (`273.0 ms`), QSA indexer `11.9%` (`164.3 ms`),
  HyperConnection + PLE `10.6%` (`~146 ms`), Routed MoE `10.0%` (`139.0 ms`).

### Hyperflare v3 (`S3-TC`, `JMNI-Labs` Hybrid + SM120 PDL/TC stack, `413,989` launches)

Captured with `nsys profile --trace=cuda,nvtx --cuda-graph-trace=node` on the
shipped `S3-TC` core (`B=1` decode, `B=8` decode, cold `32K` prefill):

- **`B=1` decode (`97.5%` GPU util, `6.77 ms/step` under `nsys`):**
  - Dense GEMM (`MXFP8MultiRowTCGemv` `19.6%` + BF16 `TensorCoreGemv` `14.0%` +
    `SmallNGemv` `5.7%` + `DenseGemm` `2.5%`): **`43.1%`** (`2.92 ms/step`, down
    from `4.37 ms/step` in v1).
  - Routed MoE (`nvfp4_decode_tc` 4-kernel PDL chain: `TcFc1` `20.4 us` +
    `TcFc2` `10.9 us` + `QuantA` `3.1 us` + `RouteGroup` `1.4 us` =
    `35.8 us/layer`): **`22.5%`** (`1.45 ms/step`, **`-37%`** vs v1's `2.29 ms`).
  - HyperConnection (`hyperconnection_decode_pdl`: `DownDsmemPdl` `4.8 us` +
    `GateNoSyncPdl` `4.2 us` + `CombineNormMlpPdl` `1.5 us`): **`13.4%`**
    (`0.90 ms/step`).
  - Attention / QSA: **`5.2%`** (`354 us/step`).
  - GDN verify (`_ScalarGdnVRecurrenceNormPdl` `6.79 us` +
    `_ScalarGdnQkConvNormPdl` `4.63 us`): **`5.1%`** (`342 us/step`, **`-22%`**
    vs v1's `440 us`). GDN `_commit` dropped to `54.5 us/step`.
  - DFlash2 / Draft: **`3.9%`** (`266 us/step`).
- **`B=8` decode (`97.9%` GPU util):** Dense GEMM `33.4%`, MoE `32.8%`
  (`MoEDynamicKernelSilu` `20.3%` when `M > 24`, `nvfp4_decode_tc` `12.6%` on
  adaptive `M <= 24` steps), HyperConnection `8.8%`, Attention/QSA `6.1%`, GDN
  `5.5%`.
- **Cold 32K prefill (`1,357 ms` under `nsys`, `99.8%` util):** Dense GEMM
  `31.7%` (`429.6 ms`), QSA attention `25.6%` (`347.7 ms`, `SelectedPositionPagedForward`
  `267.1 ms`), MoE `16.7%` (`226.0 ms`), HyperConnection `11.9%` (`161.7 ms`).
- **Remaining bottlenecks for future work:** At `B=1`, BF16 `shared_expert` +
  `lm_head` (`TensorCoreGemv`, `14.0%`) and MXFP8 dense GEMV (`19.6%`) now
  dominate; at `B >= 4` (`M > 24`), `MoEDynamicKernelSilu` (`20.3%`) takes over
  once active tokens exceed `nvfp4_decode_tc`'s `M <= 24` cap.

## What worked (shipped)

| Experiment | Change | Measured effect (RTX 5090, soaked `~2,970–2,977 MHz`) |
| --- | --- | --- |
| **Switch to Hyperflare (v1)** | Replace SGLang with static Rust `flare` + compiled SM120 CUDA graphs (`PR #732` FP8 PLE + `PR #167`) | Restored vision; KV `262K -> 450.5K` (+28 GiB DRAM cache); concurrency `1 -> 8` (`1,224 tok/s`); prefill `~2×` (`20.6K–23.5K`); cold start `~2 min -> ~35 s`; `0` allocator retries |
| **E300: Hybrid checkpoint + Stage 2 stack** | `JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid` (MXFP8 GDN/QSA + calibrated FP8 KV scales) + Hyperflare `v0.6.1` + PRs `#734/#736/#160/#166` + `flashinfer@3c5c7b1488` | GPU weights `24.0 -> 23.1 GiB`; KV `+110K` (`561K` at `C=8`); prefill `23.5K -> 29.4K` at 32K (`+25%`), `20.6K -> 24.7K` at 254K (`12.33 s -> 10.29 s`); coding-agent `342 -> 411 tok/s` (`8.15 -> 7.12 ms/step`); cold start `~35 s -> 24–29 s`; GSM8K `197/200`, holdout `20/20` |
| **E300_runtime: Adaptive verification ON (after PR `#166`)** | Keep default adaptive verification active once PR `#166` pre-slices draft rows to `[1:w]` | Beat `--no-mtp-adaptive-verification` on E300 across the board: prose `T=0/T=1` `+8.6% / +17.6%` (`7.10 ms/step`), code `T=1` `+19.5%`, `C=2/4/8` `+17.7% / +3.4% / +11.6%` (`1,457` vs `1,306`), agent `tool` `+21.1%` |
| **E301_draft_head + E302a: `mxfp8` draft `lm_head`** | `--draft-head-quantization mxfp8` instead of `nvfp4` | Microbenchmark (`[248320, 2048]`): top-1 match vs BF16 jumped `83.9% -> 96.4%` (`top-16` overlap `85.5% -> 92.9%`) for `+66–134 us/step` and `+238 MiB` VRAM. End-to-end: identical `step_ms`, `T=0` code `+9.8%`, `T=1` prose `+4.4%` / math `+11.5%`, agent pooled `411 -> 419 tok/s` (`al 2.66 -> 2.79`) |
| **E303: `MAX_CONCURRENCY=16`** | Bake 16-stream CUDA graphs (`107` graphs) into the smaller hybrid footprint | Still fits `475K–479K` KV tokens with zero `C=1` or prefill regression; scales to `2,143–2,288 tok/s` at `C=16` |
| **Stage 3 (`S3-A16` -> `S3-TC`): Hyperflare `v0.6.2+` + FlashInfer `fe69d2ee71` (`#230/#218/#214`) + Recipes `#170` + updated `#166`** | SM120 `nvfp4_decode_tc` TC MoE (replacing `--force-moe-decode-a16` default), 3-kernel PDL decode HC, parallel PDL GDN verify, 4-warp FP8 QSA `QK^T`, DFlash2 M-RoPE fix, SM120 H2D deadlock fix (`#749`) | KV `475,136 -> 479,232` (`66` snaps); single-stream decode `285/398/670 -> 320/417/737 tok/s`; coding-agent `411 -> 491 tok/s` (`7.12 -> 6.53 ms/step`, **+19.5%**); depth decode `268..220 -> 309..257 tok/s` (**+15–17%**); `C=1..16` `270..2,143 -> 310..2,173` (`2,288` on screen); prefill `29.2K/24.7K -> 29.9K/25.2K` (`254K` `10.09 s`); GSM8K `197/200` (`19.5 s`), holdout `20/20`, `tool_code_eval` `10/10` |
| **v6: Inline 144-byte NVFP4 QSA KV cache (`patches/nvfp4_kv_cache.py`)** | Pack 10 QSA layers' K/V inline as `128 B` E2M1 + `16 B` E4M3 block-16 scales (`torch.uint8`, matching Qwen4 QAT) in `b12x` `PagedKVWriteKernel` and `_SelectedPositionPagedForwardKernel` (exact SM120a PTX 9.2 dequant, 4-warp `QK^T`, zero Rust changes) | GPU KV `507,904 -> 851,968` (**+67.7%**); host DRAM cache `43,176 -> 66,727` slots (**+54.5%**); cold-DRAM microbench `1.00×–1.02×` faster (`B=8` `100.4 -> 98.3 us`, 4K prefill `3,263 -> 3,246 us`); 32K prefill `29.9K -> 30.3K tok/s`; coding-agent `6.20 -> 6.10 ms/step`; 246K depth `259 -> 270 tok/s` (`+4.2%`), 500K depth `230 tok/s`; 500K (`21.5 s`) & 750K (`36.0 s`) needle exact; 532K DRAM restore in `2.08 s` (`0` CRC/codec errors); GSM8K `197/200` (`22.6 s`); 260-task audit `245/260` (`247/260` verified) vs `241/260` FP8 KV |

### Stage 3 head-to-head: `S3-A16` vs. `S3-TC` (soaked `2,977 MHz`, `47 °C`)

Layer 0 cold-DRAM L2-flushed SM120 microbenchmark (`256` experts, `top_k=8`, `H=2048`, `I=512`):

| `M` | `a16_nocsf` (`W4A16` + `A4` prefill) | `a16_csf` (`+CSF`, `-682 MiB` VRAM) | `a4_nocsf` (`nvfp4_decode_tc` / `dynamic`) |
| ---: | ---: | ---: | ---: |
| `4` | `360.5 us` | `469.5 us` (`+109 us`) | **`180.1 us`** (`micro+tc`, **2.00x**) |
| `8` | `365.6 us` | `494.6 us` (`+129 us`) | **`200.7 us`** (`micro+tc`, **1.82x**) |
| `16` | `420.9 us` | `556.0 us` (`+135 us`) | **`257.0 us`** (`micro+tc`, **1.64x**) |
| `24` | `475.1 us` | `587.8 us` (`+113 us`) | **`287.7 us`** (`micro+tc`, **1.65x**) |
| `32` | **`484.3 us`** (`w4a16`) | `749.5 us` (`+265 us`) | `634.9 us` (`dynamic`) |
| `64` | **`577.5 us`** (`w4a16`) | — | `700.4 us` (`dynamic`) |
| `128` | **`492.5 us`** (`a4_prefill`) | — | `717.8 us` (`dynamic`) |
| `4096` | **`692.2 us`** (`a4_prefill`) | — | `1,098.8 us` (`dynamic`) |

End-to-end soaked screen (`S3-A16` vs `S3-TC`, identical clocks `2,977 MHz`):

| Metric | `S3-A16` (`FORCE_MOE_A16=1`) | `S3-TC` (default, `nvfp4_decode_tc`) |
| --- | ---: | ---: |
| GPU KV pool | `475,136` (`65` snaps) | **`479,232` (`66` snaps)** |
| Decode `T=0` prose / code / math | `300.7 / 411.3 / 722.2 tok/s` (`6.56–7.22 ms`) | **`332.8 / 437.9 / 745.2 tok/s` (`6.31–6.86 ms`)** |
| Concurrency `C=1 / 2 / 4 / 8 / 12 / 16` | `314 / 517 / 873 / 1,370 / 1,705 / 2,238` | **`324 / 540 / 896 / 1,407 / 1,759 / 2,288`** |
| Coding agent `8K / 32K` (pooled) | `449.5 / 414.5` (`432.4`) | **`453.1 / 459.4` (`457.1`)** |
| Cold prefill `32K` / `131K` | **`30,582` (`1.07 s`) / `29,172` (`4.49 s`)** | `29,764` (`1.10 s`) / `28,366` (`4.62 s`) |
| `tool_code_eval` / Holdout / GSM8K | `9/10` / `20/20` / `196/200` | **`10/10` / `20/20` / `197/200`** (qual; `194` screen) |

Even though `dynamic` is slower in isolated `M >= 32` microbenchmarks, real
streaming concurrency under adaptive DFlash2 verification spends enough steps at
`M <= 24` that `S3-TC` won every decode and concurrency point through `C=16`,
losing only `30 ms` on a cold 32K prefill.

### Precision and hard-eval audit: `S3-TC` (W4A4) vs. `S3-A16` (W4A16) vs. `BF16-A16` (`RadixArk`)

To measure the exact precision impact of Stage 3's routed-MoE decode activation
quantization (`W4A16 -> W4A4` via `nvfp4_decode_tc`) and Stage 2's checkpoint
switch (`RadixArk` BF16-dense -> `JMNI-Labs` Hybrid MXFP8-dense + calibrated FP8
KV), all three configurations were evaluated on the same Stage 3 Docker image
without executing model-generated code or tool calls
([validation/2026-12-05/precision-audit/comparison_report.json](validation/2026-12-05/precision-audit/comparison_report.json)).

Teacher-forced decode logprobs (`1,350` steps at `C=1`, `top_logprobs=20`;
`~1,330` at `M <= 24` via 1-token prefix caching across 450 real code, 450
disjoint MATH-500 L4–L5 solution, and 450 WikiText-2 test tokens):

| Comparison (`cand` vs. `ref`) | Mean KL (med) | JSD | Top-1 Match | Top-5 Overlap | PPL Δ (`M <= 24` shared / bounded) | Code / Math / Prose PPL Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `S3-TC` (W4A4) vs. `S3-A16` (W4A16) | `0.0681` (`0.0098`) | `0.0137` | `91.64%` (`94.2%` code) | `84.28%` | `+1.08%` / `+1.04%` | `+1.16%` / `+2.26%` / `+0.68%` |
| `S3-A16` (Hybrid) vs. `BF16-A16` (`RadixArk`) | `0.0681` (`0.0094`) | `0.0152` | `91.89%` (`95.8%` code) | `84.56%` | `-0.87%` / `-0.91%` | `-1.76%` / `-2.91%` / `+2.33%` |
| `S3-TC` (default) vs. `BF16-A16` (`RadixArk`) | `0.0683` (`0.0091`) | `0.0143` | `91.19%` (`94.9%` code) | `84.08%` | `+0.38%` / `+0.19%` | `-0.27%` / `-0.72%` / `+3.25%` |

Free-running greedy decoding (`T=0`, `C=1`, live DFlash2 `M <= 8`, 28 prompts)
diverged at a median of token `14` (non-thinking) / `30` (thinking) across all
three pairs, with pre-divergence DFlash2 KL `0.025–0.031` mean (`0.00004–0.00010`
median).

Downstream hard benchmarks (`260` tasks, `T=0`, thinking enabled, canonical
SymPy / `ast.literal_eval` grading with every failure verified by hand):

| Benchmark | `S3-TC` (W4A4 default) | `S3-A16` (W4A16 control) | `BF16-A16` (`RadixArk`) | Notes |
| --- | ---: | ---: | ---: | --- |
| Multi-turn BFCL tools & strict schema (`30`) | `30/30` (`12.2 s`) | `30/30` (`10.4 s`) | `30/30` (`12.0 s`) | 100% across single, parallel, 3-turn chains, error recovery, abstention, strict JSON |
| CRUXEval-O Python tracing (`100`, `2K` cap) | `91/100` (`16.3 s`) | `92/100` (`17.5 s`) | `89/100` (`24.3 s`) | Paired TC vs. A16: `89` both, `3` A16-only, `2` TC-only |
| MATH-500 hard: 50 L4 + 50 L5 (`100`, `8K` cap) | `99/100` (`54.0 s`) | `98/100` (`56.6 s`) | `98/100` (`83.7 s`) | `0` wrong answers on any model; all misses hit `8,192`-tok cap (`1 / 2 / 2`) |
| AIME 2024 Olympiad (`30`, `16K` cap) | `23/30` (`91.6 s`) | `25/30` (`116.0 s`) | `24/30` (`137.8 s`) | Finished accuracy: TC `23/23` (`7` cap), A16 `25/25` (`5` cap), BF16 `24/26` (`2` wrong, `4` cap) |
| **Total (`260` tasks)** | **`243/260 (93.5%)`** | **`245/260 (94.2%)`** | **`241/260 (92.7%)`** | Pairwise deltas within ±1–2 tasks; `S3-TC` ran `17.4%` faster than `S3-A16` on the 230-task batch |

Moving routed-MoE decode activations from `W4A16` to `W4A4` adds a small
`+1.08%` decode perplexity delta (`0.068` nats KL) over `S3-A16`, which is
largely offset by `JMNI-Labs`'s calibrated FP8 KV scales (`-0.87%` vs.
`RadixArk`). Shipped `S3-TC` stays ahead of `RadixArk` BF16-dense on code and
math perplexity and across the 260-task hard suite. All three models share NVFP4
routed-expert weights; this audit does not compare against a full unquantized
BF16 checkpoint (which does not fit in 32 GB VRAM).

### Inline NVFP4 QSA KV cache audit: `nvfp4_v5` vs. `fp8_v5` (2026-12-08)

Qwen4-35B-A3B was trained with quantization-aware training for a block-16 E2M1 +
E4M3 KV cache on its 10 QSA layers (`scale = fp8_e4m3(clamp(amax / 6.0, 2^-9, 448.0))`,
no global scale). [patches/nvfp4_kv_cache.py](patches/nvfp4_kv_cache.py) packs
each `head_dim=256` token-head inline as 144 bytes (`128 B` data + `16 B` scales,
`torch.uint8`, 16-byte aligned) inside `b12x` (`PagedKVWriteKernel` is bit-exact
with `max_diff = 0.0`; `_SelectedPositionPagedForwardKernel` matches the FP32
reference at `max_abs = 0.000244`, `cos >= 0.9999965` across split decode,
DFlash2 verify, and direct gated prefill).

Cold-DRAM L2-flushed (`192 MiB`) CUDA-graph microbenchmarks (`2,910–3,000 MHz`):
`paged_kv_write` tied at `4.10 us` (`T=1/8/64`) and `+2.05 us` at `T=4096`;
QSA sparse attention ran at `38.9 vs 38.9 us` (`B=1`), `98.3 vs 100.4 us` (`B=8`,
`1.02x`), and `3,246 vs 3,263 us` (`4K` prefill, `1.01x`).

Paired same-stack precision audit ([validation/2026-12-08/precision-audit/comparison_report.json](validation/2026-12-08/precision-audit/comparison_report.json))
comparing `nvfp4_v5` (inline NVFP4 KV) against `fp8_v5` (calibrated FP8 KV) on
the identical v5 Hyperflare stack and `JMNI-Labs` weights (`T=0`, `C=1` for
logits/greedy):

| Slice (`nvfp4_v5` vs. `fp8_v5`) | Steps | Mean KL (med) | JSD | Top-1 Match | Top-5 Overlap | Shared PPL Δ | Bounded PPL Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Decode (`M <= 24`)** | **1,326** | **`0.0812` (`0.0065`)** | **`0.0163`** | **`91.48%`** | **`83.14%`** | **`+0.38%`** | **`-0.12%`** |
| Code | 450 | `0.0178` (`0.00014`) | `0.0040` | `96.89%` | `86.58%` | **`-1.08%`** | **`-1.08%`** |
| Math | 450 | `0.0825` (`0.0063`) | `0.0164` | `93.78%` | `82.40%` | `+1.55%` | `+1.41%` |
| Prose (WikiText-2) | 450 | `0.1442` (`0.0360`) | `0.0288` | `83.78%` | `80.49%` | `+2.16%` | `+0.60%` |

| Hard Benchmark (`260` tasks, `T=0`, thinking on) | `fp8_v5` | `nvfp4_v5` | Notes |
| --- | ---: | ---: | --- |
| Multi-turn BFCL tools & strict schema (`30`) | `29/30` | **`30/30`** | `+1` (`abstain_missing_deploy_fields`) |
| CRUXEval-O Python tracing (`100`, `2K` cap) | `91/100` | **`94/100`** | `86` both, `8` NVFP4-only, `5` FP8-only |
| MATH-500 hard (`100`: 50 L4 + 50 L5, `8K` cap) | `96/100` | **`97/100`** (`99/100` verified) | NVFP4's 2 non-truncated misses are LaTeX formatting equivalents (`0` wrong vs. `2` wrong on FP8) |
| AIME 2024 Olympiad (`30`, `16K` cap) | **`25/30`** | `24/30` | Both `0` wrong (`24/24` vs. `25/25` finished) |
| **Total (`260` tasks)** | `241/260 (92.7%)` | **`245/260` (`247/260 = 95.0%` verified)** | Promoted to default (`KV_FORMAT=nvfp4`) |

## What did not work (pruned — do not re-test without a new kernel/engine change)

### Candidate checkpoint evaluation (December 9)

- **`bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4` (`0a6ccbe9`, archived in [validation/2026-12-09](validation/2026-12-09/README.md)):**
  Exported and benchmarked on the v7 Docker image (`C=8`, `SPEC=dflash2`,
  `KV_FORMAT=nvfp4`) both as-is (BF16 dense) and with data-free online MXFP8
  conversion of the 130 dense GDN/QSA projections
  ([validation/2026-12-09/patch_online_mxfp8_dense.py](validation/2026-12-09/patch_online_mxfp8_dense.py)).
  All 95,849 tensors pass `qwen38` validation cleanly (needing only the missing
  `metadata.total_size` fallback fixed upstream in
  `NVIDIA/hyperflare-inference#893`), and base DFlash2 transfers well (`2.47`
  to `2.67` median agent accept length, `5.42` to `5.72` on `T=1` reasoning).
  - **As-is (BF16 dense + `W4A16` MoE):** `815,552` KV tokens (`25.31 GiB`
    loaded), `7/7` smoke, `9/9` needle, `9/10` tool/code (lone miss was exact
    `1 3 [3]` in backticks), `197/200` GSM8K (`-15.5%` tokens), `-26.8%`
    coding-agent reasoning chars (`2.1x` completed content), but `-29%` cold
    prefill (`20.9K` vs. `29.8K` at `32K`) and `-20%` decode (`371` vs. `463`
    pooled agent; `6.83–7.38` vs. `5.82–5.85 ms/step`).
  - **With online MXFP8 on the 130 GDN/QSA projections (+ `W4A16` MoE):**
    Shrunk GPU weights to `23.1 GiB` (`24.19 GiB` total), expanded `C=8` NVFP4
    KV cache to **`997,568` tokens (`77` snaps)**, raised `32K` prefill to
    `24.6K` (`1.34 s`, `+17.8%`) and `254K` to `22.4K` (`11.35 s`), raised
    pooled agent decode to `409 tok/s` (`415` at `100K`, al `2.67`), `T=1`
    decode to `312 / 501 / 838`, `T=0` step latency to `6.37–6.75 ms`, and
    scored **`10/10`** on `tool_code_eval` (`5.00 s`, `-14.4%` reasoning chars),
    `7/7` smoke, `9/9` needle, `196/200` GSM8K (`-10.6%` tokens), and `-28.3%`
    agent reasoning chars (`2.15x` completed content).
  - **Effective wall-clock math (`TC MXFP8` vs. `JMNI-Labs` v7):** Because raw
    decode is `0.885x`–`0.980x` of v7 (`409` vs. `463` pooled agent, `415` vs.
    `432` at `100K`, `838` vs. `867` `T=1` reasoning, `198` vs. `202` per-stream
    at `C=8`), break-even is only `2.0%`–`11.5%` fewer tokens. At BottleCap's
    `-29%` mean token reduction (matching our `-28.3%` agent reasoning cut),
    `TC MXFP8` is `1.25x`–`1.38x` faster wall-clock (`1.67x`–`1.85x` at `-47%`),
    with concrete turn wins like `32K refactor` (`0.53 s` vs. `3.72 s`, `7.0x`)
    and `100K tool` (`0.19 s` vs. `0.68 s`, `3.6x`). `JMNI-Labs` still wins on
    cold-prefill-dominated prompts (`-0.24 s` at `32K`, `-0.96 s` at `131K`)
    and thinking-off / fixed-length outputs.
  - **Paired 6-suite precision audit (`tc_mxfp8` vs. `tc_bf16` and vs. `JMNI-Labs` v7):**
    Online MXFP8 dense is lossless vs. `tc_bf16` (`1,331` decode steps at
    `M <= 24`: mean KL `0.0257`, median `0.00216`, JSD `0.0058`, top-1
    `93.91%` / `98.67%` code, decode PPL `-0.146%` shared / `-0.114%` bounded;
    exact tie at `239/260` canonical / `241/260 = 92.7%` verified). Against
    `JMNI-Labs` v7 (`241/260` canonical / `244/260 = 93.8%` verified in
    `156.0 s`), `tc_mxfp8` scored `241/260` verified in `167.8 s` (`30/30`
    BFCL, `92/100` verified CRUXEval, `95/100` verified MATH-500 in `45.9 s`
    vs. `50.0 s`, `24/30` AIME in `95.7 s` vs. `81.0 s` with `1` wrong vs. `0`
    wrong on v7). The `-1.1 pp` accuracy delta matches BottleCap's reported
    `-1.25 pp` ThinkingCap trade-off.
  - **Decision and revisit criteria:** Keep `JMNI-Labs` v7 as default (higher
    hard-task accuracy, faster 260-task batch, faster cold prefill, `C=16`);
    `ThinkingCap + online MXFP8` (`C=8`, `997,568` KV) is verified as an opt-in
    for warm-cache coding agents. Revisit for default promotion if a hybrid
    MXFP8-dense + W4A4 NVFP4 checkpoint or higher-accuracy ThinkingCap finetune
    is released.

### Hyperflare / SM120 kernel and flag experiments (December 5)

- **Custom FlashInfer fork for `M > 24` MoE (`nvfp4_decode_tc` widened to `512` routed rows + `w4a16` multi-mode, `E401`):**
  Earlier eager Layer 0 microbenchmarks showed an apparent jump at `M=32`
  (`288 -> 635 us`) and a `407 us` gap at `M=4096` (`692` vs. `1,099 us`).
  Re-measuring Layer 0 under **`torch.cuda.CUDAGraph()` replay** with `192 MiB`
  cold-DRAM L2 flushes (matching how `flare` actually serves) showed that
  `~100–430 us` of that gap was eager Python host-dispatch overhead inside
  `PreparedRoutedExperts`:

  | `M` | `S3-TC` stock (`a4`) | `S3-A16` (`w4a16` + `a4_prefill`) | Widened `nvfp4_decode_tc` (`MAX=512`) |
  | ---: | ---: | ---: | ---: |
  | `8 / 16 / 24` | `75.8 / 131.0 / 170.0 us` (`tc`) | — | `75.8 / 131.1 / 170.0 us` |
  | `32` | `206.8 us` (`dynamic`) | `202.8 us` (`w4a16`) | **`194.5 us`** (`-0.49 ms`/40L, `1.06x`, `cos=0.99997`) |
  | `48` | `264.2 us` (`dynamic`) | `254.0 us` (`w4a16`) | **`247.8 us`** (`-0.66 ms`/40L, `1.07x`, `cos=0.99997`) |
  | `64` | `290.8 us` (`dynamic`) | `280.5 us` (`w4a16`) | **`276.5 us`** (`-0.57 ms`/40L, `1.05x`, `cos=0.99997`) |
  | `96 / 128` | **`305.2 / 313.3 us`** (`dynamic`) | `— / 315.4 us` (`a4_prefill`) | `315.4 / 350.2 us` (`tc` loses above `M=64`) |
  | `4096` | `667.6 us` (`dynamic`) | **`538.6 us`** (`a4_prefill`, `MMA_PACKED`) | — |

  `w4a16` multi-mode was pruned (even `MMA_PACKED` `w4a16` trails widened `tc`
  at `M=32..64`, and `a4_prefill`'s `M=4096` advantage requires an incompatible
  `MMA_PACKED` weight layout vs. `SOURCE_NATIVE` `nvfp4_decode_tc`). Widening
  `NVFP4_DECODE_TC_MAX_ROUTED_ROWS` from `256` to `512` is a real `+5–7%` MoE
  win at `M=32..64` (`~3–5%` `C=8..16` only, `0%` on `C=1`, agent, or prefill),
  which is not worth maintaining a custom FlashInfer fork. Revisit when
  upstream `b12x` raises the cap to `512` or adds a faster `SOURCE_NATIVE`
  `M=4096` prefill path.
- **Online CSF expert scale compression (`a16_csf`, FlashInfer `#214` + `#218`):**
  Bitwise-exact (`max_abs=0.0000, cos=1.000000`) and saved `682 MiB` net VRAM
  across 40 layers (`16.88 -> 16.16 GiB` + `48 MiB` shared scratch, ~`+53K` KV
  tokens), but slowed W4A16 decode by `+109` to `+265 us/layer` (`+4.4` to
  `+10.6 ms/step` across 40 layers) because W4A16 decode must expand CSF scales
  before running. Pruned; revisit only if `nvfp4_decode_tc` gains inline CSF.
- **Pre-`#230` W4A4 MoE decode (`--no-force-moe-decode-a16`, `E301_micro`):**
  Before FlashInfer `#230` added `nvfp4_decode_tc`, W4A4 fell back to `dynamic`
  and was 17%–51% slower than W4A16 across `M=4..64`. Re-tested in Stage 3 after
  `#230` landed and promoted to default (`S3-TC`).
- **`--native-dense-activations` (W8A8 MXFP8 dense activations, `E301_micro`):**
  Direct L2-flushed SM120 microbenchmarks on `out_proj` (`4096 -> 2048`):
  `activation_mode=auto` `90.6 / 89.4 / 89.9 / 132.9 / 156.2 / 255.0 us` vs
  `quantized` (`W8A8`) `154.3 / 154.3 / 149.6 / 153.6 / 187.3 / 256.0 us`
  (**20%–72% slower** across `M=4..64`, tied at `M=4096`). Keep default `auto`.
- **`--autotune-effort audit` (`E301_micro`):**
  Tied or slightly slower than `default` across `M=4..64` while taking much
  longer to export. Keep `default`.
- **Dual-stream QSA `qkv_proj` (MXFP8) + `indexer.index_qk_proj` (BF16) overlap (`E302_qsa_overlap`):**
  `+19–22 us/layer` (`+186 to +248 us` across 10 QSA layers) slower because
  GDDR7 bandwidth is already saturated and stream sync adds pure overhead.
- **Custom Triton tuning of GDN `_commit` (`gdn_recovery.py`, `E201_commit`):**
  Only `-2.0` to `-8.1 us` gain (`1,396 -> 1,429 GB/s` at `B=1`,
  `1,450 -> 1,467 GB/s` at `B=8`); stock kernel already saturates sustained
  RTX 5090 R+W bandwidth.
- **`--no-mtp-adaptive-verification` and `--mtp-adaptive-verification-alpha 0.25 / 0.5` (`E101`, `E300_runtime`):**
  Helped on v1 (before PR `#166`), but once PR `#166` pre-sliced active draft
  rows to `[1:w]`, adaptive verification ON flipped to a `+8.6%` to `+19.5%`
  win. Keep default adaptive ON.
- **`KV_COMPRESSION=gpu` (`GKV1`) and `PREFIX_CACHE_MEM=64G` (`E102b`):**
  GPU KV codec cost `-28,672` GPU KV tokens (`-4` snapshots). Raising host
  prefix cache from `32G` to `64G` added `+10.1 s` to cold start with slower
  `131K` cached follow-up (`0.050 s` vs `0.046 s`). Keep `KV_COMPRESSION=cpu`
  (`ZKV1`) and `32G`.
- **`SCHEDULER_POLICY=throughput` (`E102a`, `E300_runtime`):**
  Cut `C=8` TTFT p50 (`0.041 s` vs `0.119 s`), but lowered `C=8` aggregate
  (`1,320` vs `1,457`) and dipped single-stream `T=1` code (`331` vs `351`).
  Keep `balanced` default.
- **`--lock-gpu-clocks`:** Requires a privileged Docker container (`CAP_SYS_ADMIN`).
- **`NVIDIA/hyperflare-inference` PR `#726` (overlapped startup):** Targets
  large host-offloaded models (e.g. 552 GiB) and conflicts heavily with `v0.6.1+`
  VMM code; skipped.

### Earlier SGLang experiments (December 4, archived in [validation/2026-12-04](validation/2026-12-04/README.md))

- **SGLang + DFlash2 + vision:** Fit `182,592` KV tokens at `mem-fraction 0.90`;
  pushing to `0.94` allocated `262,144` tokens but OOMed in QSA prefill packing
  near `163K`.
- **SGLang DFlash2 + FP4 KV (`fp4_e4m3_block16`) / paged experts:** Both
  rejected by SGLang's DFlash2 path; FP4 KV without speculation fits `630,208`
  KV tokens (`C=4`), at `155–189 tok/s` single-stream.
- **Built-in BF16 MTP head:** Takes `~3.5 GiB` VRAM and is slower than DFlash2.
- **Quantizing dense GDN + shared experts to FP8 (`FP8_DENSE=gdn,shared`):**
  Lowered 32K step time (`8.19 -> 7.61 ms`) but dropped greedy agreement with a
  BF16-KV reference (`94.85% -> 94.38%`); rejected.
- **Quantizing draft QKV/`fc` weights to FP8:** Draft QKV/`fc` tensors are read
  directly in the draft attention path — never quantize them to FP8.
- **`torch.compile` on SGLang Qwen4:** Failed CUDA graph capture.
- **vLLM Rust-frontend Qwen4 recipe:** No DFlash2 support; best MTP-3 measured
  `283 tok/s` vs `372 tok/s` at 32K.

## Decision tree

```mermaid
graph LR
  SG0["SGLang stock (262K, text, C=1)"] --> SG1["SGLang + 5 speed patches"]
  SG1 --> HF1["Hyperflare v1 (RadixArk, 450K, vision, C=8)"]
  HF1 --> E101["E101: no-adaptive (+4-9% on v1)"]
  HF1 --> E102["E102: gpu codec / 64G (pruned)"]
  HF1 --> E103["E103: nsys profile (BF16 dense 42%)"]
  E103 --> E201["E201: GDN _commit (pruned, BW-bound)"]
  E103 --> E300["E300: Hybrid + v0.6.1 + PRs 160/166 (adaptive ON wins)"]
  E300 --> E301["E301: pre-#230 W4A4 / W8A8 / audit (pruned)"]
  E300 --> E302q["E302: QSA dual-stream (pruned)"]
  E300 --> E302a["E302a: mxfp8 draft head (545K KV, C=8)"]
  E302a --> E303["E303 v2: C=16, 475K KV, 411 agent (7.12ms)"]
  E303 --> S3CSF["S3 CSF scales (pruned, +5-9ms/step)"]
  E303 --> S3A16["S3-A16: v0.6.2+ + #170 + #218 (30.6K prefill, 432 agent)"]
  E303 --> S3TC["S3-TC DEFAULT (v3): nvfp4_decode_tc + #170 + #218, 479K KV, 491 agent (6.53ms), 197/200 GSM8K, 10/10 tools"]
  S3TC --> V7["v7 DEFAULT: NVFP4 KV + #849/#851, 896K KV, 463 agent (5.82ms), 29.8K prefill"]
  V7 --> TC["ThinkingCap NVFP4 BF16-dense (pruned): C=8, 816K KV, -16-27% tokens, 371 agent / 20.9K prefill"]
  TC --> TCMX["ThinkingCap + online MXFP8 dense (opt-in, C=8, W4A16): 998K KV, 409 agent (6.37ms), 24.6K prefill, 10/10 tools, 241/260 verified (-0.15% PPL vs BF16)"]
```
