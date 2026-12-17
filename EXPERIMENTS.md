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
```

## 2026-12-13 | JMNI and Swift MXFP8 tuning

Start from clean `89da64b`, installed December 9 image and independent production
cores, one RTX 5090 (driver 595.112.07), 28G CPU-compressed prefix cache,
DFlash2 depth 7, explicit xhigh. Run one isolated server at a time.
Compare with fresh per-profile controls. For promotion require repeatable
≥5% speedup on the targeted workload, no >3% loss elsewhere after recheck,
no smoke or retrieval failures and no material scored regression.
Keep precision, eight streams and long context. Use unseen prompts for confirmation.
Record inconclusive results and leave defaults alone if evidence is weak.

1. H401/H402 measure JMNI/Swift baselines using scripts/bench.py, cold 32K and
   131K, three 1024-token runs per kind at T0 and T1, concurrency and tool checks.
2. H403/H404 test a higher adaptive verification exponent on JMNI/Swift.
   Shortening low-confidence speculative prefixes should cut step time.
   Reject if lost acceptance cancels the speed gain.
3. H405/H406 evaluate prefill improvements from new kernels or larger chunks.
   Reject a change that sacrifices long context or quality for throughput.
4. H407/H408 backport Hyperflare #982 alone. Require a reproducible gain in
   strict tool calls (correct name and typed arguments, no server errors)
   on both profiles, plus ordinary tool, smoke, retrieval and speed checks.
   This correctness fix does not require a throughput gain.
5. H409/H410 test scheduler #964 if separable from other engine changes.
   Target fewer wasted prefill/verification launches.

See [measurements and reproduction](validation/2026-12-13/README.md).

```mermaid
flowchart LR
  H401[H401 JMNI baseline] --> H403[H403 alpha rejected]
  H401 --> H405[H405 chunk deferred]
  H401 --> H407[H407 strict calls fixed]
  H407 --> H409[H409 scheduler rejected]
  H401 --> H413[H413 control repeat]
  H407 --> H412[H412 release repeat]
  H402[H402 Swift baseline] --> H404[H404 alpha inconclusive]
  H402 --> H406[H406 chunk deferred]
  H402 --> H408[H408 strict calls fixed]
  H408 --> H410[H410 scheduler rejected]
  H404 --> H411[H411 combination rejected]
  H408 --> H411
  H402 --> H415[H415 control repeat]
  H408 --> H414[H414 release repeat]
```

### H401 | JMNI control

- `QWEN4_PROFILE=jmni PORT=18041 PREFIX_CACHE_MEM=28G RESPONSE_METRICS=1`.
  Server reported 990,272 KV tokens and 8 streams. Warm each profile with
  one 512-token T0 run per prompt type. Measure prefill, T0, T1, then C1/4/8.
- 33,869 / 31,516 tok/s cold. T0 prose/code/reasoning 398/511/981 tok/s.
  Smoke 7/7, tools/code 10/10 and midpoint retrieval 2/2 (32K and 131K).
- Strict tools probe 2/6 both off and xhigh. Only non-strict and no-call
  controls passed. Strict auto did not emit a call, required typed and
  parallel returned HTTP 500, streaming reported an error. Reproduced.
- H403/H404 use `--mtp-adaptive-verification-alpha 1.5` on the original image.
  H407/H408 use #982 alone and H409/H410 add just #964's graph policy
  and utility functions, holding checkpoint retention and frontend fixed.
  Compare short cold prompts and concurrent decode directly between the
  latter two builds. Keep validation outputs outside Git.

### H402 | Swift MXFP8 control

- Same conditions as H401 with `QWEN4_PROFILE=swift-mxfp8`. Same loaded
  memory, KV capacity and concurrency. Cold prefill 27,415 / 25,434 tok/s.
  T0 prose/code/reasoning 348/450/782 tok/s. Smoke 7/7, tools/code 10/10
  and midpoint retrieval 2/2. Strict tools 2/6 off and 2/6 xhigh, with the
  same four failures as H401. Both tokenizers use special delimiter IDs
  248058 and 248059. This makes #982 the first correctness candidate.

### H404 | Swift adaptive verification

- H402 plus alpha 1.5. T0 code 450 → 564 tok/s with a wide 463 to 649 range
  for the candidate. At T1, 443 → 469. T0 prose 348 → 360. T0 reasoning
  stayed at 782. C1/4/8 changed from 329/865/1416 to 315/883/1390.
  Tools/code 10/10. Inconclusive given acceptance variation and the C1 drop.
- H411 will combine H404 and H408 and test against H408 on ten new coding
  turns (8K and 32K, temperature 0, seed 137, 1,024 tokens). Require ≥5%
  pooled gain and repeat the concurrency comparison. These turns measure
  speed only. Keep the existing alpha if it fails to generalize.

### H403 | JMNI adaptive verification

- H401 plus alpha 1.5. T0 code step time improved from 5.80 to 5.44 ms
  while accepted tokens per round fell from 2.98 to 2.49. Code throughput
  fell from 511 to 457 tok/s at T0 and from 564 to 504 at T1.
  The VRAM arithmetic case returned empty content (9/10 overall).
  Rejected for JMNI. Revisit with a different set of captured graph sizes.

### H405/H406 | Larger prefill chunks

- Deferred on both profiles. An independent export at `PREFILL_CHUNK=8192`
  needs room for a ~43 GiB core plus new kernels. The filesystem had 42 GiB
  free after the Rust builds. A RAM-backed core in the 63 GiB shared-memory
  filesystem would compete with pinned PLE, host cache and compilation.
  We kept both existing exports. Revisit with separate storage and
  compare KV capacity, long retrieval and TTFT before adopting.

### H407 | JMNI with Hyperflare #982

- The same two sets of six requests went from 2/6 to 6/6 each. Three fresh
  functions with string and integer arguments across auto/required and
  off/xhigh passed 12/12. Smoke 7/7 and midpoint retrieval 2/2.
- Cold 32K/131K throughput shifted by less than 0.5%. T0 step medians changed
  by less than 2%, while raw T0 code throughput dropped to 492 tok/s.
  Ordinary tools/code fell to 8/10 (wrong symbol, empty VRAM answer).
- Provisional correctness win. H412/H413 will repeat with the fixed and
  original builds in reverse order, three tool suites and five streams per
  prompt and temperature on each. Check for recurring losses before promotion.

### H408 | Swift MXFP8 with Hyperflare #982

- Both six-case sets improved from 2/6 to 6/6. Fresh requests 12/12,
  smoke 7/7 and retrieval 2/2. Cold 32K/131K 27,444/25,834 tok/s.
  Ordinary tools/code 9/10 with empty content on the VRAM question.
- T0 348/462/785, T1 347/391/858 tok/s. H415/H414 repeat control then
  candidate using the H412/H413 method. For all four rechecks, also record
  whether increasing only the output budget to 4,096 on the VRAM prompt
  resolves empty answers. Keep the 1,024-token scores unchanged.

### H411 | Swift #982 plus alpha 1.5

- Against H408, T0 code 462 → 534 and T1 code 391 → 479 tok/s on the
  single synthetic prompt. The coding-history holdout slipped 485.52 → 458.11
  tok/s pooled (−5.6%). At 8K it fell 574.63 → 513.29, at 32K it rose
  414.99 → 422.62. Each arm hit the output limit on 5/10 turns.
  Ordinary tools/code scored 8/10. Reject the combination for general use.

### H410 | Swift with the graph selection changes from #964

- Compare with H408. The sum of median cold TTFTs at six sizes from
  240 to 7,936 requested tokens fell from 634 to 627 ms. At 32K/131K,
  throughput changed by less than 0.3%. C8 1,424 → 1,423 tok/s.
  Pooled coding decode 486 → 442 tok/s. No convincing gain. Reject this
  subset and revisit when testing a complete new engine with newer exports.

### H409 | JMNI with the graph selection changes from #964

- Against H407, the six short prompt medians summed to 511 vs 514 ms.
  32K/131K throughput shifted by about 0.1%, C8 1,495 → 1,449 tok/s.
  Pooled coding decode 510 → 481 tok/s. Ordinary tools/code 10/10.
  Reject the partial backport. The full merge also changes checkpoint
  handling, which this test deliberately excluded.

### H412/H413 | JMNI release image and control repeat

- The full Docker build produced the same Rust binary as H407. Both
  strict-tool sets again passed 6/6. With the three repeats included,
  tools/code was 37/40 vs 38/40 on the original engine. Individual runs on
  both builds varied. The initial paired T0 code difference persisted on
  repeat (488 vs 518 tok/s), while T1 reversed (530 vs 437). Verification
  time on repeat was 6.22 vs 6.21 ms for T0 code. There is no established
  general speedup. Keep the fix for the reproduced strict-call failures.
- A separate six-request VRAM arithmetic check per build scored 1/3 at
  1,024 and 3/3 at 4,096 on each build. All four misses ended at the token
  limit. A single question cannot establish a general quality effect.

### H415/H414 | Swift control and release repeat

- Strict tools repeated 6/6 off and 6/6 xhigh on the release build.
  Ordinary tools/code scored 35/40 on the control and 38/40 on the release
  across four passes. Repeat T0 code throughput was 429 vs 490 tok/s,
  but T0 code step time rose from 6.45 to 6.78 ms. Acceptance and prompt
  variance limit interpretation. Swift’s VRAM prompt was 0/3 vs 3/3 at
  1,024 tokens and 3/3 on both at 4,096.
- Retain only #982. The server fixes a repeatable strict-tool error, with
  uncertainty in ordinary decode rates and no claim of general accuracy
  gains. Stop here because the tested speed candidates missed the workload
  threshold and the remaining kernel and precision tests require new exports.
  The original image remains available. See the [watchlist](WATCHLIST.md)
  for the head-only and packed verification candidates.

## Swift and NVIDIA merge, December 16

Test whether retaining NVIDIA's calibrated routed experts and transferring Swift
attention improves the December 12 xhigh benchmark. Use the same single 32 GB
RTX 5090, December 13 image, DFlash2, NVFP4 KV, vision, 8 streams and RAM PLE.
Compare correct answers out of 260 at fixed caps first, then total thinking tokens
and end-to-end time. Target a higher repeated mean than both parents and the
previous 245.5 mean, and check the previous single-pass high of 249 separately.
Check tools (off and xhigh), vision, long retrieval, cold prefill and decode.
Reject broken outputs and report regressions even when total score rises.
Treat overlapping timing ranges as inconclusive. Keep the default unchanged.

```mermaid
graph LR
    N[NVIDIA] --> A[Swift attention]
    S[Swift] --> A
    A --> M[MXFP8 projections]
    A --> D[Other dense weights identical, skipped]
    S --> R[Swift experts and NVIDIA attention]
    N --> R
    M --> C[Swift codes and NVIDIA activation scales]
    S --> C
    C --> B[Reserve final answer space]
    B --> G[Tool guidance]
    G --> V[Verify answers through gateway]
    B --> P[Vote across saved responses]
    C --> F[Keep Swift attention in BF16]
    V --> T[Apply tracing guidance to code only]
    B --> T
    P --> U[Vote across tracing prompts]
    T --> U
```

Test attention first, then measure whether MXFP8 saves memory and latency,
then check which additional Swift tensors changed and test preserving those
together if the attention-only merge falls short. Keep fresh cases for confirmation.

### N | NVIDIA control

On the PR #16 head (`75c7fe8`), use the existing NVIDIA core and the December
12 fixed-cap evaluation. The first pass scored 242/260 (29 tools, 91 tracing,
95 MATH and 27 AIME), with 280,349 thinking tokens and seven capped answers.
All seven smoke checks and both six-case strict tool runs passed. The wider
suite caught an unnecessary database request when deployment details were
missing. Source checksum verification ran during part of this quality pass.
Use a separate run for timing confirmation.

### D | Additional dense transfer rejected

Compared the payloads of 891 shared BF16 text tensors outside the routed experts
and MTP. Only the 130 attention projections differ (2,558,525,440 bytes).
The other 761, including the output head, matched exactly. D would duplicate A
at either precision. Revisit only if the parent revisions change.

### R and C | Restore the Swift expert weights

[Swift's training notes](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B#training-approach)
attribute token reduction to routed blocks. R tests NVIDIA projections over Swift's
W4A16 base. C keeps Swift projections and expert codes with NVIDIA activation
scales. Check each of 30,720 Swift reciprocal global scales against the NVIDIA
weight multiplier before transplanting codes and block scales. The largest
relative difference was below 1.35e-7. This does not establish that the input
scales suit the fine-tuned weights. Reject C if tracing or math regresses or
shift from the Swift reference worsens materially. Confirm on CRUXEval indices
200 through 249 and shuffled MATH level 4 and 5 positions 60 through 84 per
level, disjoint from tuning. Keep generated responses local.

### B | Reserve room for a final answer

Seven NVIDIA responses ran out of space, including three AIME cases. The
[pinned server](https://github.com/NVIDIA/hyperflare-inference/blob/ef77afa6d5269b81b3f82ff317fa18504bedaaaa/helios/src/server/request.rs#L401-L425)
can terminate reasoning early. Test `thinking_token_budget = 7 * max_tokens // 8`
on all thinking requests. Keep prompts, total caps and grading unchanged.
Apply it to controls as well as the selected merge. Count this as a separate
serving experiment. Retain only if fewer truncations translate into higher
scores without losing tool correctness.

### A | NVIDIA experts with Swift BF16 projections

The first pass scored 245/260 (30, 91, 97, 27), 269,732 reasoning tokens,
five caps and 175.9 seconds. Same 25.31 GiB load and 808,256 shared KV
tokens as N. All three AIME misses hit the cap on the same IDs as N. One
run does not resolve a three-point difference. Keep A as the reference
merge and try M for speed and C for shorter reasoning.

### S | Swift BF16 control

New export at the same settings. First pass 244/260 (29, 92, 97, 26),
223,712 thinking tokens, seven caps, 161.9 seconds. Both S and N called
unrequested database tools when deployment details were missing. S added
prose to two call-only responses in the separate thinking-off checks. It
passed all six at xhigh. A gained one point over S while using 46,020 more
thinking tokens, so A alone did not combine both strengths.

### M | MXFP8 conversion of A

First pass 240/260 (30, 85, 99, 26), 249,325 thinking tokens, six caps,
158.4 seconds. The hybrid gained 182,016 shared KV tokens and reached
31,220 tokens/s at 131K. At least four tracing predictions contained broken
answer tags (14, 127, 143, 188). Keep the original grader. Test R and C
before recommending a merge. M clears the memory target but falls below
both parent scores on this pass.

### R | NVIDIA projections on Swift W4A16

The reverse merge scored 241/260 (30, 94, 94, 23). All 12 strict cases
passed. It used 335,865 thinking tokens in 197.9 seconds. Fourteen capped
responses included five MATH and seven AIME cases. The swap improved the
tracing score on this pass while losing Swift's shorter responses. Keep
the Swift projections together with Swift's expert codes in C.

### C | Swift expert codes with NVIDIA activation scales

Preserve NVIDIA's input scales and weight multipliers. Copy Swift's 30,720
packed matrices and matching FP8 block scales along with the 130 attention
projections. The first run scored 244/260 (28, 91, 98, 27) in 135.8 seconds
using 208,426 thinking tokens. It lost two abstention tests (unsupported
warehouse and missing deployment details). Shared-target perplexity was
0.714% above Swift on 1,254 common decode targets. Select C for efficiency
and A for its first-pass score. Repeat both against N and S, including
the public holdout. Keep M and R as reproducible rejected experiments.

### G | Clarify when to use a tool

The calibrated hybrid made unrelated calls on the missing-information
case and substituted valid locations for an unsupported warehouse in
both original passes. Test a general system instruction only when a tools
array is present. Use the same budget as B on two runs of the 30 cases
for N, S and C. Check whether abstention improves without dropping needed
single or parallel calls. Report as a separate intervention and keep the
original failures in the 260-case totals.

### V | Test a general verification prompt on the gateway

Swift BF16 failed the final forced tool request in G. The last of three
failed attempts returned HTTP 500. Stop that trial and count the miss. Exclude
forced calls from guidance on the gateway. Keep the tool instruction for
automatic tool selection and ask the model to double-check ordinary answers.
Run identical prompts on Swift MXFP8 with steering off, C and N. Keep B's
limits. This changes the prompts, so compare only within this group.

### P | Check the cost of voting

Test a more expensive option offline. Use the first B run for all tool
turns to avoid duplicating actions. On the other 230 tasks take the most
frequent extracted answer from the two B runs followed by the two original
runs. Break ties in that order. Skip missing answers and invalid Python
literals. Use Python literal representations, extracted math text and
integer AIME answers. Grade only after choosing. Report the sum of the
included suite times. A multi-response result cannot set a single-pass
record.

### Results and deployment choice

The [full results](validation/2026-12-16/README.md) include all six
exports, per-suite scores, the public holdout, timing ranges, precision
checks and reproduction commands.

- **Original settings.** C averaged 243.5/260, tied with S and above
  A (243) and N (241.5). The mean was below December 12's Swift MXFP8
  result of 245.5. C finished in 145 seconds on average. Its 131K cold
  prefill median across six trials was 31,161 tokens/s, versus 25,471
  for N and 21,571 for S.
- **B.** The reserve helped N most. N scored 252 and 248, C scored
  249 and 247, S scored 247 and 241. A scored 245 once. C took 23% less
  time than N and 19% less than S. Its strict holdout stayed at 78/100.
  Keep the reserve optional. There is no evidence it improves every task.
- **G.** Both runs for N and both for C also failed on the forced call.
  Reject blanket tool guidance.
- **V.** Through llama-swap the hybrid scored 246, Swift MXFP8 scored
  247 and NVIDIA scored 247. The hybrid passed all five abstention cases but
  missed five AIME answers. Leave the extra prompt off by default.
- **P.** Voting gave N 255, C 252 and S 248. C took 549 seconds for this
  result against 149 for a single reserved pass. Keep this as an analysis
  of the errors. Repeating every text request costs too much for the
  interactive profile.

Offer C for faster responses and more KV space, with explicit validation
of tool arguments. Prefer N with the reserve for the highest repeated
score here. C preserves NVIDIA's activation scales without a new calibration
pass. Check those scales on fresh activations before attributing any
remaining gap to quantization. Leave JMNI as the default.

### F | Isolate the attention precision

The original BF16 hybrid A retained NVIDIA expert weights. Compare C against
the same Swift expert codes and NVIDIA input scales with BF16 projections
instead. Require matching overlay hashes, use the same NVFP4 KV and DFlash2,
and keep all request settings. Check the 260 cases with and without the
reserve, strict calls, vision, 100 reserved holdout cases and speed. Repeat
the reserve after restart. A higher mean than C's 248 warrants checking
the precision cost. To lead NVIDIA, exceed 250 on average and 252 in one
pass. Check variation and the holdout before recommending a switch.

### T | Separate tracing instructions from math

Python tracing accounted for 15 of C's 24 misses across both reserved
passes. V recovered tool abstentions but the general verification message
coincided with five AIME misses. Keep B's original text prompts for math
and V's tool guidance only for automatic selection. Screen two general
instructions for tracing Python against the unmodified B prompt on fresh
CRUXEval-O rows 300 through 399. Compare correct counts, output caps and
time over two runs per instruction, reversing order on the second run.
Use one response per question. If either instruction beats the control
on both runs, check the stronger one on rows 600 through 699 and on the
full suite with both parents. Keep the original grader and disclose the
prompt change separately. Do not select by individual test answers.

Neither message beat the control on both runs. Plain scored 97 and 91,
the index instruction scored 93 and 95, and the REPL instruction scored
95 and 96. Reject both as default prompts. Their mistakes differed.

### U | Vote across tracing prompts

On the development rows the most frequent valid Python literal across
plain, REPL and index outputs scored 98 and 96. Break ties in that order.
Use the plain response if all three are invalid. Freeze this policy before
evaluating rows 600 through 699. Compare against the plain responses
from the same runs, reversing request order on the second pass. Require
at least two additional correct answers across 200 comparisons and no
loss greater than one on either pass to justify testing full-suite use.
Keep this separate from the single-response record. Report the cost
even if accuracy improves.

On fresh rows the vote used 600 completions for 200 comparisons.
It gained three correct answers on pass one and
five on pass two. The generation cost grew by a factor of 3.2. Test the
same rule on all 100 Python cases within the 260-task suite. Use each
saved reserved pass as the plain response and keep the other 160 cases
unchanged. Add two tracing runs per pass, in REPL then index order on
pass one, reversed on pass two. Compare F, N, C and S on equal terms.
This tests voting on a known suite, separately from the fresh result.

### F results

F averaged 247/260 (246 and 248) in 156 seconds on the original protocol,
the best two-pass mean in the series. The previous Swift MXFP8 average
was 245.5, with a higher best pass of 249. F took about 7% less time than
S and 18% less than N on average. Its unreserved holdout was lower than
either parent, and the two reserved passes averaged only 246 (243 and
249). Keep F available alongside C, recommend `xhigh` for tool calls,
and keep the default unchanged. The small mean lead is inconclusive
given the variation and the separate holdout.

### U results and final choice

The [tracing vote](validation/2026-12-16/README.md#applying-the-vote-to-the-main-suite)
raised both hybrids to 250/260 on average, compared with N at 251.5 and
S at 247.5. F matched N's best pass of 253. Keep the public experiment
separate from serving. On C the extra work cost about 37 seconds per pass
for two more correct answers. The more expensive four-response vote P
gave F 253 in 589.5 seconds, below N's 255.

Stop here. F reached the highest observed two-pass average at the
original settings, but its single-pass high fell short of 249. C retains
the larger KV pool and shorter coding turns. Extra requests and different
reasoning budgets change the comparison. The holdout and run-to-run
variation do not justify promoting either hybrid to default. New activation
calibration data would justify another controlled weight comparison.

## MXFP8 recalibration and error correction, December 16

Test whether the Swift MXFP8 hybrid at `12055a4` can match NVIDIA's
250/260 with one response per case. Keep NVFP4 experts, MXFP8 attention,
the same RTX 5090, TP1, DFlash2, NVFP4 KV and the seven-eighths reasoning
limit from [the comparison](validation/2026-12-16/README.md).
The hybrid averaged 248/260. Recheck the control before testing changes.
Require two passes averaging at least 250, no strict holdout regression
against the hybrid and no repeatable C1 or cold prefill loss above 5%
before considering a new profile. Confirm any apparent win on fresh
cases. Treat differences within run variation as inconclusive.

```mermaid
graph LR
    C[Calibrated MXFP8 control] --> R[Swift activation scales]
    C --> Q[MXFP8 rounding correction]
    Q --> RQ[Combined candidate]
    R --> RQ
```

First measure expert input distributions on independent text (R).
Next minimize projection output error relative to Swift's original
attention tensors (Q). Only combine changes if their isolated checks
support them. Reject proxy wins that fail the serving comparison.

### C recheck and revised acceptance criteria

A fresh run of the MXFP8 hybrid at the same limits scored 247/260
(30 tools, 93 tracing, 98 MATH, 26 AIME), with no capped responses.
One tracing response had a malformed delimiter. Keep the strict grading.

The requested targets are now the six scores on the
[NVIDIA model card](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4#evaluation)
and at least 90% of [Swift's token savings](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B#benchmarks)
per workload. The 260-case suite is only a local check. Use the two
overlapping single-turn tasks first. Count the entire generated response
per [Swift's scorer](https://github.com/UkisAI/Benchmark_configs/blob/b17d9b9f18c26b6c149471283021c42380dbbf1c/benchmarks/common.py#L132-L144).
The maximum mean is the base minus 90% of the difference between the
published base and Swift counts. Multiply the published median reduction
by 0.9. Do not equate median and mean or pool workloads. Missing median
baselines stay unverified.

| Benchmark | NVIDIA target (%) | Maximum mean tokens | Minimum median reduction |
| --- | ---: | ---: | ---: |
| GPQA Diamond | 86.70 | 5,902 | 28.17% |
| IFBench | 52.58 | 6,185 | 26.28% |
| Terminal-Bench 2.1 | 85.67 | 36,816 | 48.78% |
| AA-LCR | 82.44 | | |
| SciCode | 46.27 | | |
| MMMU-Pro | 73.36 | | |
| DeepSWE v1.1 | | 47,802.4 | 25.47% |
| MMLU-Pro | | 787.9 | 18.99% |
| C-Eval | | 601.4 | 19.26% |
| AIME 2026 | | 14,186.5 | 19.35% |
| LiveCodeBench | | 7,155.2 | 31.59% |

Agent rows count thinking tokens across the whole trial. The two
publishers used different serving configurations, contexts and limits.
The public Swift protocol omits its private dataset and scorer pins.
Start with seed 0, temperature 1, top-p 0.95, top-k 20 and explicit
`xhigh`. Keep errors and truncations in the denominator. A pilot cannot
establish five-seed parity. Screen out candidates that miss either bound
before expanding to the remaining workloads.

### R and Q on the Swift reference

Trace 8,192 tokens in four 2,048-token sequences through the merged
checkpoint with W4A16 experts and BF16 attention for calibration. The
deployed candidate keeps W4A4 and MXFP8. All 40 layers produced 65,536
expert assignments each. 233 of 10,240 expert/layer pairs had no routes.

- R. Searching 16 global scale multipliers on 24 rows per expert reduced
  held-out gate/up squared error by only 0.008%. Keep those scales.
  Layer 22 had an intermediate peak of 9,792 outside the inherited
  range. A broad reduction of down scales helped summed squared error
  but worsened average relative error on separate text by 1.50%.
  Restrict shrinking to ranges of at least 4,096 with at least 32
  observations, keep eight times the observed peak before rounding the
  factor up to a power of two, limit shrinkage to 32x and always cover
  the observed peak. This changed 604 down scales. On the same 4,096
  development tokens, summed squared error fell from 107,496,866 to
  11,200,611, mostly due to one outlier. Mean per-expert relative
  error change was -0.57%, counting zero-error pairs as zero.
- Q. Fit damped second-order rounding on 4,096 tokens. On the next
  2,048 tokens keep only projections with lower output error after
  MXFP8 packing. 129/130 qualified. On the last 2,048 tokens, summed
  squared output error from weight rounding fell 41.85%. This measures
  individual projections on fixed inputs. It excludes activation
  quantization and propagation across layers.
- RQ. Both checks justified a combined export. No benchmark answers
  entered the calibration data. The joint test cannot attribute
  end-to-end effects to either intervention alone.

[Rebuild and grading instructions](validation/2026-12-16/recalibration.md)
include the dataset checks, prompts, output limits and GPU settings.
The corrected model passed 7/7 smoke checks. The pinned container passed
35 tests, including the scale rounding and stale trace regression tests.

### RQ seed 0 and a fixed reasoning limit

GPQA Diamond scored 169/198 (85.35%). All 198 responses reported usage.
The one capped response counted as incorrect and was the only response
without a recognized final letter. Mean and median were 5,071.8 and 929
completion tokens. The mean is 34.15% below the published base and
clears the 5,902 threshold. A single pass needs 172 correct for 86.70%.
The published Swift median of 980 and 31.3% reduction imply an
approximate base median of 1,426. The local median clears the implied
threshold of about 1,025. The base median is inferred from rounded
numbers, not directly measured.

Only two of nine attempts with at least 24,576 reasoning tokens were
correct. Test `--thinking-token-budget 24576` on seed 1 for every GPQA
question. Keep 100,000 total output tokens. This exploratory change
uses the same questions as development and a new seed. It cannot
establish a causal difference from seed 0. Keep both results.

### IFBench reasoning limit

Seed 0 scored 138/300 strict (46.00%) and 164/300 loose (54.67%).
AllenAI's standalone scorer agreed on every answer in both modes.
No requests failed or hit the total cap. All 300 reported usage.
The mean was 6,856.1, above 6,185. The median was 3,183.5.
The 264th completion pushed total usage over the 1,855,500-token
allowance. Of 41 answers with at least 12,288 reasoning tokens, 11
passed strict grading.

For the next screen, set `--thinking-token-budget 12288` for all
300 prompts on seed 1. Keep the 81,920 total cap unchanged. Test actual
accuracy and usage with the cutoff. The original seed and the budget
both change, so this is a search for a candidate, not an isolated estimate
of the effect of limiting reasoning.

### Check whether the shorter runs hold up

With 24,576 reasoning tokens and seed 1, GPQA scored 176/198
(88.89%). Mean output was 4,314.7 tokens, 43.98% below Swift's
published base. Both clear the numerical targets on this pass.
Median output was 1,041, above the approximate ceiling of 1,025.
Twelve responses used the entire reasoning budget. None hit the
total output cap. Repeat the limit with seed 0. Run that check and
the IFBench seed 1 screen together with eight workers each. Scheduling
and sample variation may change scores even at the same seed.

IFBench seed 0 had a 26-answer gap between strict and loose grading.
An offline formatting diagnostic found nine answers that would pass
strict grading if bold markup were removed. All reported evaluations
keep the original answers unchanged. If strict accuracy still misses,
test a single system instruction on all 300 prompts with the seed 1
limit. Keep this variant separate from the public prompt results.

> Follow all explicit constraints, including formatting. Return only the requested content. Use plain text unless the task calls for another format. Before answering, check that the final response satisfies each requirement.

### Results with shorter reasoning

- GPQA seed 0 with the limit scored 162/198 (81.82%). Seven answers
  switched from incorrect to correct and 14 switched the other way
  compared with the first seed 0 run. Of nine answers using the full
  reasoning budget, one was correct. The client resumed after saving
  105 answers. Token counts exclude work interrupted before the
  checkpoint. All 198 questions had a scored completion.
- Across the two limited GPQA seeds, 338/396 (85.35%) fell six answers
  short of the 344 required. Mean output was 4,521.6 and the pooled
  median was 1,114. The single higher score did not repeat. Do not
  choose the best seed or claim that the limit improved accuracy.
- IFBench seed 1 with the limit scored 123/300 strict and 151/300
  loose. AllenAI's standalone scorer agreed with every grade. Of 300
  responses, 43 reached the reasoning limit and none hit the total
  output cap. Mean output fell to 4,964.0 and median output to 3,051.5.
  Both scores missed 52.58%. These runs cannot separate sampling
  variation from the effect of the limit.

### Check a single setting on both tasks

The guidance variant passed 150 of its first 263 completed IFBench
prompts under strict grading. The same prompts yielded 114 passes
without guidance. Test whether one setting transfers across tasks.
Use that exact instruction and 12,288 reasoning tokens on every GPQA
question with seed 1. Retain the full output caps for both. The
setting changes both guidance and budget relative to the 24,576 GPQA
run. It is an exploratory serving configuration.

IFBench seed 1 with guidance passed 169/300 strict and 185/300 loose.
The official scorer matched every grade. Strict grading gained 66
answers and lost 20 against the same seed and limit without guidance.
Mean output was 4,398.4 and median output was 2,543.5. The system
instruction added 42 prompt tokens. One response reported 12,289
reasoning tokens, one above the request. Use the actual usage count.
Check both tasks with the identical guidance and limit on seed 0,
then pool the two complete runs per task. Keep any miss in the report.

### Decision on the corrected export

With the same 12,288 reasoning budget and general guidance on both tasks,
IFBench passed 332/600 strict (55.33%) and 363/600 loose (60.50%).
Both seeds cleared the score and mean output targets. Mean output
was 4,420 tokens and median output was 2,673.5. The public base
median is missing. All 600 grades matched the standalone scorer.

GPQA passed 168 and 169 questions, or 337/396 (85.10%). Matching
86.70% required seven more correct responses. Mean output was 3,481.
The pooled median was 1,138, above the estimated 1,025 threshold.
The separate 24,576 setting cost about 1,040 more tokens per question
and produced just one additional correct answer over both runs.

Stop this sweep. Neither reasoning budget met the GPQA score across
two seeds, and the difference between settings is smaller than the
variation across seeds. More tuning on these questions risks fitting
the test set. Defer the other workloads and throughput tests. Keep the
existing serving profiles unchanged. The temporary export was removed.

[Charts, individual scores and reproduction steps](validation/2026-12-16/recalibration.md#score-and-token-targets)

### Rebuild and measure the corrected export

Reconstructed the corrected export for the missing speed checks. The
calibration input activations and all 129 saved attention corrections
matched their original hashes. The loader packed 80 groups in 0.285 s.
The complete export command took 431.8 s. The separate 4,096-token
trace reached 103 pairs missing from the original calibration.
Five layer/expert pairs still exceeded their revised ranges.

On the original standard speed prompts, C1 medians were 349 prose,
562 code and 928 reasoning tokens/s. Cold 32K and 131K prefill reached
33,614 and 31,223 tokens/s. All five guided coding samples reached the
16,384 total cap. The separate 15-turn coding probe took 84.86 s with
28,562 thinking tokens. The earlier hybrid used 13,683 in 47.22 s.

One local pass with the original reasoning reserve scored 248/260.
Relative to the Swift reference on 1,241 common targets, estimated
perplexity rose 1.94%, vs 0.64% for the earlier hybrid. The improved
projection error did not translate into a consistent end-to-end gain.
Keep the installed profiles unchanged.
[Full settings, ranges and limits](validation/2026-12-16/recalibration.md#throughput-of-the-corrected-build)

### Check the reasoning limit with the same guidance

On all 300 IFBench prompts at seed 1, removing the 12,288 reasoning
limit gave 168 strict passes and 5,969 mean output tokens. With the
limit we measured 169 and 4,398. Both cleared the targets. The limit
saved 26.31% of output tokens in this comparison. The capped run
gained 38 and lost 37 strict passes, so the one-pass difference
cannot establish a quality gain. The 81,920 total limit stayed fixed.
[Paired results and limitations](validation/2026-12-16/recalibration.md#why-request-12288-reasoning-tokens)

## Wider Swift calibration, December 16

At `177f254` the 8,192-token trace missed 233 of 10,240 expert
routes. On 1,241 common top-20 targets the earlier hybrid (C) and
the corrected pilot (P) had estimated perplexity 0.64% and 1.94%
above Swift with BF16 attention and quantized experts.

```mermaid
graph LR
    C[Earlier hybrid] --> P[8K pilot]
    P --> W[Wider calibration]
    W --> V[Independent precision and task checks]
    C --> V
```

- W. Train on 131,072 tokens, collect 32,768 attention rows and use
  independent selection and check documents. Predict fewer unseen
  routes and lower held-out projection error than P on the same inputs.
  Keep the original scaling rule and rounding method.
- V. Check whether W beats P on shared targets from the original audit.
  Compare W with C on new code, math and prose passages using serial
  requests and at most 24 uncached tokens per step. Aim for at most
  1.5% excess shared-target perplexity vs Swift and at least 90% top
  agreement. Require no material regression on the 260 cases, coding
  turns or throughput before considering any change to serving.
  These screens cannot certify the six NVIDIA targets. Use the same
  RTX 5090, image, DFlash2, NVFP4 KV and server settings throughout.

### W. Eight-domain calibration

Supported for coverage and projection error. On 131,072 training
tokens we recorded 41,943,040 expert assignments. Unseen pairs fell
from 233 to 4, and pairs with fewer than 32 observations from 2,433
to 42. We kept 130 attention corrections and changed 776 scales.
On the same independent 4,096 positions, summed squared projection
error measured 688,109 with ordinary packing, 570,829 with P and
335,072 with W. On the full check split, 13, 10 and 1 pairs exceeded
their ranges respectively. Do not use the remaining miss for fitting.
We verified 124,138 overlay tensors before export. Proceed to V.

### V. Paired precision checks

The old +1.94% vs +0.64% figures compare with Swift separately.
On the original nine passages, P vs C was +1.294% in estimated
perplexity. A 10,000-draw passage bootstrap ranged from -1.52%
to +4.26% at the central 95%. This is too little evidence to infer
a broad regression. On a new 60-passage corpus C vs Swift was +1.09%
on 7,165 targets before intersecting with the candidates. Rebuild P
from the saved corrections to compare W with P on the new corpus
as well. Compare all four models on identical positions and give the
paired W vs P uncertainty. Prespecify the same filter for ambiguous
byte fragments across all new runs.

Use the pilot's guided settings on GPQA Diamond, seeds 1 then 0,
with the same choice order, 12,288 requested reasoning tokens,
100,000 total tokens and eight workers. Compare with 337/396 on P
and the 344-correct target. These questions have already informed
serving choices. Treat these runs as regression checks.

The wider fit cleared the mean token limit on GPQA but missed the
accuracy target by eight answers. It scored 165 and 171 on the two
seeds, gaining 21 and losing 22 answers vs P. The mean fell from
3,481.4 to 3,394.1. Stop before repeating IFBench for this candidate.
Local quality was 249/260 vs P at 248 and C at 247. The 15 coding
turns took 84.82 seconds vs 84.86 for P and 47.22 for C. The wider
fit has no demonstrated task advantage. Keep the existing profiles.

The planned three-model precision check gave +1.58% vs Swift on
7,091 common targets, above the 1.5% screen. With P included and
all models restricted to the same 7,048 targets, C measured +1.18%,
P +0.42% and W +1.65%. W vs P was +1.22% (95% passage bootstrap
+0.13% to +2.36%). The sign held but the interval crossed zero
when using just Swift, P and W or excluding five MATH rows from an
earlier public check. V failed the promotion criteria. Keep the
calibration tooling and reproducible inputs for research. The next
useful test would score every target directly from the full logits and
vary the two corrections separately before spending more GPU time
on end-to-end trials.

[Measurements, checksums and commands](validation/2026-12-16/wider-calibration.md)

## Untouched NVIDIA experts with GPTQ-MXFP8 and ExactLeftNull attention, December 17

Test whether keeping untouched NVIDIA ModelOpt W4A4 routed experts while correcting MXFP8 attention error recovers both NVIDIA quality and native `xhigh` Swift token reduction above 30,000 tok/s cold prefill (32K and 131K) and above stock NVIDIA C1 decode on one local RTX 5090. Use unmodified evaluation prompts, native `xhigh`, 100K GPQA and 81,920 IFBench caps, no custom instructions, no reasoning budgets, and no response selection.

```mermaid
graph LR
    E1[E001 Local NX vs MX speed] --> E2[E002 MX_A16 rejected]
    E1 --> E3[E003 AMX RTN MXFP8]
    E3 --> E4[E004 AMX_7BF16_C8K rejected]
    E3 --> E5[E005 AMX_WIDE GPTQ-MXFP8]
    E5 --> E6[E006 AMX_WIDE_ELN20 winner]
```

- E001 (matched local speed, `NX` vs `MX` on one RTX 5090): `MX` reached 33,852 / 31,311 tok/s cold 32K / 131K prefill vs `NX` 27,013 / 25,370, and 366 / 596 / 892 tok/s standard C1 vs `NX` 320 / 491 / 784, refuting the earlier cross-host code decode regression.
- E002 (`MX_A16`, `MX` + `FORCE_MOE_A16=1`): GPQA fell to 337/396 (85.10%) at 6,022.1 mean tokens and slower C1 code/reasoning decode (465 / 761 tok/s). Rejected; falsified W4A4 decode activation mismatch as the sole source of bloat.
- E003 (`AMX`, `nvidia-swift-mxfp8` with RTN MXFP8 attention): cleared GPQA accuracy (344/396) and speed (33,698 / 31,202 prefill; 351 / 527 / 887 C1), but mean GPQA tokens jumped to 6,149.6 (+954 vs BF16 attention `AX`), isolating all-40-layer RTN MXFP8 attention error.
- E004 (`AMX_7BF16_C8K`, 7 low-rank steering layers in BF16 + 33 RTN MXFP8 layers, `PREFILL_CHUNK=8192`): median tokens improved (1,268.5 to 1,185.5), but 131K prefill dropped to 29,274 (<30K) and GPQA stayed at 341/396 and 6,052.9 mean tokens. Rejected.
- E005 (`AMX_WIDE`, 130-matrix GPTQ-MXFP8 `wide.safetensors` on untouched NVIDIA W4A4 experts): cleared GPQA accuracy (344/396), cut GPQA mean to 5,444.1 and median to 1,004.5 (below local `SX` 1,082.5), and held 33,753 / 31,250 prefill. Two-seed IFBench scored 41.83% strict / 50.67% loose at 6,469.8 mean tokens, with residual late-layer steering error (`eL_dW` up to 2.33 on layers 36 to 39).
- E006 (`AMX_WIDE_ELN20`, `wide.safetensors` + `scripts/exact_left_null_mxfp8.py` on layers 36 to 39, `gamma=20`, `rank=16`, `narrow_rank=4`, `0.0e+00` MXFP8 round-trip error):
  - GPQA Diamond (`xhigh`): 347/396 (87.63%) on dev seeds 0/1 at 5,199.7 mean / 1,059.5 median tokens; 340/396 (85.86%) on fresh confirmation seeds 2/3 at 5,157.0 mean; pooled 4-seed (`n=792`) 687/792 (86.74%, clearing NVIDIA 86.70%) at 5,178.4 mean / 1,075.5 median.
  - IFBench (`xhigh`, `n=600`, official AllenAI `regrade.py`): 44.33% strict (266/600, +1.00 pp vs local `NX`, +2.17 pp vs local `SX`) and 53.17% loose (319/600, clearing NVIDIA ModelOpt 52.58% `prompt_loose_accuracy`) at 6,827.2 mean / 3,257.5 median tokens (157 shorter than local `SX`).
  - Full matched `recipe.sh` speed vs local `NX`: 32,996.0 / 31,271.3 tok/s cold 32K / 131K prefill (+22.1% / +23.3%); 356.7 / 597.8 / 893.0 tok/s standard C1 (+11.6% / +21.8% / +13.9%); 371.8 / 547.5 / 885.2 tok/s matched C1 (5/5 natural stops on every group).
  - Precision and sanity checks: 60-passage exact-target full-vocab PPL 3.0257 overall (vs `NX` 3.0339), 2.0465 code (vs `NX` 2.0653), 1.8538 math (vs `NX` 1.8640 and `SX` 1.8583); 990,272 NVFP4 KV tokens; 7/7 smoke; 6/6 strict tools (`xhigh`); 3/3 exact needle retrieval (32K, 131K, 254K); 20/29 valid MMMU-Pro Standard-10 and 16/22 valid MMMU-Pro Vision.

[Full scorecard, per-matrix diagnostics, chart, and reproduction steps](validation/2026-12-17/README.md)
