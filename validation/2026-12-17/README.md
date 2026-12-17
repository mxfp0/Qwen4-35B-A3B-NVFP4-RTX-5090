# Combining NVIDIA NVFP4 quality, Swift token reduction, and >30K prefill on one RTX 5090

`AMX_WIDE_ELN20` keeps untouched `nvidia/Qwen4-35B-NVFP4` ModelOpt W4A4 routed experts, applies 130-matrix Hessian/GPTQ-MXFP8 Swift attention (`wide.safetensors`, -51.3% held-out projection SSE), and refines the 13 late-layer attention projections on layers 36 to 39 with exact monotonic coordinate descent onto the MXFP8 grid (`ExactLeftNull`, `gamma=20`, `rank=16`, `narrow_rank=4`).

All evaluations ran on a single local NVIDIA GeForce RTX 5090 (`32,607 MiB`, `GPU-3231044c-72ff-5269-c80c-3cc9a8a31e8d`) with unmodified prompts, native `reasoning_effort=xhigh`, no custom instructions, no reasoning caps, no effort overrides, and no response selection.

![Progress dashboard](progress-dashboard.png)

## Summary scorecard

| Metric | Target / floor | Local NX (NVIDIA BF16 attn) | Local SX (Swift W4A16) | Prior MX (4o6 + RTN MXFP8) | AMX_WIDE_ELN20 (winner) |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPQA Diamond dev seeds 0/1 (`n=396`) | >= 86.70% (344/396) | 88.13% (349/396) | 87.12% (345/396) | 86.62% (343/396) | **87.63% (347/396)** |
| GPQA Diamond confirmation seeds 2/3 (`n=396`) | unseen seeds | | | | **85.86% (340/396)** |
| GPQA Diamond pooled 4-seed (`n=792`) | >= 86.70% | | | | **86.74% (687/792)** |
| GPQA mean completion tokens (dev / 4-seed) | <= 5,802 (aim 5,742) | 7,834.7 | 4,983.9 | 5,916.0 | **5,199.7 / 5,178.4** |
| GPQA median completion tokens (dev / 4-seed) | ~1,002 | 1,514.5 | 1,082.5 | 1,280.0 | **1,059.5 / 1,075.5** |
| IFBench `prompt_loose_accuracy` (`n=600`, s0/1) | >= 52.58% (NVIDIA ModelOpt) | 51.33% (308/600) | 51.50% (309/600) | | **53.17% (319/600)** |
| IFBench `prompt_strict_accuracy` (`n=600`, s0/1) | >= 43.33% (local NX) | 43.33% (260/600) | 42.17% (253/600) | | **44.33% (266/600)** |
| IFBench mean / median completion tokens | match local SX `xhigh` | 10,582 / 3,972.5 | 6,984 / 3,040 | | **6,827.2 / 3,257.5** |
| Cold 32K prefill (6 trials, tok/s) | > 30,000 | 27,013.4 | | 33,851.5 | **32,996.0 (+22.1%)** |
| Cold 131K prefill (6 trials, tok/s) | > 30,000 | 25,369.6 | | 31,311.4 | **31,271.3 (+23.3%)** |
| Standard C1 prose / code / reasoning (tok/s) | >= NX (320 / 491 / 784) | 319.7 / 490.6 / 784.3 | | 366.1 / 596.4 / 892.4 | **356.7 / 597.8 / 893.0** |
| Matched C1 prose / code / reasoning (tok/s) | >= NX (324 / 489 / 825) | 324.2 / 489.0 / 824.5 | | 369.0 / 578.7 / 930.0 | **371.8 / 547.5 / 885.2** |
| Exact-target full-vocab PPL (7,680 pos) | non-regression vs NX | 3.0339 (+2.39% vs SX) | 2.9630 (ref) | 2.9931 (+1.02%) | **3.0257 (+2.11%)** |
| GPU KV pool (NVFP4 KV, `C=8`, vision on) | >= NX (815,552) | 815,552 | | 990,272 | **990,272 (77 snaps)** |

On dev seeds 0/1 GPQA Diamond, `AMX_WIDE_ELN20` retains 92.4% of local `NX` to `SX` mean token savings (125.1% of Swift's published base-to-Swift reduction) and 105.3% of local median savings while staying within -0.51 pp (`[-3.54, +2.53]`) of `NX` accuracy and +0.51 pp (`[-2.78, +3.79]`) above `SX`. Across all four seeds (`n=792`, seeds 0/1/2/3), it clears the 86.70% NVIDIA floor (`687/792 = 86.74%`) at 5,178.4 mean completion tokens.

On two-seed native `xhigh` IFBench (`n=600`, graded with AllenAI's official `regrade.py`), `AMX_WIDE_ELN20` beats both local `NX` and local `SX` on both seeds in both strict (`134/300`, `132/300`) and loose (`159/300`, `160/300`) accuracy, clears NVIDIA's published 52.58% target by +0.59 pp, and uses 157 fewer mean tokens than local `SX` (`6,827.2` vs `6,984.3`, 104.4% local `NX` to `SX` retention).

## IFBench protocol verification

NVIDIA's published `Qwen4-35B-NVFP4` IFBench score of 52.58% (51.90% BF16) comes from `NVIDIA/Model-Optimizer/skills/modelopt-evaluation/recipes/tasks/aa/ifbench.md`, which specifies `ifbench_pass_at_1_avg-of-5_prompt_loose_accuracy` under `nemo-skills:26.03`. UkisAI's published `Swift-Qwen4-35B-A3B` table reports `prompt_strict_accuracy` (~8 pp lower on this model; `format:sub-bullets` accounts for 42% of the strict-vs-loose gap) and omits `reasoning_effort` in `UkisAI/Benchmark_configs/benchmarks/ifbench.py` (defaulting to `high` rather than `xhigh`, which explains why UkisAI's published 5,820 mean sits below local `xhigh` `SX` at 6,984.3). Both strict and loose accuracy are reported above.

## Root-cause findings and experimental progression

1. Diffing every shared BF16 text tensor between `nvidia/Qwen4-35B-NVFP4` and `AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6` confirmed that only the 130 GDN and QSA attention projections carry learned BF16 fine-tune updates (0.1141% relative Frobenius norm, 73% at +/-1 BF16 ULP).
2. A full 40-layer SVD scan of the 130 Swift deltas (`W_swift - W_nvidia`) showed diffuse high-rank updates in layers 0 to 19 (stable rank 32 to 41), while layers 36 to 39 concentrate 10 of the 13 `stable_rank < 6` steering matrices in the model (`L39.o_proj` stable rank 2.60, with a 3.4x spectral cliff after its top 2 singular values).
3. Two separate mechanisms caused earlier MXFP8 hybrid regressions:
   - Transplanting 4o6 W4A16 expert codes onto NVIDIA W4A4 `input_scale`s caused +553 GPQA tokens and -18 strict IFBench passes, and narrow-corpus `down_proj` scale shrinking clipped `L22.e140` by 130.6x on Python.
   - Naive RTN MXFP8 packing of all 130 attention projections (`E003: AMX`) introduced ~2.66% quantization error against a 0.114% fine-tune delta, adding +954 GPQA tokens over BF16 attention (`AX`, 5,196) on identical NVIDIA W4A4 experts.
4. Replacing RTN MXFP8 attention with the 130-matrix Hessian/GPTQ-MXFP8 attention weights (`wide.safetensors`, -51.3% held-out projection SSE) while keeping NVIDIA W4A4 experts untouched (`E005: AMX_WIDE`) cut GPQA mean tokens from 6,149.6 to 5,444.1 at zero speed loss, but left elevated steering-subspace error on layers 36 to 39 (`eL_dW` up to 2.33x the fine-tune delta) and dipped on IFBench seed 1 (41.83% strict / 50.67% loose).
5. Applying exact monotonic 1-coordinate-per-column `ExactLeftNull` (`ELN20`, `gamma=20`, anchored to `Q_wide`) on layers 36 to 39 (`E006: AMX_WIDE_ELN20`) reduced `eL_dW` by 57.7% to 86.0% across all 13 late-layer matrices with `0.0e+00` MXFP8 round-trip drift, recovering +3 GPQA dev answers, -244 GPQA tokens, +2.50 pp IFBench strict and loose accuracy, and +32 tok/s code decode.

| Run | Configuration | Cold 32K / 131K (tok/s) | C1 prose / code / reas (tok/s) | GPQA s0/1 (`n=396`) | GPQA mean / med | IFBench s0/1 strict / loose | IFBench mean / med | Outcome |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| E001 | Local NX vs MX matched speed | 27,013 / 25,370 vs 33,852 / 31,311 | 320 / 491 / 784 vs 366 / 596 / 892 | 349 vs 343 | 7,835 vs 5,916 | 43.33% / 51.33% (NX) | 10,582 / 3,973 (NX) | Same-GPU speed baseline |
| E002 | `MX_A16` (`MX` + `FORCE_MOE_A16=1`) | 34,636 / 32,090 | 325 / 465 / 761 | 337 (85.10%) | 6,022.1 / 1,269.5 | | | Rejected (falsified W4A4 decode bloat) |
| E003 | `AMX` (`nvidia-swift-mxfp8` RTN) | 33,698 / 31,202 | 351 / 527 / 887 | 344 (86.87%) | 6,149.6 / 1,268.5 | | | Isolated RTN MXFP8 attn bloat |
| E004 | `AMX_7BF16_C8K` (7L BF16 + 33L RTN, chunk 8K) | 31,172 / 29,274 | 346 / 493 / 833 | 341 (86.11%) | 6,052.9 / 1,185.5 | | | Rejected (131K < 30K, 33L RTN bloat) |
| E005 | `AMX_WIDE` (130-mat GPTQ-MXFP8 + NVIDIA W4A4) | 33,753 / 31,250 | 365 / 506 / 849 | 344 (86.87%) | 5,444.1 / 1,004.5 | 41.83% / 50.67% | 6,469.8 / 3,038.5 | Eliminated global bloat; L36-39 drift remained |
| E006 | `AMX_WIDE_ELN20` (`AMX_WIDE` + L36-39 ELN20) | **32,996 / 31,271** | **357 / 598 / 893** | **347 (87.63%)** | **5,199.7 / 1,059.5** | **44.33% / 53.17%** | **6,827.2 / 3,257.5** | **Winner (all gates passed)** |

`E002` to `E005` speeds used the single-trial fast screen (`fast_speed.py`); `E001` and `E006` speeds used the full matched 6-trial prefill / 5-trial C1 `recipe.sh` protocol with identical `request_plan_sha256` (`c1f70548...`).

## ExactLeftNull L36 to L39 per-matrix diagnostics

Running `ExactLeftNull` (`--layers 36-39 --gamma 20 --rank 16 --narrow-rank 4`, snapshot at commit `b67e339`) on `wide.safetensors` completed in 269.3 s on CPU with `0.0e+00` MXFP8 round-trip error on every tensor:

| Layer | Projection | Rank | `eL_dW` before -> after | `eL_dW` cut | Remaining `U_r` sq. error | Flipped entries |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| L36 | `in_proj_qkv` | 16 | 1.146 -> 0.485 | -57.7% | 17.92% | 0.69% |
| L36 | `in_proj_z` | 16 | 1.180 -> 0.355 | -69.9% | 9.05% | 1.31% |
| L36 | `out_proj` | 16 | 2.057 -> 0.551 | -73.2% | 7.17% | 2.61% |
| L37 | `in_proj_qkv` | 16 | 0.839 -> 0.326 | -61.1% | 15.16% | 0.69% |
| L37 | `in_proj_z` | 16 | 1.168 -> 0.337 | -71.1% | 8.34% | 1.31% |
| L37 | `out_proj` | 16 | 1.846 -> 0.369 | -80.0% | 3.99% | 2.56% |
| L38 | `in_proj_qkv` | 16 | 0.895 -> 0.354 | -60.4% | 15.67% | 0.69% |
| L38 | `in_proj_z` | 16 | 1.277 -> 0.372 | -70.9% | 8.49% | 1.30% |
| L38 | `out_proj` | 16 | 2.174 -> 0.447 | -79.4% | 4.23% | 2.56% |
| L39 | `q_proj` | 16 | 0.759 -> 0.314 | -58.6% | 17.12% | 0.69% |
| L39 | `k_proj` | 4 | 1.972 -> 0.276 | -86.0% | 1.96% | 9.35% |
| L39 | `v_proj` | 4 | 2.331 -> 0.333 | -85.7% | 2.04% | 9.37% |
| L39 | `o_proj` | 16 | 1.658 -> 0.310 | -81.3% | 3.49% | 2.58% |

## Independent closure verification (`E006-verify`)

### 1. Exact-target full-vocabulary perplexity (60 passages, 7,680 positions)

| Model | All (7,680) | Code (2,560) | Math (2,560) | Prose (2,560) | Decode `M <= 24` (7,466) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local `SX` (Swift W4A16) | 2.9630 (ref) | 1.9801 | 1.8583 | 7.0696 | 2.9545 |
| Prior `MX` (4o6 + RTN MXFP8) | 2.9931 (+1.02%) | 2.0329 | 1.8459 | 7.1457 | 2.9812 |
| `AMX_WIDE` (E005) | 3.0153 (+1.76%) | 2.0474 | 1.8472 | 7.2485 | 3.0059 |
| **`AMX_WIDE_ELN20` (E006)** | **3.0257 (+2.11%)** | **2.0465** | **1.8538** | **7.3009** | **3.0161** |
| Local `NX` (NVIDIA BF16 attn) | 3.0339 (+2.39%) | 2.0653 | 1.8640 | 7.2538 | 3.0267 |

`AMX_WIDE_ELN20` beats `NX` overall (3.0257 vs 3.0339), on code (2.0465 vs 2.0653), and on math (1.8538 vs 1.8640 and 1.8583 on `SX`), with a slight prose offset (7.3009 vs 7.2538).

### 2. Unseen GPQA Diamond confirmation seeds (seeds 2 and 3)

| Seed | Correct / 198 | Accuracy | `length` caps | Mean completion | Median completion | Mean reasoning |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seed 0 (dev) | 173 | 87.37% | 2 | 5,250.0 | 1,055.0 | 5,012.5 |
| Seed 1 (dev) | 174 | 87.88% | 1 | 5,149.5 | 1,059.5 | 4,897.9 |
| Seed 2 (confirmation) | 172 | 86.87% | 2 | 5,175.2 | 1,044.5 | 4,911.8 |
| Seed 3 (confirmation) | 168 | 84.85% | 1 | 5,138.8 | 1,224.5 | 4,891.6 |
| **Pooled 4-seed (`n=792`)** | **687** | **86.74%** | **6** | **5,178.4** | **1,075.5** | **4,928.5** |

### 3. Full matched speed verification vs local `NX`

Identical GPU (`GPU-3231044c-72ff-5269-c80c-3cc9a8a31e8d`), Docker image (`sha256:f830296d...`), and `request_plan_sha256` (`c1f70548...`), with `transport_complete=True` and `matched_all_finished_naturally=True` on `AMX_WIDE_ELN20`:

| Group | Local `NX` median | `AMX_WIDE_ELN20` median [min, max] | Change | `ELN20` `ms/rnd` | `ELN20` `tok/rnd` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold 32K prefill (6 trials) | 27,013.4 tok/s | **32,996.0** [32,426.5, 33,294.9] | +22.1% | | |
| Cold 131K prefill (6 trials) | 25,369.6 tok/s | **31,271.3** [31,051.7, 31,342.1] | +23.3% | | |
| Standard C1 prose (5 trials) | 319.7 tok/s | **356.7** [340.5, 385.7] | +11.6% | 5.93 ms | 2.14 |
| Standard C1 code (5 trials) | 490.6 tok/s | **597.8** [486.2, 700.9] | +21.8% | 6.18 ms | 3.70 |
| Standard C1 reasoning (5 trials) | 784.3 tok/s | **893.0** [848.8, 981.4] | +13.9% | 6.19 ms | 5.53 |
| Matched C1 prose (5 trials) | 324.2 tok/s | **371.8** [370.8, 381.3] | +14.7% | 5.46 ms | 2.03 |
| Matched C1 code (5 trials) | 489.0 tok/s (4/5 stop) | **547.5** [529.6, 562.4] (5/5 stop) | +12.0% | 5.99 ms | 3.28 |
| Matched C1 reasoning (5 trials) | 824.5 tok/s | **885.2** [835.8, 973.8] | +7.4% | 5.90 ms | 5.23 |

### 4. Smoke, strict tools, needle retrieval, and vision checks

- `scripts/smoke.py`: 7/7 pass (`text_reasoning`, `thinking_off`, `stream`, `tool_call`, `tool_result_roundtrip`, `image`, `concurrent`).
- `scripts/strict_tools.py --effort xhigh`: 6/6 pass (auto, strict auto, typed, no-tool, stream, parallel).
- `scripts/needle.py` at 50% depth: 3/3 exact at 32,781 tokens (`1.1 s`), 131,135 tokens (`4.3 s`), and 253,922 tokens (`8.9 s`).
- `MMMU-Pro Standard-10` (30-item smoke, `xhigh`): 20/29 valid (69.0% valid; 66.7% including 1 HTTP 400 image-slot recipe limit), 0 truncations, mean 4,887 / median 1,114 completion tokens.
- `MMMU-Pro Vision` (30-item smoke, `xhigh`): 16/22 valid official (72.7% valid; 53.3% including 8 HTTP 400 recipe image-limit errors), 0 truncations, mean 4,737 / median 2,089.5 completion tokens.

## Provenance and reproduction

- Published pre-packed checkpoint (default `mxfp0` profile): [mxfp0/Swift-Qwen4-35B-A3B-NVFP4-MXFP8](https://huggingface.co/mxfp0/Swift-Qwen4-35B-A3B-NVFP4-MXFP8) (`0bbcf63c91de2fc4ba72f074e1805c993d02ce79`), verified 42/42 bit-identical compiled weight files on stock Hyperflare export
- Base weights: `nvidia/Qwen4-35B-NVFP4` (`8e5a3e908c39c939720386f56dccabdcc4da79d1`)
- Attention donor: `AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6` (`d2c6c8247b3f24f76fe19ed5aec0163b42a4b06b`)
- Draft model: `RadixArk/Qwen4-35B-A3B-Dflash2` (`cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`)
- Docker image: `qwen4-hyperflare-rtx5090:main-20261213-strict-tools` (`sha256:f830296d72466a02fdf0f0cf0f353f0ef0ffa80c4b79f5e610c010304723d64e`)
- `wide_eln20.safetensors` SHA-256: `6e449e8e10d2584af94b7ed49a6859abd2eb5d93a824d2ae902f820416515978`
- Exported core SHA-256 (`gb202-tp1-202612171030/model.safetensors`): `40a94f18bab14721ea60b5d09879299253810c42f4c1fae03addc760dc6f6bd9`

Generate the base 130-matrix GPTQ-MXFP8 attention file (`wide.safetensors`) from the wider calibration workflow at commit `611296f` (omitting `down_proj` scale edits), refine layers 36 to 39 with `ExactLeftNull` from the experiment snapshot at commit `b67e339`, and export using `SWIFT_ATTENTION_WEIGHTS`:

```bash
git show b67e339:scripts/exact_left_null_mxfp8.py > /tmp/exact_left_null_mxfp8.py
python3 /tmp/exact_left_null_mxfp8.py \
  --base ~/models/nvidia/Qwen4-35B-NVFP4 \
  --ft ~/models/AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6 \
  --init-mxfp8 /path/to/wide.safetensors \
  --layers 36-39 --gamma 20 --rank 16 --narrow-rank 4 \
  --output /path/to/wide_eln20.safetensors

SWIFT_ATTENTION_WEIGHTS=/path/to/wide_eln20.safetensors \
  QWEN4_PROFILE=nvidia-swift-mxfp8 ./export.sh
```

## Scope and limitations

All results were measured on one local RTX 5090 with NVFP4 KV cache and DFlash2 speculative decoding. Private weights, raw generations, and calibration caches remain outside Git. Full Terminal-Bench 2.1, SciCode, full AA-LCR, and full MMMU-Pro were not run in this cycle and remain unverified.
