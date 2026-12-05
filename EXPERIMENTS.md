# Experiments

Evidence log of what worked, what regressed, and what was pruned while tuning
Qwen4 35B-A3B on a single 32 GB RTX 5090 (SM120, PCIe 4.0 x16). Recorded so
future runs do not re-test dead ends or misread confounders.

## Measurement notes and confounders

- **Cold vs. thermally soaked GPU clocks:** An idle RTX 5090 boosts to
  `~3,135 MHz` at `39 °C` and settles to `2,962–2,970 MHz` at `52–55 °C`
  (`13,801 MHz` memory), a `~6%` swing on identical code. Every controlled A/B
  comparison below ran after a thermal pre-soak at steady `2,962–2,970 MHz`.
- **Sampling variance under DFlash2:** At default temperature `1.0`, accept
  length shifts noticeably from run to run on the same binary (for example,
  `376 / 398 / 442 tok/s` across three `code` runs). Check `step_ms` and
  `T=0` runs alongside `T=1` throughput before calling a small delta a win.
- **GSM8K wording ambiguities:** Across every checkpoint and runtime tested
  (`RadixArk`, `JMNI-Labs`, stock SGLang, patched SGLang, Hyperflare v1 and v2),
  all GSM8K-200 misses come from the same five ambiguous word-problem
  interpretations (`#12, #16, #119, #147, #182`), fluctuating between
  `195/200` and `198/200` as batching order changes floating-point tie-breaks.
  All runs scored `20/20` on an untouched 20-problem math/code/logic holdout.

## Where time went: `nsys` profile on Hyperflare v1 (`E103`)

Captured with `nsys profile --trace=cuda,nvtx --cuda-graph-trace=node` on
`RadixArk/Qwen4-35B-A3B-NVFP4` (`438,076` kernel launches):

- **Decode (`95.8%` GPU util):**
  - Dense BF16 GEMM/GEMV (all 40 layers of GDN and QSA projections in BF16):
    **`41.8%`** of decode time (`~4.37 ms/step` at `B=1, W=8`; `~3.92 ms/step`
    at `B=8, W=8`).
  - Routed MoE (`W4A16FusedMoeKernel`): **`28.8%`** (`2.29 ms/step` at `B=1`;
    `3.42 ms/step` at `B=8`).
  - GDN verify (`ScalarGdnFusedVerify`): `440 us/step` (`B=1`), `581 us/step`
    (`B=8`).
  - GDN `_commit` (`gdn_recovery.py`): `155 us/step` (`B=1`), `283 us/step`
    (`B=8`).
  - DFlash2 draft kernels (conv, norm, RoPE, shortlist top-k, selector walk):
    directly targeted by `hyperflare-recipes` PR `#166`.
- **Cold 32K prefill (`1,373 ms`):**
  - Dense BF16 GEMM: **`506.6 ms` (`36.6%`)**.
  - QSA attention (`SelectedPositionPagedForward`): `273.0 ms` (`19.7%`).
  - QSA indexer: `164.3 ms` (`11.9%`).
  - HyperConnection (`PackedCombineNorm` `80.6 ms` + `projection_gate` `60.6 ms`)
    + PLE (`~5 ms`): **`~146 ms` (`10.6%`)** — directly targeted by PR `#160`.
  - Routed MoE: `139.0 ms` (`10.0%`).

This profile drove every subsequent experiment.

## What worked (shipped)

| Experiment | Change | Measured effect (RTX 5090, soaked `~2,970 MHz`) |
| --- | --- | --- |
| **Switch to Hyperflare (v1)** | Replace SGLang with static Rust `flare` + compiled SM120 CUDA graphs (`PR #732` FP8 PLE + `PR #167`) | Restored vision; KV `262K -> 450.5K` (+28 GiB DRAM cache); concurrency `1 -> 8` (`1,224 tok/s`); prefill `~2×` (`20.6K–23.5K`); cold start `~2 min -> ~35 s`; `0` allocator retries |
| **E300: Hybrid checkpoint + Stage 2 stack** | `JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid` (MXFP8 GDN/QSA + calibrated FP8 KV scales) + Hyperflare `v0.6.1` + PRs `#734/#736/#160/#166` + `flashinfer@3c5c7b1488` | GPU weights `24.0 -> 23.1 GiB`; KV `+110K` (`561K` at `C=8`); prefill `23.5K -> 29.4K` at 32K (`+25%`), `20.6K -> 24.7K` at 254K (`12.33 s -> 10.29 s`); coding-agent `342 -> 411 tok/s` (`8.15 -> 6.76 ms/step` on 8K/32K); cold start `~35 s -> 24–29 s`; GSM8K `197/200`, holdout `20/20` |
| **E300_runtime: Adaptive verification ON (after PR `#166`)** | Keep default adaptive verification active once PR `#166` pre-slices draft rows to `[1:w]` | Beat `--no-mtp-adaptive-verification` on E300 across the board: prose `T=0/T=1` `+8.6% / +17.6%` (`7.10 ms/step`), code `T=1` `+19.5%`, `C=2/4/8` `+17.7% / +3.4% / +11.6%` (`1,457` vs `1,306`), agent `tool` `+21.1%` |
| **E301_draft_head + E302a: `mxfp8` draft `lm_head`** | `--draft-head-quantization mxfp8` instead of `nvfp4` | Microbenchmark (`[248320, 2048]`): top-1 match vs BF16 jumped `83.9% -> 96.4%` (`top-16` overlap `85.5% -> 92.9%`) for `+66–134 us/step` and `+238 MiB` VRAM. End-to-end: identical `step_ms` (`7.10–7.82 ms`), `T=0` code `+9.8%`, `T=1` prose `+4.4%` / math `+11.5%`, `C=2` `+6.7%`, `C=8` per-stream `+6.6%`, agent pooled `411 -> 419 tok/s` (`al 2.66 -> 2.79`) |
| **E303: `MAX_CONCURRENCY=16`** | Bake 16-stream CUDA graphs (`107` graphs, `7,190` kernels) into the smaller hybrid footprint | Still fits `475,136` KV tokens (`+24.6K` over v1 `C=8`) with zero `C=1` or prefill regression; scales to `1,579 tok/s` at `C=12` and **`2,143 tok/s`** at `C=16` (`146 tok/s`/stream, `1,024`-tok prose; `2,344 tok/s` on `512`-tok screen) |

## What did not work (pruned — do not re-test without a new kernel/engine change)

### Hyperflare / SM120 kernel and flag experiments (December 5)

- **`--no-force-moe-decode-a16` (native W4A4 MoE decode, `E301_micro`):**
  Direct L2-flushed SM120 microbenchmarks on Layer 0 (`256` experts, `top_k=8`,
  `H=2048`, `inter=512`):
  - `W4A16 (default)`: `M=4: 322.0 us`, `M=8: 400.4 us`, `M=16: 446.5 us`,
    `M=32: 521.2 us`, `M=64: 594.9 us`.
  - `W4A4 (default)`: `M=4: 486.4 us`, `M=8: 537.6 us`, `M=16: 603.1 us`,
    `M=32: 649.2 us`, `M=64: 696.3 us` (**17%–51% slower at every `M`** and
    lower activation precision). Keep `--force-moe-decode-a16`.
- **`--native-dense-activations` (W8A8 MXFP8 dense activations, `E301_micro`):**
  Direct L2-flushed SM120 microbenchmarks on `out_proj` (`4096 -> 2048`):
  - `activation_mode=auto` (BF16 activations): `M=4: 90.6 us`, `M=8: 89.4 us`,
    `M=16: 89.9 us`, `M=32: 132.9 us`, `M=64: 156.2 us`, `M=4096: 255.0 us`.
  - `activation_mode=quantized` (`W8A8`): `154.3 / 154.3 / 149.6 / 153.6 / 187.3 / 256.0 us`
    (**20%–72% slower** across `M=4..64`, tied at `M=4096`). Keep default `auto`.
- **`--autotune-effort audit` (`E301_micro`):**
  Tied or slightly slower than `default` across `M=4..64` on both W4A16
  (`319 / 405 / 463 / 528 / 596 us`) and W4A4 (`507 / 542 / 612 / 699 / 719 us`)
  while taking much longer to export. Keep `default`.
- **Dual-stream QSA `qkv_proj` (MXFP8) + `indexer.index_qk_proj` (BF16) overlap (`E302_qsa_overlap`):**
  Direct SM120 microbenchmark on Layer 3 across `M=4, 8, 64`:
  `204.7 -> 224.0 us` (`+19.3 us`), `202.5 -> 224.6 us` (`+22.0 us`),
  `238.4 -> 257.1 us` (`+18.6 us`) — **`+186 to +248 us` slower** across 10
  QSA layers because GDDR7 bandwidth is already saturated and stream
  synchronization adds pure overhead.
- **Custom Triton tuning of GDN `_commit` (`gdn_recovery.py`, `E201_commit`):**
  Tested `num_warps=4`, `ROWS=32`, `evict_first`, dynamic loop bounds, and grid
  swizzling with 128 MB L2 flushes:
  - `B=1`: `90.1 -> 88.1 us` (`1,396 -> 1,429 GB/s`, `-2.0 us`).
  - `B=4`: `348.1 -> 346.1 us` (`1,446 -> 1,454 GB/s`, `-2.0 us`).
  - `B=8`: `694.2 -> 686.1 us` (`1,450 -> 1,467 GB/s`, `-8.1 us`).
  The stock kernel already saturates sustained RTX 5090 R+W bandwidth; not worth
  maintaining a custom fork.
- **`--no-mtp-adaptive-verification` and `--mtp-adaptive-verification-alpha 0.25 / 0.5` (`E101`, `E300_runtime`):**
  On Hyperflare v1 (before PR `#166`), `--no-mtp-adaptive-verification` gave
  `+16K` KV and `+4%–9%` on `code`/`C=8`, while `alpha=0.25/0.5` hurt `C=8`
  (`1,144–1,224` vs `1,316`) and TTFT (`0.18–0.25 s`). Once PR `#166`
  pre-sliced active draft rows to `[1:w]` on `E300`, adaptive verification ON
  flipped to a clear win (`+8.6%` to `+19.5%`). Keep default adaptive ON.
- **`KV_COMPRESSION=gpu` (`GKV1`) and `PREFIX_CACHE_MEM=64G` (`E102b`):**
  GPU KV codec took `~270 MiB` of VRAM workspace and shrank the GPU KV pool by
  `-28,672` tokens (`-4` snapshots). Raising host prefix cache from `32G` to
  `64G` added `+10.1 s` to cold start with slower `131K` cached follow-up
  (`0.050 s` vs `0.046 s`). Keep `KV_COMPRESSION=cpu` (`ZKV1`) and `32G`.
- **`SCHEDULER_POLICY=throughput` (`E102a`, `E300_runtime`):**
  Cut `C=8` TTFT p50 (`0.041 s` vs `0.119 s`), but scored lower `C=8` aggregate
  on both `B0` (`1,241` vs `1,267`) and `E300` (`1,320` vs `1,457`) and dipped
  single-stream `T=1` code (`331` vs `351`). Keep `balanced` default; use
  `throughput` only if queuing TTFT matters more than aggregate decode.
- **`--lock-gpu-clocks`:** Requires a privileged Docker container (`CAP_SYS_ADMIN`).
- **`NVIDIA/hyperflare-inference` PR `#726` (overlapped startup):** Targets
  large host-offloaded models (e.g. 552 GiB) and conflicts heavily with
  `v0.6.1`'s `#723` VMM code; skipped cleanly.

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
  E300 --> E301["E301: W4A4 / W8A8 / audit (pruned)"]
  E300 --> E302q["E302: QSA dual-stream (pruned)"]
  E300 --> E302a["E302a: mxfp8 draft head (545K KV, C=8)"]
  E302a --> E303["E303 DEFAULT: C=16, 475K KV, 2,143 tok/s, 29.2K prefill, 7.12ms agent"]
```
