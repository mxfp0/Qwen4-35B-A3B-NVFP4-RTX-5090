<p align="center">
  <img src="assets/banner.jpeg" alt="Qwen4 35B-A3B on one RTX 5090 with Hyperflare" width="100%">
</p>

# Qwen4 35B-A3B on a single RTX 5090

Serve [mxfp0/Swift-Qwen4-35B-A3B-NVFP4-MXFP8](https://huggingface.co/mxfp0/Swift-Qwen4-35B-A3B-NVFP4-MXFP8)
on one 32 GB RTX 5090 with **990,272 NVFP4 KV tokens, DFlash2 speculative
decoding, vision, and 8 concurrent streams**, packaged in Docker on
[Hyperflare](https://github.com/NVIDIA/hyperflare-inference) (native Rust
`flare` runtime + compiled Blackwell CUDA graphs, zero Python at serve time).

The default checkpoint merges untouched `nvidia/Qwen4-35B-NVFP4` ModelOpt W4A4
routed experts with GPTQ-MXFP8 + ExactLeftNull attention projections from
`ukisai/Swift-Qwen4-35B-A3B`. On one RTX 5090 at native `xhigh` with unmodified
prompts, it retains **100% of NVIDIA NVFP4 GPQA Diamond and IFBench quality**
and **98% of Swift's token reduction** (`92%` GPQA, `104%` IFBench) while
reaching **33.2K tok/s** cold 32K prefill, **31.3K tok/s** at 131K, and
**1,553 tok/s** aggregate decode at `C=8`. See
[validation/2026-12-17/README.md](validation/2026-12-17/README.md) for the full
evaluation, [EXPERIMENTS.md](EXPERIMENTS.md) for profiling and ablation logs,
[CHANGELOG.md](CHANGELOG.md) for release history, and
[WATCHLIST.md](WATCHLIST.md) for tracked upstream work.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero.dark.svg">
  <img alt="Headline numbers: 990,272 NVFP4 KV tokens with vision and C=8, 33.2K peak prefill (254K in 8.90 s), 1,553 tok/s aggregate decode at C=8, 449 tok/s coding-agent decode (5.86 ms T=0 step)" src="assets/hero.light.svg">
</picture>

| | Default configuration (`mxfp0`) |
| --- | --- |
| Checkpoint | [mxfp0/Swift-Qwen4-35B-A3B-NVFP4-MXFP8](https://huggingface.co/mxfp0/Swift-Qwen4-35B-A3B-NVFP4-MXFP8) (NVFP4 W4A4 experts, pre-packed MXFP8 attention, FP8 PLE, BF16 vision/shared/`lm_head`) |
| GPU KV pool | **990,272 tokens** (`15,473` inline 144-byte NVFP4 pages, `77` snapshot slots) + **28 GiB** compressed host DRAM cache (`66,727` slots) |
| Concurrency | **Up to 8 streams** default (**1,553 tok/s** aggregate, `211 tok/s` per stream, `0.11 s` TTFT p50) |
| Vision | **Enabled** (multi-image, cached multimodal prefixes, M-RoPE aligned in DFlash2) |
| Prefill | **33.2K tok/s** at 32K (`0.99 s`), **31.3K tok/s** at 131K (`4.18 s`), **28.6K tok/s** at 254K (`8.90 s`) |
| Single-stream decode (`C=1`) | **355 prose / 510 code / 855 reasoning** tok/s (`T=0`: `374 / 533 / 902` at `5.86–6.27 ms/step`) |
| Coding-agent decode (`8K / 32K / 100K`) | **515 / 443 / 412 tok/s** (**449 tok/s** pooled across 30 turns on `vllm/v1`) |
| Depth decode (`1K -> 500K`, thinking off) | **294 / 297 / 312 / 305 / 280 / 215 tok/s** |
| Long context | **9/9** needle retrieval up to 254K; exact **500K** (`20.5 s`), **750K** (`35.0 s`), and **900K** (`45.6 s`); 248K cached follow-ups in **0.16–0.38 s** |
| Quality, tools & reasoning (`xhigh`) | **86.74%** 4-seed GPQA Diamond (`687/792`; `5,178` mean tok); **53.17%** loose / **44.33%** strict IFBench (`6,827` mean tok); **199/200 (99.5%)** GSM8K (`27.2 s`); **9/10** tool/code eval; **6/6** strict tools (`xhigh` & `off`); **2.9849** exact-target PPL |
| Cold start & VRAM | **~24–31 s** cold start (zero runtime JIT); **32,002 of 32,607 MiB** flat across 254K stress and 900K needle (`0` OOMs) |

## Requirements

- One dedicated 32 GB NVIDIA Blackwell GPU (RTX 5090, SM120; tested headless on
  driver `595.99.02`, CUDA 13.2). `serve.sh` requires `31,000 MiB` free VRAM.
- At least **64 GiB of host RAM** (125 GiB recommended): the FP8 PLE n-gram
  table uses ~19.1 GiB in RAM (`PLE_STORAGE=ram`) and the host prefix cache
  defaults to `PREFIX_CACHE_MEM=32G` (lower to `16G`/`8G` on 64 GiB hosts or
  use [disk-backed PLE](#ple-storage)).
- Docker with the NVIDIA Container Toolkit (`docker run --gpus`). `export.sh`
  and `serve.sh` pass `--security-opt seccomp=unconfined --ulimit memlock=-1:-1`
  for Hyperflare's `io_uring` loader and pinned host tables.
- About **110 GB of free disk** for the default profile (43 GB weights + 45 GB
  exported core + Docker image and kernel caches).

## Quick start

```bash
./install.sh          # build image, download & verify weights, export native GPU core (one-time)
./start.sh            # serve on 127.0.0.1:8041 in the background (~24-31 s startup)
curl http://127.0.0.1:8041/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "swift-qwen4-35b-a3b-nvfp4-hybrid",
  "reasoning_effort": "xhigh",
  "messages": [{"role": "user", "content": "Explain B-trees in two sentences."}],
  "max_tokens": 4096
}'
./stop.sh
```

- **Send `"reasoning_effort": "xhigh"`** in chat requests to match UkisAI's
  Swift token-reduction protocol (the shared Qwen4 chat template defaults to
  `high`).
- **One-time export:** `./install.sh` builds the Rust `flare` binary and pinned
  Python prep stack, fetches `mxfp0/Swift-Qwen4-35B-A3B-NVFP4-MXFP8` and
  `RadixArk/Qwen4-35B-A3B-Dflash2` into `~/models` (using Xet via bundled
  `hf-xet`; set `HF_HUB_DISABLE_XET=1` if your network blocks Xet), and writes
  the reusable core to `~/.cache/flare-mxfp0-qwen4` (~15–20 min on a cold cache).
- **Every start after that:** `./start.sh` (or foreground `./serve.sh` for
  supervisors like llama-swap or systemd) loads the precompiled core in
  **~24–31 seconds** with zero Python and zero JIT.
- **Export options:** Set `KV_FORMAT=fp8` for calibrated FP8 KV pages,
  `MAX_CONCURRENCY=16` for 16-stream CUDA graphs, or `FORCE_MOE_A16=1` for
  W4A16 MoE decode + A4 prefill.

## Profiles

Stop any running profile (`./stop.sh`) before installing or switching profiles.
Use the same `QWEN4_PROFILE` value for `install.sh`, `start.sh`, and `stop.sh`.

| `QWEN4_PROFILE` | Checkpoint | Attention | Port | API model ID | Cache under `~/.cache/` |
| --- | --- | --- | ---: | --- | --- |
| `mxfp0` (default) | `mxfp0/Swift-Qwen4-35B-A3B-NVFP4-MXFP8` | Checkpoint MXFP8 | 8041 | `swift-qwen4-35b-a3b-nvfp4-hybrid` | `flare-mxfp0-qwen4` |
| `jmni` | `JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid` | Checkpoint MXFP8 | 8042 | `qwen4-35b-a3b-nvfp4` | `flare-qwen4` |
| `nvidia` | `nvidia/Qwen4-35B-NVFP4` | BF16 | 8049 | `nvidia-qwen4-35b-nvfp4` | `flare-nvidia-qwen4` |
| `swift-mxfp8` | `AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6` | MXFP8 at export | 8047 | `swift-qwen4-35b-a3b-nvfp4-mxfp8` | `flare-swift-qwen4-mxfp8` |
| `swift-mxfp8-glp` | `AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6` | MXFP8 at export + GLP | 8048 | `swift-qwen4-35b-a3b-nvfp4-mxfp8-glp` | `flare-swift-qwen4-mxfp8-glp` |

```bash
QWEN4_PROFILE=jmni ./install.sh
QWEN4_PROFILE=jmni ./start.sh
QWEN4_PROFILE=jmni ./stop.sh
```

The standalone BF16 Swift profile (`swift`, port `8046`) and historical
local-merge profiles (`nvidia-swift`, `nvidia-swift-mxfp8`, `swift-nvidia-mxfp8`,
`nvidia-swift-calibrated`, `nvidia-swift-calibrated-mxfp8`, plus optional
`SWIFT_ATTENTION_WEIGHTS`) remain available in [config.sh](config.sh) to
reproduce [validation/2026-12-16](validation/2026-12-16/README.md) and
[validation/2026-12-17](validation/2026-12-17/README.md).

## API notes

- **Reasoning:** On by default (`message.reasoning_content` +
  `usage.completion_tokens_details.reasoning_tokens`). Send
  `"reasoning_effort": "xhigh"` (`off`, `low`, `high`, `xhigh`) or disable
  thinking with `"chat_template_kwargs": {"enable_thinking": false}`.
- **Vision:** Standard OpenAI `image_url` parts (base64 data URLs and
  multi-image prompts), cached across turns and reported under
  `usage.prompt_tokens_details.multimodal_tokens`.
- **Tools:** OpenAI `tool_calls` with `"strict": true` grammar support on
  Qwen4's special delimiters (`Hyperflare #982`, verified `6/6` at both `xhigh`
  and `off`).
- **Sampling:** Core defaults are `temperature: 1.0`, `top_p: 0.95`,
  `top_k: 20`; pass `temperature: 0.0` for greedy decoding.
- **Prefix cache & metrics:** `usage.prompt_tokens_details.cached_tokens`
  reports GPU + DRAM hits; pass `stream_options: {"include_usage": true}` when
  streaming. `GET /health` returns `{"status":"ok"}` and `GET /metrics` exposes
  Prometheus counters.

## Benchmarks

All results below are for the default `mxfp0` profile (`C=8`, inline NVFP4 KV,
DFlash2, vision enabled, native `xhigh`) measured on one RTX 5090 on December
17, 2026. [scripts/charts.py](scripts/charts.py) regenerates all `assets/*.svg`
charts from [validation/2026-12-17/bench/mxfp0-default](validation/2026-12-17/bench/mxfp0-default).

### Quality and token reduction (`xhigh`, unmodified prompts)

| Check | Local NVIDIA (`NX`) | Local Swift (`SX`) | Default (`mxfp0`) |
| --- | ---: | ---: | ---: |
| GPQA Diamond dev s0/1 (`n=396`) | 88.13% (349) | 87.12% (345) | **87.63% (347/396)** |
| GPQA Diamond pooled 4-seed s0–3 (`n=792`) | | | **86.74% (687/792)** (clears 86.70%) |
| GPQA mean / median tokens (dev / 4-seed) | 7,835 / 1,514.5 | 4,984 / 1,082.5 | **5,200 / 1,059.5** (**5,178 / 1,075.5**) |
| IFBench loose (`n=600`, AllenAI `regrade.py`) | 51.33% (308) | 51.50% (309) | **53.17% (319/600)** (clears 52.58%) |
| IFBench strict (`n=600`, AllenAI `regrade.py`) | 43.33% (260) | 42.17% (253) | **44.33% (266/600)** |
| IFBench mean / median tokens (`xhigh`) | 10,582 / 3,972.5 | 6,984 / 3,040 | **6,827 / 3,257.5** |
| Exact-target full-vocab PPL (60 passages, 7,680 pos) | 3.0339 (+2.39%) | 2.9630 (ref) | **2.9849 (+0.74%)** (code `2.0156`, math `1.8400`) |
| GSM8K-200 (`C=8`, `T=0`, `xhigh`) | | | **199/200 (99.5%)** in **27.2 s** |
| Tool/code suite ([scripts/tool_code_eval.py](scripts/tool_code_eval.py)) | | | **9/10** (`5/5` tools, strict JSON, CUDA/Rust/VRAM) |
| Smoke & strict tools ([smoke.py](scripts/smoke.py), [strict_tools.py](scripts/strict_tools.py)) | | | **7/7** smoke; **6/6** strict (`xhigh`) & **6/6** (`off`) |

See [validation/2026-12-17/README.md](validation/2026-12-17/README.md) for the
complete ablation log (`E001–E006-verify`), IFBench protocol details, and
reproduction steps.

### Prefill

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/prefill.dark.svg">
  <img alt="Prefill reaches 33.2K tok/s at 32K, 31.3K at 131K, and 28.6K tok/s at 254K (8.90 s TTFT)" src="assets/prefill.light.svg">
</picture>

| Prompt tokens | TTFT | Throughput |
| ---: | ---: | ---: |
| 1,069 | 0.06 s | 17,687 tok/s |
| 4,125 | 0.15 s | 27,106 tok/s |
| 16,422 | 0.50 s | 32,678 tok/s |
| 32,845 | **0.99 s** | **33,231 tok/s** |
| 131,013 | 4.18 s | 31,329 tok/s |
| 254,243 | **8.90 s** | **28,561 tok/s** |

Cold prompt bodies with thinking off and one output token (medians of three
runs per length; TTFT includes HTTP and tokenization).

### Concurrent decode

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/concurrency.dark.svg">
  <img alt="Concurrent decode scales from 335 tok/s at 1 stream to 1,553 tok/s at 8 streams with NVFP4 KV, DFlash2, and vision" src="assets/concurrency.light.svg">
</picture>

| Concurrent streams | Aggregate | Per stream | TTFT p50 |
| ---: | ---: | ---: | ---: |
| 1 | 335 tok/s | 339 tok/s | 0.040 s |
| 2 | 595 tok/s | 300 tok/s | 0.024 s |
| 4 | 922 tok/s | 259 tok/s | 0.112 s |
| **8** | **1,553 tok/s** | **211 tok/s** | 0.111 s |

Simultaneous 1,024-token prose streams with thinking on (`xhigh`), DFlash2,
vision loaded, and the full 990,272-token NVFP4 KV pool available.

### Single-stream and coding-agent decode

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/decode.dark.svg">
  <img alt="Single-stream decode: 355 prose, 510 code, and 855 reasoning tok/s" src="assets/decode.light.svg">
</picture>

| Prompt | Decode (`T=1`) | Decode (`T=0`) | Accept length (`T=1`) |
| --- | ---: | ---: | ---: |
| Prose essay | **355 tok/s** | 374 tok/s | 2.06 |
| Python module with tests | **510 tok/s** | 533 tok/s | 3.19 |
| Math word problem | **855 tok/s** | 902 tok/s | 5.35 |

Median of three 1,024-token streams (`5.82–6.26 ms/step` at `T=1`,
`5.86–6.27 ms/step` at `T=0`). In the matched 5-trial `recipe.sh` comparison
against local NVIDIA NVFP4, standard `C=1` reached `357 / 598 / 893 tok/s`
(`+11.6% / +21.8% / +13.9%`).

**Coding-agent decode** ([scripts/agentbench.py](scripts/agentbench.py), 30
turns across real Python tool-result histories from `vllm/v1`, thinking on,
generated calls never executed):

| History | Decode |
| ---: | ---: |
| 8K tokens | **515 tok/s** |
| 32K tokens | **443 tok/s** |
| 100K tokens | **412 tok/s** |
| Pooled across all 30 turns | **449 tok/s** (`2.64` median accept length) |

### Decode as the context fills

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/depth.dark.svg">
  <img alt="Decode holds 294 tok/s at 1K, 297 at 8K, 312 at 32K, 305 at 131K, 280 at 246K, and 215 tok/s at 500K context" src="assets/depth.light.svg">
</picture>

Only 10 of Qwen4's 40 layers use KV cache; the other 30 are fixed-state Gated
DeltaNet layers. Thinking-off story decode holds at **294 / 297 / 312 / 305 /
280 / 215 tok/s** from `1K` through `500K` context.

### Long context and VRAM

| Check | Result |
| --- | --- |
| Needle retrieval (`32K / 128K / 254K` at 10%, 50%, 90% depth) | **9/9 exact** (`1.11 s / 4.30 s / 9.04 s` mean) |
| Ultra-long single-GPU needle (`500K / 750K / 900K`, 50% depth) | **Exact** at `500,013` (`20.5 s`), `750,134` (`35.0 s`), and **900,319 tokens (`45.6 s`)** |
| Three distinct `250K–254K` prompts back to back | **3/3 exact** (`8.89–9.08 s` each) |
| Three-turn conversation on a `248K` prefix | **3/3 exact**; turns 2 and 3 reused `248,058 / 248,089` cached tokens in **0.38 s / 0.16 s** |
| Resident / peak VRAM (`254K` stress & `900K` needle) | **32,002 of 32,607 MiB** flat (**0** allocator retries or OOMs) |

## How it fits in 32 GB

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/vram.dark.svg">
  <img alt="VRAM budget: 22.88 GiB weights, 1.87 GiB kernels and 57 CUDA graphs, 6.50 GiB NVFP4 KV cache (990,272 tokens, C=8), 0.59 GiB headroom" src="assets/vram.light.svg">
</picture>

- **Weights (`22.88 GiB`):** Untouched NVIDIA ModelOpt W4A4 routed experts,
  pre-packed GPTQ-MXFP8 + ExactLeftNull Swift GDN/QSA attention, BF16 shared
  experts, hyperconnections, indexer, `embed_tokens`, `lm_head`, vision tower,
  and the DFlash2 draft (`--online-mxfp8` + `--draft-head-quantization mxfp8`).
  The 19.1 GiB FP8 PLE n-gram table stays in host RAM by default.
- **Kernels, 57 CUDA graphs & static buffers (`1.87 GiB`):** Prefill, packed
  speculative decode (`C=8`), snapshot, and vision graphs pre-allocated once
  (`2,301` functions).
- **NVFP4 KV cache & snapshots (`6.50 GiB`):** `15,473` inline 144-byte KV
  pages (`128 B` E2M1 + `16 B` E4M3 block-16 scales) = **990,272 KV tokens**
  and `77` snapshot slots, plus a **28.0 GiB** host-DRAM prefix cache
  (`66,727` slots, lossless CPU `ZKV1` compression).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/context.dark.svg">
  <img alt="KV tokens in 32 GB: 990,272 with NVFP4 KV and 8 streams (default), 895,616 at 16 streams, vs. 507,904 with FP8 KV" src="assets/context.light.svg">
</picture>

## Configuration

### Export variables (`export.sh`)

| Variable | Default | Meaning |
| --- | --- | --- |
| `GPU_UUID` / `GPU` | `0` | Single GPU for export, by UUID or index |
| `KV_FORMAT` | `nvfp4` | QSA KV cache format (`nvfp4` default, `990,272` tok at `C=8`; `fp8` fallback) |
| `SPEC` | `dflash2` | `dflash2` (default) or `mtp` on W4A4 profiles (`mxfp0`, `jmni`) |
| `MAX_CONCURRENCY` | `8` | Simultaneous streams baked into CUDA graphs |
| `DRAFT_HEAD_QUANT` | `mxfp8` | Draft `lm_head` precision (`mxfp8` default; `nvfp4` saves ~238 MiB VRAM) |
| `FORCE_MOE_A16` | `0` | Set `1` for W4A16 MoE decode + A4 prefill on W4A4 profiles (`0` required for W4A16 Swift profiles) |
| `CYBER_GLP` | `0` | Set `1` to include [Cyber GLP](#extras-cyber-glp-steering-cyber_glp1) steering |
| `STEERING_DEFAULT` | `0.5` | Default `core_parameters.steering_scale` in `[0.0, 1.0]` when GLP is enabled |
| `STEERING_GGUF` / `STEERING_SIDECAR` | empty | Optional custom Qwen4 GLP v1 `.gguf` or converted `.safetensors` sidecar |
| `SWIFT_ATTENTION_WEIGHTS` | empty | Optional 130-tensor `.safetensors` attention override for `nvidia-swift` / `nvidia-swift-mxfp8` |
| `PREFILL_CHUNK` | `4096` | Prefill chunk size (multiple of 64) |
| `AUTOTUNE_EFFORT` | `default` | `off`, `default`, or `audit` |
| `COMPILE_WORKERS` | `min(nproc, 12)` | Parallel TorchInductor worker budget during export |
| `MODEL_ROOT`, `FLARE_CACHE_DIR` | see `config.sh` | Source weights root and persistent Flare core/kernel cache |

### Runtime variables (`serve.sh` / `start.sh`)

| Variable | Default | Meaning |
| --- | --- | --- |
| `QWEN4_PROFILE` | `mxfp0` | Select a [profile](#profiles) for install, export, start, and stop |
| `PORT` | Profile default | Host port (`8041` for default `mxfp0`) |
| `BIND_ADDRESS` | `127.0.0.1` | Host address to bind (`0.0.0.0` exposes to LAN) |
| `GPU_UUID` / `GPU` | `0` | Single GPU, by UUID or index |
| `SERVED_MODEL_ID` | Profile default | Model ID advertised by `/v1/models` |
| `PLE_STORAGE` | `ram` | PLE embedding table placement (`ram` or `disk`) |
| `PREFIX_CACHE_MEM` | `32G` | Host DRAM prefix cache budget (lower on 64 GiB hosts; `0` disables) |
| `KV_COMPRESSION` | `cpu` | Lossless KV checkpoint compression (`cpu`, `gpu`, or `off`) |
| `SCHEDULER_POLICY` | `balanced` | `balanced` or `throughput` |
| `AUTO_TRUST_LOCAL_DEV` | `1` | Auto-trust the local `local-development` signing key |
| `RESPONSE_METRICS` | `0` | `1` adds per-request timing `metrics` for llama-swap |
| `MIN_FREE_MIB` | `31000` | Free VRAM required before starting |
| `EXTRA_ARGS` | empty | Extra `flare run` flags |

### PLE storage

Keep `PLE_STORAGE=ram` when the 19.1 GiB FP8 n-gram table fits in host RAM.
`PLE_STORAGE=disk` saves ~15.1 GiB of RAM by prefetching rows from NVMe with a
4 GiB host cache. Measured on December 13, 2026 (`jmni`, one stream, Samsung
970 EVO NVMe): prose decode `372 -> 351 tok/s` (`-5.8%`), step time
`5.29 -> 5.63 ms` (`+6.4%`), 26K–29K Python TTFT `832 -> 1,069 ms` (`+28.5%`),
32K synthetic TTFT `981 -> 1,004 ms` (`+2.3%`).

## Extras: Cyber GLP steering (`CYBER_GLP=1`)

Opt-in post-layer residual steering using
[msuiche/Qwen4-35B-A3B-msuiche-cyber-GLP-L39](https://huggingface.co/msuiche/Qwen4-35B-A3B-msuiche-cyber-GLP-L39)
(`qwen4-perlayer-glp.gguf`, 39 × 8,192-d vectors for layers 1–39):

```bash
CYBER_GLP=1 ./install.sh          # or on an existing install: CYBER_GLP=1 ./export.sh
./start.sh
```

Override the scale per request in `[0.0, 1.0]` via
`"core_parameters": {"steering_scale": 1.0}` without restarting (default `0.5`,
`0.0` disables; prefix cache entries isolate by scale). Custom GLP v1 files can
be passed via `STEERING_GGUF` or `STEERING_SIDECAR`.

## llama-swap

[examples/llama-swap.yaml](examples/llama-swap.yaml) routes the default `mxfp0`
profile alongside optional `jmni`, `nvidia`, and `swift-mxfp8` / `-glp` IDs on
llama-swap v263. Install only the profiles you want with the GPU idle, replace
`/path/to` with the parent directory of this checkout, and remove unused
entries from both `models` and `members`:

```bash
./install.sh                                # default mxfp0 Swift/NVIDIA merge
QWEN4_PROFILE=jmni ./install.sh             # optional JMNI
QWEN4_PROFILE=nvidia ./install.sh           # optional NVIDIA
QWEN4_PROFILE=swift-mxfp8-glp ./install.sh  # optional Swift + GLP aliases
```

`serve.sh` replaces itself with `docker run` (`qwen4-35b-a3b-${PORT}-${PID}`)
so `cmdStop` cleanly unloads the previous container before swapping (~30 s
startup). `RESPONSE_METRICS=1` emits per-request TTFT and ITL metrics for
llama-swap's activity columns.

## Validation and patches

```bash
python3 scripts/smoke.py http://127.0.0.1:8041 swift-qwen4-35b-a3b-nvfp4-hybrid
python3 scripts/strict_tools.py http://127.0.0.1:8041 swift-qwen4-35b-a3b-nvfp4-hybrid
```

- **Scripts:** [smoke.py](scripts/smoke.py) (7 checks),
  [strict_tools.py](scripts/strict_tools.py) (`--effort xhigh` / `off`),
  [tool_code_eval.py](scripts/tool_code_eval.py) (10 deterministic T=0 cases),
  [needle.py](scripts/needle.py), [bench.py](scripts/bench.py)
  (`decode`, `prefill`, `depth_decode`, `needle`, `stress`, `concurrency`, `gsm8k`),
  and [agentbench.py](scripts/agentbench.py).
- **Patches:** [nvfp4_kv_cache.py](patches/nvfp4_kv_cache.py) (inline 144-byte
  NVFP4 QSA KV cache), [inference_pr736_merge.patch](patches/inference_pr736_merge.patch)
  (VMM snapshot zeroing), `Hyperflare #982` (strict Qwen4 tool delimiters),
  [flare_response_metrics.py](patches/flare_response_metrics.py),
  [radixark_ple_scale.py](patches/radixark_ple_scale.py),
  [swift_mxfp8.patch](patches/swift_mxfp8.patch) (export-time MXFP8 for
  BF16-attention Swift profiles), and
  [glp_residual_steering.py](patches/glp_residual_steering.py).
- **Reports:** [2026-12-17 closure](validation/2026-12-17/README.md),
  [2026-12-16 merges](validation/2026-12-16/README.md),
  [2026-12-15 NVIDIA](validation/2026-12-15/README.md),
  [2026-12-13 strict tools](validation/2026-12-13/README.md),
  [2026-12-12 Swift](validation/2026-12-12/README.md),
  [2026-12-10 JMNI](validation/2026-12-10/README.md).

## Credits, files, and license

- Qwen team ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)),
  NVIDIA ([nvidia/Qwen4-35B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-NVFP4),
  [Hyperflare](https://github.com/NVIDIA/hyperflare-inference)), UkisAI
  ([ukisai/Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B)),
  Adrien Brault ([Swift NVFP4A16 4o6](https://huggingface.co/AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6)),
  JMNI-Labs ([NVFP4 Hybrid](https://huggingface.co/JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid)),
  RadixArk ([DFlash2 draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)),
  Matt Suiche ([Cyber GLP](https://huggingface.co/msuiche/Qwen4-35B-A3B-msuiche-cyber-GLP-L39)),
  and Local Inference Lab ([hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes),
  [flashinfer](https://github.com/local-inference-lab/flashinfer)).

| Path | Purpose |
| --- | --- |
| [`Dockerfile`](Dockerfile), [`config.sh`](config.sh) | Pinned Rust/Python build, profile defaults, ports, and revisions |
| [`build.sh`](build.sh), [`export.sh`](export.sh), [`install.sh`](install.sh) | Build Docker image, fetch weights, and compile the GPU core |
| [`serve.sh`](serve.sh), [`start.sh`](start.sh), [`stop.sh`](stop.sh) | Foreground and background `flare run` launchers |
| [`patches/`](patches), [`scripts/`](scripts), [`assets/`](assets) | Build/export patches, validation/benchmark scripts, and SVG charts |
| [`validation/`](validation), [`EXPERIMENTS.md`](EXPERIMENTS.md), [`CHANGELOG.md`](CHANGELOG.md), [`WATCHLIST.md`](WATCHLIST.md) | Raw benchmark JSON, ablation logs, release history, and upstream tracking |
| [`examples/llama-swap.yaml`](examples/llama-swap.yaml) | Single-GPU llama-swap routing config |

This repository's code is licensed under the [MIT License](LICENSE). Check the
upstream licenses (Apache-2.0 for Qwen4, NVIDIA NVFP4, Swift, and
`mxfp0/Swift-Qwen4-35B-A3B-NVFP4-MXFP8`) before redistributing weights or
exported cores.
