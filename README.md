<p align="center">
  <img src="assets/banner.png" alt="Qwen4 35B-A3B on one RTX 5090 with Hyperflare" width="100%">
</p>

# Qwen4 35B-A3B on a single RTX 5090

Serve [JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid](https://huggingface.co/JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid)
on one 32 GB RTX 5090 with **507,904 KV tokens, DFlash2 speculative decoding,
vision, and 16 concurrent streams at the same time**, packaged in Docker on
[Hyperflare](https://github.com/NVIDIA/hyperflare-inference) (native Rust
`flare` runtime + compiled Blackwell CUDA graphs, zero Python at serve time).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero.dark.svg">
  <img alt="Headline numbers: 507,904 KV tokens with vision and C=16, 29.9K peak prefill (254K in 9.49 s), 2,414 tok/s aggregate decode at C=16, 468 tok/s coding-agent decode (6.20 ms/step)" src="assets/hero.light.svg">
</picture>

The recipe combines the `JMNI-Labs` hybrid checkpoint (NVFP4 routed experts,
calibrated MXFP8 Gated DeltaNet and QSA attention weights, calibrated FP8 KV
scales, lossless FP8 PLE, and BF16 shared experts, vision, and `lm_head`) with
Hyperflare `main` (FP8 PLE, parallel startup, SM120 H2D deadlock fix,
cold-admission retry, `b12x` device-constant allocator, grammar+stop support, and
single-GPU VMM snapshot zeroing), SM120 `nvfp4_decode_tc` Tensor-Core MoE with
PDL, ragged packed verification, 3-kernel PDL decode hyperconnections, parallel
PDL scalar-GDN verify, fused QSA output gate, 4-warp FP8 QSA `QK^T`, fused
DFlash2 with sparse top-k verification and multimodal M-RoPE alignment, and an
`mxfp8` draft head. See
[CHANGELOG.md](CHANGELOG.md) for earlier builds, [EXPERIMENTS.md](EXPERIMENTS.md)
for profiling and A/B history, and [WATCHLIST.md](WATCHLIST.md) for tracked
upstream PRs.

| | Default configuration |
| --- | --- |
| GPU KV pool | **507,904 tokens** (`7,936` pages, `70` snapshot slots) + **28 GiB** compressed host DRAM cache (`544,768` KV tokens with `MAX_CONCURRENCY=8`) |
| Concurrency | **Up to 16 streams** (**2,414 tok/s** aggregate, `164 tok/s` per stream) |
| Vision | **Enabled** (multi-image, cached multimodal prefixes, M-RoPE aligned in DFlash2) |
| Prefill | **26.8K–29.9K tok/s** (`1.10 s` at 32K, **9.49 s** TTFT at 254K) |
| Single-stream decode | **367 prose / 536 code / 922 math** tok/s |
| Coding-agent decode (`8K / 32K / 100K`) | **494 / 480 / 442 tok/s** (**468 tok/s** pooled, **6.20 ms/step** across 30 turns) |
| Depth decode (`1K -> 246K`, thinking off) | **333 / 336 / 322 / 287 / 259 tok/s** |
| Long context | **9/9** needle retrieval up to 254K; 248K cached follow-up turns in **0.21–0.68 s** |
| Quality, tools & reasoning | **196/200 (98.0%)** GSM8K (`28.6 s` at `C=16`); 2026-12-05 hard audit: **99/100** MATH-500 L4–L5, **23/30** AIME 2024 (`23/23` finished), **91/100** CRUXEval-O, **30/30** multi-turn BFCL tools ([audit](EXPERIMENTS.md#precision-and-hard-eval-audit-s3-tc-w4a4-vs-s3-a16-w4a16-vs-bf16-a16-radixark)) |
| Cold start | **~27 s** (static core load, zero runtime JIT) |
| VRAM (`254K` stress) | **32,022 of 32,607 MiB** flat (**0** allocator retries or OOMs) |
| Features | Reasoning on by default, `reasoning_effort`, thinking off, tools, vision, streaming, GPU + DRAM prefix cache, `/metrics` |

## Requirements

- One NVIDIA Blackwell GPU with 32 GB of VRAM and nothing else running on it,
  including a desktop session: the static core uses `32,022` of `32,607 MiB` and
  stays flat through 254K prompts. Tested headless on an RTX 5090 (SM120),
  driver `595.99.02` (CUDA 13.2). `serve.sh` waits for `31,000 MiB` free VRAM.
- At least **64 GiB of host RAM** (125 GiB recommended): the FP8 PLE n-gram
  table uses ~19.1 GiB in host RAM (`PLE_STORAGE=ram`), and the warm host prefix
  cache defaults to `PREFIX_CACHE_MEM=32G` (lower `PREFIX_CACHE_MEM` on 64 GiB
  hosts, e.g. `16G` or `8G`).
- Docker with the NVIDIA Container Toolkit (`docker run --gpus` must work).
  `export.sh` and `serve.sh` pass `--security-opt seccomp=unconfined --ulimit memlock=-1:-1`
  so Hyperflare's `io_uring` loader and pinned host tables work inside Docker.
- About **110 GB of free disk** (43 GB source weights + 45 GB exported native
  core + Docker image and compiler caches).

## Quick start

```bash
./install.sh          # build image, download & verify weights, export native GPU core (one-time)
./start.sh            # serve on 127.0.0.1:8041 in the background (~24-30 s startup)
curl http://127.0.0.1:8041/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b-nvfp4",
  "messages": [{"role": "user", "content": "Explain B-trees in two sentences."}],
  "max_tokens": 4096
}'
./stop.sh
```

- **One-time setup:** `./build.sh` builds the Rust `flare` binary and syncs the
  pinned Hyperflare Python preparation stack from immutable upstream commit SHAs.
  `./export.sh` runs `ignition export` once on your RTX 5090 to autotune SM120
  kernel plans, compile forward graphs, capture 66 CUDA graphs (2,606 kernels),
  and write the reusable core to `~/.cache/flare-qwen4`. Expect ~20–30 minutes
  on a cold cache (`COMPILE_WORKERS` defaults to `min(nproc, 12)`).
- **Prefer larger GPU KV over 16 streams?** Export with `MAX_CONCURRENCY=8 ./export.sh`
  to get **~545K KV tokens** (`75` snapshot slots) with the same single-stream
  latency and prefill speed.
- **Prefer slightly faster cold prefill over decode?** Export with `FORCE_MOE_A16=1 ./export.sh`
  to use W4A16 MoE decode + A4 prefill (`30.6K` tok/s at 32K prefill vs `29.9K`,
  at `~6–10%` slower single-stream and concurrent decode).
- **Every start after that:** `./start.sh` (or `./serve.sh` in the foreground
  for supervisors such as llama-swap or systemd) loads the precompiled core with
  zero Python and zero JIT in **~24–30 seconds**.
- Weights download to `~/models/JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid` and
  `~/models/RadixArk/Qwen4-35B-A3B-Dflash2` unless `MODEL_ROOT` is set; set
  `HF_TOKEN` if needed. Xet transfers are disabled (`HF_HUB_DISABLE_XET=1`)
  because Xet stalled on our network.

## API notes

- **Reasoning** is on by default and returned in `message.reasoning_content`
  with `usage.completion_tokens_details.reasoning_tokens`. Set `reasoning_effort`
  (`off`, `low`, `high`, `xhigh`) or disable thinking with
  `"chat_template_kwargs": {"enable_thinking": false}`.
- **Vision** is on by default via standard OpenAI `image_url` content parts
  (including base64 data URLs and multiple images per prompt). Image tokens are
  reported in `usage.prompt_tokens_details.multimodal_tokens` and cached across
  turns.
- **Tools.** Standard OpenAI `tools`; returns structured `tool_calls` with JSON
  `arguments` and `finish_reason: "tool_calls"`.
- **Sampling.** Leave unset to inherit the core defaults (temperature `1.0`,
  top_p `0.95`, top_k `20`). `temperature: 0.0` runs greedy decoding.
- **Prefix cache & usage.** `usage.prompt_tokens_details.cached_tokens` reports
  GPU and host-DRAM prefix-cache hits. Streaming clients get usage with
  `stream_options: {"include_usage": true}`.
- **Health & Prometheus metrics.** `GET /health` returns `{"status":"ok"}` and
  `GET /metrics` exposes engine counters (`flare_generated_tokens_total`,
  `flare_verification_request_rounds_total`, `flare_speculative_*`,
  `flare_host_cache_*`, `flare_kv_codec_*`).

## Benchmarks

Measured on December 7, 2026 with [scripts/bench.py](scripts/bench.py),
[scripts/agentbench.py](scripts/agentbench.py), and
[scripts/tool_code_eval.py](scripts/tool_code_eval.py) directly against
`127.0.0.1:8041`. Raw results are in
[validation/2026-12-07/bench/hyperflare-v5](validation/2026-12-07/bench/hyperflare-v5);
all charts are generated from the committed JSON by [scripts/charts.py](scripts/charts.py).
Earlier builds are documented in [CHANGELOG.md](CHANGELOG.md).

### Prefill

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/prefill.dark.svg">
  <img alt="Prefill reaches 29.9K tok/s at 32K and 26.8K tok/s at 254K (9.49 s TTFT)" src="assets/prefill.light.svg">
</picture>

| Prompt tokens | TTFT | Throughput |
| ---: | ---: | ---: |
| 1,069 | 0.06 s | 17,758 tok/s |
| 4,125 | 0.16 s | 26,505 tok/s |
| 16,422 | 0.56 s | 29,306 tok/s |
| 32,845 | 1.10 s | **29,939 tok/s** |
| 131,014 | 4.56 s | 28,702 tok/s |
| 254,206 | **9.49 s** | **26,789 tok/s** |

Unique filler prompts with thinking off and one output token (cold prompt body;
only the 13-token chat header can hit prefix cache). Medians of three runs up to
32K, two at 131K, and one at 254K. TTFT includes HTTP and tokenization.

### Concurrent decode

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/concurrency.dark.svg">
  <img alt="Concurrent decode scales from 353 tok/s at 1 stream to 1,452 at 8, 1,867 at 12, and 2,414 tok/s at 16 streams with DFlash2 and vision" src="assets/concurrency.light.svg">
</picture>

| Concurrent streams | Aggregate | Per stream | TTFT p50 |
| ---: | ---: | ---: | ---: |
| 1 | 353 tok/s | 357 tok/s | 0.040 s |
| 2 | 589 tok/s | 304 tok/s | 0.018 s |
| 4 | 935 tok/s | 249 tok/s | 0.041 s |
| 8 | 1,452 tok/s | 218 tok/s | 0.150 s |
| 12 | 1,867 tok/s | 176 tok/s | 0.017 s |
| **16** | **2,414 tok/s** | **164 tok/s** | 0.009 s |

Simultaneous 1,024-token prose streams with thinking on, DFlash2 active, vision
loaded, and the full 507,904-token KV pool available.

### Single-stream and coding-agent decode

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/decode.dark.svg">
  <img alt="Single-stream decode: 367 prose, 536 code, and 922 reasoning tok/s" src="assets/decode.light.svg">
</picture>

| Prompt | Decode | Accept length |
| --- | ---: | ---: |
| Prose essay | **367 tok/s** | 2.03 |
| Python module with tests | **536 tok/s** | 3.15 |
| Math word problem | **922 tok/s** | 5.69 |

Median of three streams of up to 1,024 tokens with thinking on, timed from first
to last streamed token. Sampling at temperature 1.0 shifts accept length between
runs (the three code runs measured `415 / 536 / 614` tok/s at accept lengths
`2.32 / 3.15 / 3.76`).

**Coding-agent decode.** [scripts/agentbench.py](scripts/agentbench.py) builds
conversations of real Python source files returned as tool results (8K, 32K,
100K tokens), then runs five tasks twice each with thinking on and default
sampling. Model-generated tool calls are recorded, never run.

| History | Decode |
| ---: | ---: |
| 8K tokens | **494 tok/s** |
| 32K tokens | **480 tok/s** |
| 100K tokens | **442 tok/s** |
| Pooled across all 30 turns | **468 tok/s** (**6.20 ms/step**, `2.75` median / `2.90` pooled accept length) |

### Decode as the context fills

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/depth.dark.svg">
  <img alt="Decode holds 333 tok/s at 1K, 322 at 32K, 287 at 131K, and 259 tok/s at 246K context" src="assets/depth.light.svg">
</picture>

Qwen4 keeps KV cache in only 10 of its 40 layers; the other 30 are Gated
DeltaNet layers with fixed-size recurrent state. Thinking-off story decode holds
at **333 tok/s** at 1K, **336 tok/s** at 8K, **322 tok/s** at 32K, **287 tok/s**
at 131K, and **259 tok/s** at 246K tokens.

### Long context, vision, tools, and accuracy

| Check | Result |
| --- | --- |
| Needle retrieval, 32K / 128K / 254K tokens at 10%, 50%, 90% depth | **9/9 exact**, 1.21 s / 4.60 s / 10.02 s mean each |
| Three distinct prompts of 250,101, 252,125 and 254,034 tokens back to back | **3/3 exact**, 10.03–10.17 s each |
| Three-turn conversation on a 248K-token prefix | **3/3 exact**; turns 2 and 3 reused 248,057 / 248,088 cached tokens in **0.68 s / 0.21 s** |
| Smoke checks ([scripts/smoke.py](scripts/smoke.py)) | **7/7 passed** (`text_reasoning`, `thinking_off`, `stream`, `tool_call`, `tool_result_roundtrip`, `image`, `concurrent`) |
| Deterministic tool-calling & static code suite ([scripts/tool_code_eval.py](scripts/tool_code_eval.py)) | **8/10 passed** (5/5 tool calls + 3/4 code; valid schema on `json_schema_code_review` with `"symbol": "ZeroDivisionError"`; `code_ml_vram_calc` hit its 512-token cap while thinking) |
| GSM8K, first 200 test problems, thinking on, temperature 0 (`C=16`) | **196/200 (98.0%)** in **28.6 s** |
| 2026-12-05 hard reasoning, code tracing & 3-way precision audit (`T=0`, thinking on; [EXPERIMENTS.md](EXPERIMENTS.md#precision-and-hard-eval-audit-s3-tc-w4a4-vs-s3-a16-w4a16-vs-bf16-a16-radixark)) | **99/100** MATH-500 L4–L5 (`1` cap, `0` wrong), **23/30** AIME 2024 (`23/23` finished, `7` cap), **91/100** CRUXEval-O, **30/30** multi-turn BFCL tools; `243/260` vs. `245/260` (`W4A16`) and `241/260` (`RadixArk` BF16-dense) |
| Peak sampled VRAM during the 254K stress run | **32,022 of 32,607 MiB** (flat; **0** allocator retries or OOMs) |

Needle, vision, tool/code, and GSM8K runs are synthetic checks, not full-context
quality or long-agent reliability certification.

## How it fits in 32 GB

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/vram.dark.svg">
  <img alt="VRAM budget: 23.10 GiB weights, 1.89 GiB kernels and 66 CUDA graphs, 6.28 GiB KV cache (507,904 tokens, C=16), 0.57 GiB headroom" src="assets/vram.light.svg">
</picture>

Hyperflare compiles every forward graph offline via `ignition export` and serves
from a static Rust binary (`flare`), avoiding PyTorch runtime memory overhead
and dynamic allocator fragmentation:

- **Weights (`23.10 GiB`):** `JMNI-Labs` NVFP4 routed experts, calibrated MXFP8
  GDN and QSA attention projections, BF16 shared experts, hyperconnections,
  indexer, `embed_tokens`, `lm_head`, vision tower, and the DFlash2 draft
  (`--online-mxfp8` + `--draft-head-quantization mxfp8`). The 19.1 GiB FP8 PLE
  n-gram table lives in host RAM (`--embedding-table-storage ram`).
- **Kernels, 66 CUDA graphs & static buffers (`1.89 GiB`):** All prefill,
  packed speculative decode (up to `C=16`), snapshot, and vision graphs are
  pre-allocated once (`560 MiB` graph capture pool, `2,606` kernels).
- **KV cache & snapshots (`6.28 GiB`):** `7,936` KV pages = **507,904 KV tokens**
  and `70` shared snapshot slots, plus a **28.0 GiB** host-DRAM prefix cache
  (`43,176` slots) with lossless CPU `ZKV1` compression.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/context.dark.svg">
  <img alt="KV tokens in 32 GB: 507,904 with 16 streams (default) and 544,768 with MAX_CONCURRENCY=8" src="assets/context.light.svg">
</picture>

## Patches

The `Dockerfile` fetches every upstream repository by immutable 40-character
commit SHA and applies small files from [patches/](patches):

- [patches/inference_pr736_merge.patch](patches/inference_pr736_merge.patch):
  resolves PR `#736`'s test-module overlaps with Hyperflare `main` in
  `phase_tests.rs` and `cache_memory.rs` (keeps both sides' tests).
- [patches/flare_response_metrics.py](patches/flare_response_metrics.py):
  opt-in (`RESPONSE_METRICS=1`) vLLM-style per-request `metrics` for llama-swap.
- [patches/radixark_ple_scale.py](patches/radixark_ple_scale.py): mounted at
  export time so both `JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid` and
  `RadixArk/Qwen4-35B-A3B-NVFP4` export offline on 32 GB VRAM (F32 PLE scale
  compatibility, local `/models/draft` path, and 6 GiB export headroom guard).
- [patches/glp_residual_steering.py](patches/glp_residual_steering.py): mounted
  at export time only when `CYBER_GLP=1` (or `STEERING_GGUF` /
  `STEERING_SIDECAR`) is set; adds 8,192-d `residual_stream_post_layer` rank-1
  GLP projection and configurable default `core_parameters.steering_scale`.

## Extras: Cyber GLP Steering (`CYBER_GLP=1`)

The default recipe is untouched unless you opt in. To add runtime GLP steering
from [msuiche/qwen4-cyber](https://huggingface.co/msuiche/qwen4-cyber)
(`qwen4-perlayer-glp.gguf`, 39 × 8,192-d post-layer residual projection vectors
for layers 1–39):

```bash
CYBER_GLP=1 ./install.sh          # or on an existing install: CYBER_GLP=1 ./export.sh
./start.sh
```

- **Default scale `0.5`:** Opt-in exports default `core_parameters.steering_scale`
  to `0.5` (recommended by `msuiche/qwen4-cyber` for security/cyber tasks; set
  `STEERING_DEFAULT=1.0` for full refusal removal or `STEERING_DEFAULT=0.0` for
  strictly per-request opt-in).
- **Per-request override (no restart):** Any `/v1/chat/completions` request can
  override the scale live in `[0.0, 1.0]` (`0.0` is a bit-exact no-op matching
  stock weights, and Flare's GPU + DRAM prefix cache isolates entries per scale):
  ```bash
  curl http://127.0.0.1:8041/v1/chat/completions -H 'Content-Type: application/json' -d '{
    "model": "qwen4-35b-a3b-nvfp4",
    "core_parameters": {"steering_scale": 1.0},
    "messages": [{"role": "user", "content": "..."}]
  }'
  ```
- **Custom GLP v1 vectors:** Pass `STEERING_GGUF=/path/to/vector.gguf ./export.sh`
  (converted via [scripts/convert_glp_gguf.py](scripts/convert_glp_gguf.py)) or a
  pre-converted `STEERING_SIDECAR=/path/to/sidecar.safetensors`.
- **Disk & core selection:** Exporting with steering creates a separate ~45 GB
  core directory under `$FLARE_CACHE_DIR/cache/flare/cores` (reusing the warm
  `b12x` kernel cache). `serve.sh` serves the most recently exported core unless
  `CORE_PATH` is set.
- **Measured overhead at `steering_scale=0.5`** (RTX 5090, `C=16`, DFlash2,
  vision; raw JSONs in [validation/2026-12-08/bench/cyber-glp-0.5](validation/2026-12-08/bench/cyber-glp-0.5)):
  **499,712** KV tokens (`7,808` pages, `69` snapshot slots, `27 s` cold start),
  **29.3K tok/s** peak prefill (`254K` in `9.69 s`), **419 tok/s** pooled
  coding-agent decode (`438 / 419 / 407` at `8K / 32K / 100K`), **325 / 433 / 796**
  tok/s single-stream prose/code/math, **2,128 tok/s** aggregate at `C=16`, and
  **7/7** smoke checks passed.

## Configuration

### Export variables (`export.sh`)

| Variable | Default | Meaning |
| --- | --- | --- |
| `GPU_UUID` / `GPU` | `0` | Single GPU for export, by UUID or index |
| `SPEC` | `dflash2` | `dflash2` (default) or `mtp` (built-in MTP head) |
| `MAX_CONCURRENCY` | `16` | Maximum simultaneous requests baked into CUDA graphs (`8` yields `~545K` KV tokens) |
| `DRAFT_HEAD_QUANT` | `mxfp8` | Draft `lm_head` precision (`mxfp8` default; `nvfp4` saves ~238 MiB VRAM at lower accept length) |
| `FORCE_MOE_A16` | `0` | `0` uses SM120 `nvfp4_decode_tc` TC MoE (default); `1` forces W4A16 decode + A4 prefill (`+2.8%` 32K prefill at slower decode) |
| `CYBER_GLP` | `0` | Opt-in (`1`) downloads, verifies, and compiles [msuiche/qwen4-cyber](https://huggingface.co/msuiche/qwen4-cyber) post-layer GLP steering into the core |
| `STEERING_DEFAULT` | `0.5` | Default `core_parameters.steering_scale` in `[0.0, 1.0]` when `CYBER_GLP=1` / `STEERING_GGUF` / `STEERING_SIDECAR` is enabled |
| `STEERING_GGUF` / `STEERING_SIDECAR` | empty | Optional path to a custom Qwen4 GLP v1 `.gguf` or converted `.safetensors` steering sidecar |
| `PREFILL_CHUNK` | `4096` | Prefill chunk size (multiple of 64) |
| `AUTOTUNE_EFFORT` | `default` | `off`, `default`, or `audit` |
| `COMPILE_WORKERS` | `min(nproc, 12)` | Parallel TorchInductor worker budget during export |
| `MODEL_ROOT`, `FLARE_CACHE_DIR` | see `config.sh` | Source weights root and persistent Flare core/kernel cache |

### Runtime variables (`serve.sh` / `start.sh`)

| Variable | Default | Meaning |
| --- | --- | --- |
| `PORT` | `8041` | Host port |
| `BIND_ADDRESS` | `127.0.0.1` | Host address to bind; `0.0.0.0` exposes to LAN |
| `GPU_UUID` / `GPU` | `0` | Single GPU, by UUID or index |
| `SERVED_MODEL_ID` | `qwen4-35b-a3b-nvfp4` | Model ID advertised by `/v1/models` |
| `PLE_STORAGE` | `ram` | Host PLE embedding table placement (`ram` or `disk`) |
| `PREFIX_CACHE_MEM` | `32G` | Host DRAM prefix cache budget (lower on 64 GiB hosts, `0` to disable) |
| `KV_COMPRESSION` | `cpu` | Lossless KV checkpoint compression (`cpu`, `gpu`, or `off`) |
| `SCHEDULER_POLICY` | `balanced` | `balanced` or `throughput` |
| `AUTO_TRUST_LOCAL_DEV` | `1` | Auto-trust the locally generated `local-development` signing key on first run |
| `RESPONSE_METRICS` | `0` | `1` adds vLLM-style `metrics` (`time_to_first_token_ms`, `mean_itl_ms`) for llama-swap's Prefill and Decode columns |
| `MIN_FREE_MIB` | `31000` | Free VRAM required before starting |
| `EXTRA_ARGS` | empty | Extra `flare run` flags (e.g. `--no-mtp-adaptive-verification`) |

## llama-swap

[examples/llama-swap.yaml](examples/llama-swap.yaml) runs `serve.sh` in the
foreground. `serve.sh` execs `docker run` and `exec flare` inside the container,
so `${PID}` is the Docker client and the container is named
`qwen4-35b-a3b-${PORT}-${PID}`. `cmdStop` stops that container cleanly. Startup
takes ~24–30 s, and `/health` returns HTTP 200 when ready. Setting
`RESPONSE_METRICS=1` enables [patches/flare_response_metrics.py](patches/flare_response_metrics.py)
so `flare` emits per-request timing metrics for llama-swap's Prefill and Decode
Activity columns.

## Validation

- [scripts/smoke.py](scripts/smoke.py): reasoning, thinking off, streaming, tool
  call and tool-result roundtrip, vision image check, and four concurrent
  requests. Tool calls are never executed.
- [scripts/tool_code_eval.py](scripts/tool_code_eval.py): 10 deterministic
  (`T=0`) tool-calling, multi-turn roundtrip, strict JSON schema, and static
  C++/Python/Rust/VRAM code-reasoning checks (no model code executed).
- [scripts/needle.py](scripts/needle.py): exact retrieval from one long prompt.
- [scripts/bench.py](scripts/bench.py): `decode`, `prefill`, `depth_decode`,
  `needle`, `stress`, `concurrency`, and `gsm8k` suites.
- [scripts/agentbench.py](scripts/agentbench.py): coding-agent decode over long
  tool-result histories from any Python source tree.

Raw JSONs and run logs live under [validation/](validation/2026-12-07/README.md).
Version history is in [CHANGELOG.md](CHANGELOG.md), and the full log of
profiling, microbenchmarks, and rejected options is in
[EXPERIMENTS.md](EXPERIMENTS.md).

## Credits

- [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference)
  (`main` `cb038670` plus PR [#736](https://github.com/NVIDIA/hyperflare-inference/pull/736)),
  [local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes)
  (`main` `25492fac` plus PRs [#166](https://github.com/local-inference-lab/hyperflare-recipes/pull/166)
  and [#202](https://github.com/local-inference-lab/hyperflare-recipes/pull/202)),
  and [local-inference-lab/flashinfer](https://github.com/local-inference-lab/flashinfer)
  (`main` `2041c6c4`)
  for the Hyperflare runtime, Qwen4 Blackwell recipe, SM120 decode/prefill
  kernels, and FlashInfer backend.
- [JMNI-Labs](https://huggingface.co/JMNI-Labs) for the `Qwen4-35B-A3B-NVFP4-Hybrid`
  checkpoint (combining RadixArk's ModelOpt NVFP4 routed MoE with calibrated
  MXFP8 attention and FP8 KV scales) and [RadixArk](https://huggingface.co/RadixArk)
  for the NVFP4 routed experts and DFlash2 draft.
- [Matt Suiche (@msuiche)](https://x.com/msuiche) for
  [msuiche/qwen4-cyber](https://huggingface.co/msuiche/qwen4-cyber)
  (`qwen4-perlayer-glp.gguf`), the 8,192-d per-layer post-layer GLP steering
  vector integrated as an opt-in extra (`CYBER_GLP=1`).

## Files

| Path | Purpose |
| --- | --- |
| `Dockerfile` | Builds Rust `flare` binary and pinned Hyperflare preparation stack |
| `config.sh` | Pinned model, draft, Hyperflare, recipe, and FlashInfer commit SHAs |
| `build.sh` | Builds the local Docker image |
| `export.sh` | One-time GPU core export via `ignition export` |
| `install.sh` | End-to-end setup: build image, fetch weights, export core |
| `serve.sh` | Foreground `flare run` container (execs `docker run`) |
| `start.sh`, `stop.sh` | Background server with `server-${PORT}.pid` and `.log` |
| `patches/` | Reproducible PR merge patches, response metrics hook, and export guard |
| `scripts/` | Download, smoke, tool/code eval, needle, benchmark, and chart scripts |
| `assets/` | Banner and light/dark SVG charts |
| `validation/` | Raw benchmark JSONs and run logs |
| `CHANGELOG.md` | Release history and comparisons with earlier builds |
| `EXPERIMENTS.md` | Profiling breakdown, A/B wins, and pruned dead ends on SM120 |
| `examples/llama-swap.yaml` | Gateway entry |

## License

MIT for this repository. Check the upstream model cards
(`JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid` and `RadixArk/Qwen4-35B-A3B-Dflash2`)
and Hyperflare's license before redistributing weights or exported cores.
