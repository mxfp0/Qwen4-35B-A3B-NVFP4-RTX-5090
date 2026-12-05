<p align="center">
  <img src="assets/banner.png" alt="Qwen4 35B-A3B on one RTX 5090 with Hyperflare" width="100%">
</p>

# Qwen4 35B-A3B on a single RTX 5090

Serve [JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid](https://huggingface.co/JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid)
on one 32 GB RTX 5090 with **475,136 KV tokens, DFlash2 speculative decoding,
vision, and 16 concurrent streams at the same time**, packaged in Docker on
[Hyperflare](https://github.com/NVIDIA/hyperflare-inference) (native Rust
`flare` runtime + compiled Blackwell CUDA graphs, zero Python at serve time).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero.dark.svg">
  <img alt="Headline numbers: 475,136 KV tokens with vision and C=16, 29.2K peak prefill (254K in 10.3 s), 2,143 tok/s aggregate decode at C=16, 411 tok/s coding-agent decode (7.12 ms/step)" src="assets/hero.light.svg">
</picture>

This build combines the `JMNI-Labs` hybrid checkpoint (NVFP4 routed experts,
calibrated MXFP8 Gated DeltaNet and QSA attention weights, calibrated FP8 KV
scales, lossless FP8 PLE, and BF16 shared experts, vision, and `lm_head`) with
Hyperflare `v0.6.1` plus pinned upstream PRs for single-plane FP8 PLE (`#732`),
reclaimed VMM snapshot zeroing (`#736`), parallel startup (`#734`), SM120 fused
Triton prefill kernels (`#160`), and 6-way fused DFlash2 draft kernels (`#166`)
with an `mxfp8` draft head.

| | Hyperflare v2 (default) | Hyperflare v1 (RadixArk) | Patched SGLang (Dec 4) |
| --- | --- | --- | --- |
| KV pool | **475,136 tokens** (7,424 pages, 65 snaps) + 28 GiB host cache (`544,768` at `C=8`) | 450,560 tokens (62 snaps) | 262,144 tokens |
| Concurrency | **Up to 16 streams** (**2,143 tok/s** aggregate, 146/stream) | 8 streams (1,224 tok/s) | 1 stream |
| Vision | **Enabled** (multi-image, cached multimodal prefixes) | Enabled | Disabled (text only) |
| Prefill | **24.7K–29.2K tok/s** (**10.29 s** TTFT at 254K) | 20.6K–23.5K tok/s (12.33 s) | 11.1K–11.8K tok/s (22.62 s) |
| Decode (1 stream) | **285 prose / 398 code / 670 math** tok/s | 268 / 332 / 688 tok/s | 248 / 421 / 660 tok/s |
| Coding-agent (8K–100K) | **408 / 404 / 422 tok/s** (**7.12 ms/step**) | 362 / 346 / 328 tok/s (8.15 ms) | 374 / 372 / 350 tok/s (8.26 ms) |
| Long context | **9/9** needle retrieval up to 254K; 248K cached turns in **0.24–0.26 s** | 9/9; 0.27–0.28 s | 9/9; turn 2 reprocessed |
| Accuracy (GSM8K-200) | **195/200 (97.5%)** in **24.0 s** at `C=16` (`197–198/200` on earlier runs; 20/20 holdout) | 197/200 (98.5%) in 28.7 s | 197/200 (98.5%) |
| Cold start | **~24–29 s** (static core load, zero runtime JIT) | ~35 s | ~2 min warm / ~6 min first |
| VRAM (254K stress) | **31,994 MiB** flat (**0** allocator retries) | 32,018 MiB (0 retries) | 31,602 MiB (16 retries) |

## Requirements

- One NVIDIA Blackwell GPU with 32 GB of VRAM and nothing else running on it,
  including a desktop session: the static core uses `31,994` of `32,607 MiB` and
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
./start.sh            # serve on 127.0.0.1:8041 in the background (~24-29 s startup)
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
  kernel plans, compile forward graphs, capture 107 CUDA graphs (7,190 kernels),
  and write the reusable core to `~/.cache/flare-qwen4`. Expect ~30–45 minutes
  on a 12+ core CPU (`COMPILE_WORKERS` defaults to `min(nproc, 12)`).
- **Prefer larger GPU KV over 16 streams?** Export with `MAX_CONCURRENCY=8 ./export.sh`
  to get **544,768 KV tokens** (`75` snapshot slots) with the same single-stream
  latency and prefill speed.
- **Every start after that:** `./start.sh` (or `./serve.sh` in the foreground
  for supervisors such as llama-swap or systemd) loads the precompiled core with
  zero Python and zero JIT in **~24–29 seconds**.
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

Measured on December 5, 2026 with [scripts/bench.py](scripts/bench.py) and
[scripts/agentbench.py](scripts/agentbench.py) directly against `127.0.0.1:8041`.
Raw results are in [validation/2026-12-05/bench](validation/2026-12-05/bench)
(`hyperflare-v2` and earlier `hyperflare`) alongside the December 4 SGLang
baselines in [validation/2026-12-04/bench](validation/2026-12-04/bench). All
charts are generated from those files by [scripts/charts.py](scripts/charts.py).

### Prefill

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/prefill.dark.svg">
  <img alt="Hyperflare v2 prefill reaches 29.2K tok/s at 32K and 24.7K tok/s at 254K (10.29 s TTFT), 2.2x to 3.6x faster than SGLang" src="assets/prefill.light.svg">
</picture>

| Prompt tokens | Hyperflare v2 TTFT | Hyperflare v2 tok/s | Hyperflare v1 tok/s | Patched SGLang tok/s | vs SGLang |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,069 | 0.05 s | **20,575** | 16,941 | 5,664 | 3.63× |
| 4,125 | 0.16 s | **25,916** | 20,213 | 9,162 | 2.83× |
| 16,422 | 0.57 s | **28,958** | 23,154 | 11,095 | 2.61× |
| 32,845 | 1.12 s | **29,222** | 23,516 | 11,361 | 2.57× |
| 65,565 | 2.31 s | **28,393** | 23,420 | 11,630 | 2.44× |
| 131,014 | 4.71 s | **27,840** | 22,792 | 11,795 | 2.36× |
| 196,598 | 7.32 s | **26,876** | 22,117 | 11,438 | 2.35× |
| 254,206 | **10.29 s** | **24,704** | 20,621 | 11,235 | **2.20×** |

Unique filler prompts with thinking off and one output token (cold prompt body;
only the 13-token chat header can hit prefix cache). Medians of three runs up to
32K, two up to 128K, and one above. TTFT includes HTTP and tokenization.

### Concurrent decode

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/concurrency.dark.svg">
  <img alt="Hyperflare v2 scales from 270 tok/s at 1 stream to 1,251 at 8, 1,579 at 12, and 2,143 tok/s at 16 streams with DFlash2 and vision" src="assets/concurrency.light.svg">
</picture>

| Concurrent streams | Hyperflare v2 aggregate | Per stream | TTFT p50 | Hyperflare v1 | SGLang FP4 KV (no spec) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **270 tok/s** | 273 tok/s | 0.041 s | 252 tok/s | 189 tok/s |
| 2 | **487 tok/s** | 252 tok/s | 0.024 s | 443 tok/s | 325 tok/s |
| 4 | 757 tok/s | 212 tok/s | 0.345 s | 798 tok/s | 615 tok/s |
| 8 | **1,251 tok/s** | 179 tok/s | 0.317 s | 1,224 tok/s | unsupported (max 4) |
| 12 | **1,579 tok/s** | 158 tok/s | 0.168 s | unsupported (max 8) | unsupported (max 4) |
| **16** | **2,143 tok/s** | **146 tok/s** | 0.012 s | unsupported (max 8) | unsupported (max 4) |

Simultaneous 1,024-token prose streams with thinking on, DFlash2 active, vision
loaded, and the full 475,136-token KV pool available.

### Single-stream and coding-agent decode

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/decode.dark.svg">
  <img alt="Single-stream decode: Hyperflare v2 285 prose, 398 code, 670 reasoning tok/s vs Hyperflare v1 268, 332, 688 and patched SGLang 248, 421, 660" src="assets/decode.light.svg">
</picture>

| Prompt | Hyperflare v2 | Accept length | Hyperflare v1 | Patched SGLang | Stock SGLang |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prose essay | **285 tok/s** | 2.00 | 268 tok/s | 248 tok/s | 216 tok/s |
| Python module with tests | **398 tok/s** | 3.06 | 332 tok/s | 421 tok/s | 328 tok/s |
| Math word problem | **670 tok/s** | 5.32 | 688 tok/s | 660 tok/s | 568 tok/s |

Median of three streams of up to 1,024 tokens with thinking on, timed from first
to last streamed token. Sampling at temperature 1.0 shifts accept length between
runs (Hyperflare v2's three code runs measured `376 / 398 / 442` tok/s at accept
lengths `2.81 / 3.06 / 3.46`).

**Coding-agent decode.** [scripts/agentbench.py](scripts/agentbench.py) builds
conversations of real Python source files returned as tool results (8K, 32K,
100K tokens), then runs five tasks twice each with thinking on and default
sampling. Model-generated tool calls are recorded, never run.

| History | Hyperflare v2 (default) | Hyperflare v1 | Patched SGLang | Stock SGLang |
| ---: | ---: | ---: | ---: | ---: |
| 8K tokens | **408 tok/s** | 362 tok/s | 374 tok/s | 303 tok/s |
| 32K tokens | **404 tok/s** | 346 tok/s | 372 tok/s | 327 tok/s |
| 100K tokens | **422 tok/s** | 328 tok/s | 350 tok/s | 294 tok/s |
| Time per DFlash2 step, all 30 turns | **7.12 ms** | 8.15 ms | 8.26 ms | 9.61 ms |

Fused DFlash2 draft kernels (PR `#166`), calibrated MXFP8 dense weights, and the
`mxfp8` draft head cut pooled step latency to `7.12 ms` and raised median accept
length from `2.64` to `2.91`, beating patched SGLang across 8K, 32K, and 100K
histories while keeping vision and 16-stream concurrency active.

### Decode as the context fills

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/depth.dark.svg">
  <img alt="Hyperflare v2 decode holds 268 tok/s at 1K, 250 at 32K, 253 at 131K, and 220 tok/s at 246K context" src="assets/depth.light.svg">
</picture>

Qwen4 keeps KV cache in only 10 of its 40 layers; the other 30 are Gated
DeltaNet layers with fixed-size recurrent state. Thinking-off story decode holds
at **268 tok/s** at 1K, **255 tok/s** at 8K, **250 tok/s** at 32K, **253 tok/s**
at 131K, and **220 tok/s** at 246K tokens.

### Long context, vision, and accuracy

| Check | Result |
| --- | --- |
| Needle retrieval, 32K / 128K / 254K tokens at 10%, 50%, 90% depth | **9/9 exact**, 1.2–1.3 s / 4.8 s / 9.9–10.4 s each |
| Three distinct prompts of 250,101, 252,125 and 254,034 tokens back to back | **3/3 exact**, 10.1–10.4 s each |
| Three-turn conversation on a 248K-token prefix | **3/3 exact**; turns 2 and 3 reused 248,057 / 248,088 cached tokens in **0.26 s / 0.24 s** |
| Six-turn conversation on a 60K-token prefix | Turns 2–6 reused 60,020–60,104 cached tokens in **0.043–0.053 s** each |
| Vision checks (single image + two-image prompt) | Passed; repeat two-image prompt hit 169/169 `cached_tokens` (`128` image tokens) |
| GSM8K, first 200 test problems, thinking on, temperature 0 (`C=16`) | **195/200 (97.5%)** in **24.0 s** (`197–198/200` on earlier `C=16/C=8` runs; 20/20 math/code/logic holdout) |
| Peak sampled VRAM during the 254K stress run | **31,994 of 32,607 MiB** (flat; **0** allocator retries or OOMs) |

All five GSM8K misses (`#12, #16, #119, #147, #182`) come from the same wording
ambiguities seen across the `RadixArk` and SGLang baselines. Needle, vision,
holdout, and GSM8K runs are synthetic checks, not full-context quality or
long-agent reliability certification.

## How it fits in 32 GB

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/vram.dark.svg">
  <img alt="Hyperflare v2 VRAM: 23.10 GiB weights (Hybrid NVFP4/MXFP8 target, vision, DFlash2), 2.17 GiB kernels and 107 CUDA graphs, 5.97 GiB KV cache (475,136 tokens, C=16), 0.60 GiB headroom" src="assets/vram.light.svg">
</picture>

Hyperflare compiles every forward graph offline via `ignition export` and serves
from a static Rust binary (`flare`), avoiding PyTorch runtime memory overhead
and dynamic allocator fragmentation:

- **Weights (`23.10 GiB`):** `JMNI-Labs` NVFP4 routed experts, calibrated MXFP8
  GDN and QSA attention projections, BF16 shared experts, hyperconnections,
  indexer, `embed_tokens`, `lm_head`, vision tower, and the DFlash2 draft
  (`--online-mxfp8` + `--draft-head-quantization mxfp8`). The 19.1 GiB FP8 PLE
  n-gram table lives in host RAM (`--embedding-table-storage ram`).
- **Kernels, 107 CUDA graphs & static buffers (`2.17 GiB`):** All prefill,
  speculative decode (up to `C=16`), snapshot, and vision graphs are
  pre-allocated once.
- **KV cache & snapshots (`5.97 GiB`):** `7,424` KV pages = **475,136 KV tokens**
  and `65` shared snapshot slots, plus a **28.0 GiB** host-DRAM prefix cache
  (`43,176` slots) with lossless CPU `ZKV1` compression.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/context.dark.svg">
  <img alt="KV tokens in 32 GB: SGLang cookbook 32,768; SGLang DFlash2+vision 182,592; SGLang patched text-only 262,144; Hyperflare v1 C=8 450,560; Hyperflare v2 C=16 default 475,136; Hyperflare v2 C=8 544,768; SGLang no-spec FP4 KV 630,208" src="assets/context.light.svg">
</picture>

## Patches

The `Dockerfile` fetches every upstream repository by immutable 40-character
commit SHA and applies three small files from [patches/](patches):

- [patches/inference_pr736_tests.patch](patches/inference_pr736_tests.patch):
  cleanly rebases PR `#736`'s unit test in `phase_tests.rs` onto `v0.6.1`.
- [patches/recipes_pr166_merge.patch](patches/recipes_pr166_merge.patch):
  resolves the three-file overlap between PR `#167` (Qwen4-35B) and PR `#166`
  (6-way DFlash2 fusion + M-RoPE alignment).
- [patches/flare_response_metrics.py](patches/flare_response_metrics.py):
  opt-in (`RESPONSE_METRICS=1`) vLLM-style per-request `metrics` for llama-swap.
- [patches/radixark_ple_scale.py](patches/radixark_ple_scale.py): mounted at
  export time so both `JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid` and
  `RadixArk/Qwen4-35B-A3B-NVFP4` export offline on 32 GB VRAM (F32 PLE scale
  compatibility, local `/models/draft` path, and 6 GiB export headroom guard).

## Configuration

### Export variables (`export.sh`)

| Variable | Default | Meaning |
| --- | --- | --- |
| `GPU_UUID` / `GPU` | `0` | Single GPU for export, by UUID or index |
| `SPEC` | `dflash2` | `dflash2` (default) or `mtp` (built-in MTP head) |
| `MAX_CONCURRENCY` | `16` | Maximum simultaneous requests baked into CUDA graphs (`8` yields `544,768` KV tokens) |
| `DRAFT_HEAD_QUANT` | `mxfp8` | Draft `lm_head` precision (`mxfp8` default; `nvfp4` saves ~238 MiB VRAM at lower accept length) |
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
takes ~24–29 s, and `/health` returns HTTP 200 when ready. Setting
`RESPONSE_METRICS=1` enables [patches/flare_response_metrics.py](patches/flare_response_metrics.py)
so `flare` emits per-request timing metrics for llama-swap's Prefill and Decode
Activity columns.

## Validation

- [scripts/smoke.py](scripts/smoke.py): reasoning, thinking off, streaming, tool
  call and tool-result roundtrip, vision image check, and four concurrent
  requests. Tool calls are never executed.
- [scripts/needle.py](scripts/needle.py): exact retrieval from one long prompt.
- [scripts/bench.py](scripts/bench.py): `decode`, `prefill`, `depth_decode`,
  `needle`, `stress`, `concurrency`, and `gsm8k` suites.
- [scripts/agentbench.py](scripts/agentbench.py): coding-agent decode over long
  tool-result histories from any Python source tree.

Run logs and raw JSONs: [validation/2026-12-05](validation/2026-12-05/README.md)
(Hyperflare v1 and v2) and [validation/2026-12-04](validation/2026-12-04/README.md)
(earlier SGLang baselines and speed-patch ablations).

## Credits

- [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference)
  (`v0.6.1` + PRs [#732](https://github.com/NVIDIA/hyperflare-inference/pull/732),
  [#734](https://github.com/NVIDIA/hyperflare-inference/pull/734),
  [#736](https://github.com/NVIDIA/hyperflare-inference/pull/736)),
  [local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes)
  (PRs [#167](https://github.com/local-inference-lab/hyperflare-recipes/pull/167),
  [#160](https://github.com/local-inference-lab/hyperflare-recipes/pull/160),
  [#166](https://github.com/local-inference-lab/hyperflare-recipes/pull/166)),
  and [local-inference-lab/flashinfer](https://github.com/local-inference-lab/flashinfer)
  for the Hyperflare runtime, Qwen4 Blackwell recipe, fused SM120 kernels, and
  FlashInfer backend.
- [JMNI-Labs](https://huggingface.co/JMNI-Labs) for the `Qwen4-35B-A3B-NVFP4-Hybrid`
  checkpoint (combining RadixArk's ModelOpt NVFP4 routed MoE with calibrated
  MXFP8 attention and FP8 KV scales) and [RadixArk](https://huggingface.co/RadixArk)
  for the NVFP4 routed experts and DFlash2 draft.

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
| `scripts/` | Download, smoke, needle, benchmark, and chart scripts |
| `assets/` | Banner and light/dark SVG charts |
| `validation/` | Raw benchmark JSONs and run logs |
| `examples/llama-swap.yaml` | Gateway entry |

## License

MIT for this repository. Check the upstream model cards
(`JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid` and `RadixArk/Qwen4-35B-A3B-Dflash2`)
and Hyperflare's license before redistributing weights or exported cores.
