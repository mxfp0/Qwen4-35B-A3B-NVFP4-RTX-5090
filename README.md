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

The recipe combines the `JMNI-Labs` hybrid checkpoint (NVFP4 routed experts,
calibrated MXFP8 Gated DeltaNet and QSA attention weights, calibrated FP8 KV
scales, lossless FP8 PLE, and BF16 shared experts, vision, and `lm_head`) with
Hyperflare `v0.6.1`, fused SM120 prefill and DFlash2 kernels, and an `mxfp8`
draft head. See [CHANGELOG.md](CHANGELOG.md) for the progression from SGLang
and earlier Hyperflare builds.

| | Default configuration |
| --- | --- |
| GPU KV pool | **475,136 tokens** (`7,424` pages, `65` snapshot slots) + **28 GiB** compressed host DRAM cache (`544,768` KV tokens with `MAX_CONCURRENCY=8`) |
| Concurrency | **Up to 16 streams** (**2,143 tok/s** aggregate, `146 tok/s` per stream) |
| Vision | **Enabled** (multi-image, cached multimodal prefixes) |
| Prefill | **24.7K–29.2K tok/s** (`1.12 s` at 32K, **10.29 s** TTFT at 254K) |
| Single-stream decode | **285 prose / 398 code / 670 math** tok/s |
| Coding-agent decode (`8K / 32K / 100K`) | **408 / 404 / 422 tok/s** (**7.12 ms/step** pooled across 30 turns) |
| Long context | **9/9** needle retrieval up to 254K; 248K cached follow-up turns in **0.24–0.26 s** |
| Synthetic quality | **195/200 (97.5%)** GSM8K in **24.0 s** at `C=16` (`197–198/200` on earlier runs); **20/20** math/code/logic holdout |
| Cold start | **~24–29 s** (static core load, zero runtime JIT) |
| VRAM (`254K` stress) | **31,994 of 32,607 MiB** flat (**0** allocator retries or OOMs) |
| Features | Reasoning on by default, `reasoning_effort`, thinking off, tools, vision, streaming, GPU + DRAM prefix cache, `/metrics` |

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
Raw results are in [validation/2026-12-05/bench/hyperflare-v2](validation/2026-12-05/bench/hyperflare-v2);
all charts are generated from the committed JSON by [scripts/charts.py](scripts/charts.py).
Earlier SGLang and Hyperflare baselines are documented in [CHANGELOG.md](CHANGELOG.md).

### Prefill

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/prefill.dark.svg">
  <img alt="Prefill reaches 29.2K tok/s at 32K and 24.7K tok/s at 254K (10.29 s TTFT)" src="assets/prefill.light.svg">
</picture>

| Prompt tokens | TTFT | Throughput |
| ---: | ---: | ---: |
| 1,069 | 0.05 s | 20,575 tok/s |
| 4,125 | 0.16 s | 25,916 tok/s |
| 16,422 | 0.57 s | 28,958 tok/s |
| 32,845 | 1.12 s | **29,222 tok/s** |
| 65,565 | 2.31 s | 28,393 tok/s |
| 131,014 | 4.71 s | 27,840 tok/s |
| 196,598 | 7.32 s | 26,876 tok/s |
| 254,206 | **10.29 s** | **24,704 tok/s** |

Unique filler prompts with thinking off and one output token (cold prompt body;
only the 13-token chat header can hit prefix cache). Medians of three runs up to
32K, two up to 128K, and one above. TTFT includes HTTP and tokenization.

### Concurrent decode

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/concurrency.dark.svg">
  <img alt="Concurrent decode scales from 270 tok/s at 1 stream to 1,251 at 8, 1,579 at 12, and 2,143 tok/s at 16 streams with DFlash2 and vision" src="assets/concurrency.light.svg">
</picture>

| Concurrent streams | Aggregate | Per stream | TTFT p50 |
| ---: | ---: | ---: | ---: |
| 1 | 270 tok/s | 273 tok/s | 0.041 s |
| 2 | 487 tok/s | 252 tok/s | 0.024 s |
| 4 | 757 tok/s | 212 tok/s | 0.345 s |
| 8 | 1,251 tok/s | 179 tok/s | 0.317 s |
| 12 | 1,579 tok/s | 158 tok/s | 0.168 s |
| **16** | **2,143 tok/s** | **146 tok/s** | 0.012 s |

Simultaneous 1,024-token prose streams with thinking on, DFlash2 active, vision
loaded, and the full 475,136-token KV pool available.

### Single-stream and coding-agent decode

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/decode.dark.svg">
  <img alt="Single-stream decode: 285 prose, 398 code, and 670 reasoning tok/s" src="assets/decode.light.svg">
</picture>

| Prompt | Decode | Accept length |
| --- | ---: | ---: |
| Prose essay | **285 tok/s** | 2.00 |
| Python module with tests | **398 tok/s** | 3.06 |
| Math word problem | **670 tok/s** | 5.32 |

Median of three streams of up to 1,024 tokens with thinking on, timed from first
to last streamed token. Sampling at temperature 1.0 shifts accept length between
runs (the three code runs measured `376 / 398 / 442` tok/s at accept lengths
`2.81 / 3.06 / 3.46`).

**Coding-agent decode.** [scripts/agentbench.py](scripts/agentbench.py) builds
conversations of real Python source files returned as tool results (8K, 32K,
100K tokens), then runs five tasks twice each with thinking on and default
sampling. Model-generated tool calls are recorded, never run.

| History | Decode |
| ---: | ---: |
| 8K tokens | **408 tok/s** |
| 32K tokens | **404 tok/s** |
| 100K tokens | **422 tok/s** |
| Pooled across all 30 turns | **411 tok/s** (`7.12 ms/step`, `2.91` median accept length) |

### Decode as the context fills

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/depth.dark.svg">
  <img alt="Decode holds 268 tok/s at 1K, 250 at 32K, 253 at 131K, and 220 tok/s at 246K context" src="assets/depth.light.svg">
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
| GSM8K, first 200 test problems, thinking on, temperature 0 (`C=16`) | **195/200 (97.5%)** in **24.0 s** (`197–198/200` on earlier runs; 20/20 math/code/logic holdout) |
| Peak sampled VRAM during the 254K stress run | **31,994 of 32,607 MiB** (flat; **0** allocator retries or OOMs) |

All five GSM8K misses (`#12, #16, #119, #147, #182`) come from ambiguous
word-problem phrasing rather than arithmetic errors. Needle, vision, holdout,
and GSM8K runs are synthetic checks, not full-context quality or long-agent
reliability certification.

## How it fits in 32 GB

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/vram.dark.svg">
  <img alt="VRAM budget: 23.10 GiB weights, 2.17 GiB kernels and 107 CUDA graphs, 5.97 GiB KV cache (475,136 tokens, C=16), 0.60 GiB headroom" src="assets/vram.light.svg">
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
  <img alt="KV tokens in 32 GB: Hyperflare C=16 default 475,136 and C=8 opt-in 544,768 compared with SGLang configurations" src="assets/context.light.svg">
</picture>

## Patches

The `Dockerfile` fetches every upstream repository by immutable 40-character
commit SHA and applies four small files from [patches/](patches):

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

Raw JSONs and run logs live under [validation/](validation/2026-12-05/README.md).
Version history is in [CHANGELOG.md](CHANGELOG.md), and the full log of
profiling, microbenchmarks, and rejected options is in
[EXPERIMENTS.md](EXPERIMENTS.md).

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
| `CHANGELOG.md` | Release history and comparisons with earlier builds |
| `EXPERIMENTS.md` | Profiling breakdown, A/B wins, and pruned dead ends on SM120 |
| `examples/llama-swap.yaml` | Gateway entry |

## License

MIT for this repository. Check the upstream model cards
(`JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid` and `RadixArk/Qwen4-35B-A3B-Dflash2`)
and Hyperflare's license before redistributing weights or exported cores.
