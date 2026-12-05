<p align="center">
  <img src="assets/banner.png" alt="Qwen4 35B-A3B on one RTX 5090 with Hyperflare" width="100%">
</p>

# Qwen4 35B-A3B on a single RTX 5090

Serve [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
on one 32 GB RTX 5090 with **450,560 KV tokens, DFlash2 speculative decoding,
vision, and 8 concurrent streams at the same time**, packaged in Docker on
[Hyperflare](https://github.com/NVIDIA/hyperflare-inference) (native Rust
`flare` runtime + compiled Blackwell CUDA graphs, zero Python at serve time).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero.dark.svg">
  <img alt="Headline numbers: 450,560 KV tokens with vision and C=8, 20.6K tok/s prefill at 254K, 1,224 tok/s aggregate decode at C=8, 98.5% GSM8K in 29s" src="assets/hero.light.svg">
</picture>

Compared with our earlier [SGLang + five speed-patches setup](validation/2026-12-04/README.md)
on the exact same `RadixArk` NVFP4 weights and DFlash2 draft, Hyperflare removes
every major compromise: no disabling vision, no `C=1` concurrency cap, **1.72×
larger GPU KV pool** (plus a 28 GiB lossless-compressed host DRAM prefix cache),
**~2× faster prefill** up to 254K tokens, **~35 s cold start**, and flat static
VRAM with zero allocator retries.

| | Hyperflare (default) | Previous SGLang patched |
| --- | --- | --- |
| KV pool | **450,560 tokens** (7,040 pages, 62 snapshot slots) + 28 GiB host DRAM cache | 262,144 tokens |
| Concurrency | **Up to 8 simultaneous streams** (1,224 tok/s aggregate) | 1 stream |
| Vision | **Enabled by default** (multi-image, cached multimodal prefixes) | Disabled (text only) |
| Prefill | **20.6K–23.5K tok/s** (12.3 s TTFT at 254K) | 11.1K–11.8K tok/s (22.6 s at 254K) |
| Decode (1 stream) | **268 prose / 332 code / 688 math** tok/s (8.15 ms/step on 8K–100K agent) | 248 / 421 / 660 tok/s (8.26 ms/step) |
| Accuracy | **GSM8K 197/200 (98.5%)** in 28.7 s at `C=8` | 197/200 (98.5%) |
| Long context | **9/9** needle retrieval up to 254K; 248K cached turns in **0.27–0.28 s** | 9/9; turn 2 reprocessed, turn 3 0.30 s |
| Cold start | **~35 s** (static core load, zero runtime JIT) | ~2 min warm / ~6 min first start |
| Features | Reasoning (on by default), `reasoning_effort`, thinking off, tools, vision, streaming, GPU + DRAM prefix cache, `/metrics` | Text only |

## Requirements

- One NVIDIA Blackwell GPU with 32 GB of VRAM and nothing else running on it,
  including a desktop session: the static core uses `32,018` of `32,607 MiB` and
  stays flat through 254K prompts. Tested headless on an RTX 5090 (SM120),
  driver `595.99.02` (CUDA 13.2). `serve.sh` waits for `31,000 MiB` free VRAM.
- At least **64 GiB of host RAM** (125 GiB recommended): the FP8 PLE n-gram
  table uses ~19.1 GiB in host RAM (`PLE_STORAGE=ram`), and the warm host prefix
  cache defaults to `PREFIX_CACHE_MEM=32G` (lower `PREFIX_CACHE_MEM` on 64 GiB
  hosts, e.g. `16G` or `8G`).
- Docker with the NVIDIA Container Toolkit (`docker run --gpus` must work).
  `export.sh` and `serve.sh` pass `--security-opt seccomp=unconfined --ulimit memlock=-1:-1`
  so Hyperflare's `io_uring` loader and pinned host tables work inside Docker.
- About **110 GB of free disk** (45 GB source weights + 46 GB exported native
  core + Docker image and compiler caches).

## Quick start

```bash
./install.sh          # build image, download & verify weights, export native GPU core (one-time)
./start.sh            # serve on 127.0.0.1:8041 in the background (~35 s startup)
curl http://127.0.0.1:8041/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b-nvfp4",
  "messages": [{"role": "user", "content": "Explain B-trees in two sentences."}],
  "max_tokens": 4096
}'
./stop.sh
```

- **One-time setup:** `./build.sh` compiles the Rust `flare` binary and syncs
  the pinned Hyperflare Python preparation stack. `./export.sh` runs `ignition export`
  once on your RTX 5090 to autotune 1,116 SM120 kernel plans, compile 68 forwards,
  capture 83 CUDA graphs, and write the reusable core to `~/.cache/flare-qwen4`.
  Expect ~20–30 minutes on a 12+ core CPU (`COMPILE_WORKERS` defaults to
  `min(nproc, 12)`).
- **Every start after that:** `./start.sh` (or `./serve.sh` in the foreground
  for supervisors such as llama-swap or systemd) loads the precompiled core with
  zero Python and zero JIT in **~35 seconds**.
- Weights go to `~/models/RadixArk` unless `MODEL_ROOT` is set; set `HF_TOKEN`
  if needed. Xet transfers are disabled (`HF_HUB_DISABLE_XET=1`) because Xet
  stalled on our network.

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
  `GET /metrics` exposes full engine counters (`flare_generated_tokens_total`,
  `flare_verification_request_rounds_total`, `flare_speculative_*`,
  `flare_host_cache_*`, `flare_kv_codec_*`).

## Benchmarks

Measured on December 5, 2026 with [scripts/bench.py](scripts/bench.py) and
[scripts/agentbench.py](scripts/agentbench.py) directly against `127.0.0.1:8041`.
Raw results are in [validation/2026-12-05/bench](validation/2026-12-05/bench)
alongside the December 4 SGLang baselines in [validation/2026-12-04/bench](validation/2026-12-04/bench);
all charts are generated from those files by [scripts/charts.py](scripts/charts.py).

### Prefill

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/prefill.dark.svg">
  <img alt="Hyperflare prefill runs at 20.6K to 23.5K tok/s from 16K to 254K tokens, roughly 2x faster than SGLang" src="assets/prefill.light.svg">
</picture>

| Prompt tokens | Hyperflare TTFT | Hyperflare tok/s | Patched SGLang TTFT | Patched SGLang tok/s | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,069 | 0.06 s | 16,941 | 0.19 s | 5,664 | 2.99× |
| 4,125 | 0.20 s | 20,213 | 0.45 s | 9,162 | 2.21× |
| 16,422 | 0.71 s | 23,154 | 1.48 s | 11,095 | 2.09× |
| 32,845 | 1.40 s | 23,516 | 2.89 s | 11,361 | 2.07× |
| 65,565 | 2.80 s | 23,420 | 5.64 s | 11,630 | 2.01× |
| 131,014 | 5.75 s | 22,792 | 11.11 s | 11,795 | 1.93× |
| 196,598 | 8.89 s | 22,117 | 17.19 s | 11,438 | 1.93× |
| 254,206 | **12.33 s** | **20,621** | 22.62 s | 11,235 | **1.84×** |

Unique filler prompts with thinking off and one output token (cold prompt body;
only the 13-token chat header can hit prefix cache). Medians of three runs up to
32K, two up to 128K, and one above. TTFT includes HTTP and tokenization.

### Concurrent decode

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/concurrency.dark.svg">
  <img alt="Hyperflare scales from 252 tok/s at 1 stream to 443 at 2, 798 at 4, and 1,224 tok/s at 8 streams with DFlash2 and vision" src="assets/concurrency.light.svg">
</picture>

| Concurrent streams | Hyperflare aggregate | Per stream | TTFT p50 | SGLang FP4 KV (no spec) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 252 tok/s | 254 tok/s | 0.042 s | 189 tok/s |
| 2 | 443 tok/s | 233 tok/s | 0.152 s | 325 tok/s |
| 4 | 798 tok/s | 206 tok/s | 0.036 s | 615 tok/s |
| **8** | **1,224 tok/s** | **174 tok/s** | 0.117 s | unsupported (max 4) |

Simultaneous 1,024-token prose streams with thinking on, DFlash2 active, vision
loaded, and the full 450,560-token KV pool available.

### Single-stream decode

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/decode.dark.svg">
  <img alt="Single-stream decode: Hyperflare 268 prose, 332 code, 688 reasoning tok/s vs patched SGLang 248, 421, 660 and stock SGLang 216, 328, 568" src="assets/decode.light.svg">
</picture>

| Prompt | Hyperflare (default) | Accept length | Patched SGLang | Accept length | Stock SGLang |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prose essay | **268 tok/s** | 1.95 | 248 tok/s | 1.97 | 216 tok/s |
| Python module with tests | 332 tok/s | 2.52 | 421 tok/s | 3.37 | 328 tok/s |
| Math word problem | **688 tok/s** | 5.67 | 660 tok/s | 5.28 | 568 tok/s |

Median of three streams of up to 1,024 tokens with thinking on, timed from first
to last streamed token. Sampling at temperature 1.0 shifts accept length between
runs (Hyperflare's three code runs measured `302 / 332 / 378` tok/s at accept
lengths `2.28 / 2.52 / 3.03`, and patched SGLang's measured `338 / 421 / 466`).

**Coding-agent decode.** [scripts/agentbench.py](scripts/agentbench.py) builds
conversations of real Python source files returned as tool results (8K, 32K,
100K tokens), then runs five tasks twice each with thinking on and default
sampling. Model-generated tool calls are recorded, never run.

| History | Hyperflare (default) | Patched SGLang | Stock SGLang |
| ---: | ---: | ---: | ---: |
| 8K tokens | 362 tok/s | 374 tok/s | 303 tok/s |
| 32K tokens | 346 tok/s | 372 tok/s | 327 tok/s |
| 100K tokens | 328 tok/s | 350 tok/s | 294 tok/s |
| Time per DFlash2 step, all 30 turns | **8.15 ms** | 8.26 ms | 9.61 ms |

Hyperflare's per-step latency (`8.15 ms`) beats patched SGLang (`8.26 ms`) even
with vision and `C=8` active; its default adaptive verification width traded a
slightly lower median accept length (`2.64` vs `2.86`) for lower step time.

### Decode as the context fills

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/depth.dark.svg">
  <img alt="Hyperflare decode holds 253 tok/s at 1K, 252 at 32K, 227 at 131K, and 211 tok/s at 246K context" src="assets/depth.light.svg">
</picture>

Qwen4 keeps KV cache in only 10 of its 40 layers; the other 30 are Gated
DeltaNet layers with fixed-size recurrent state. Thinking-off story decode stays
at **253 tok/s** at 1K, **252 tok/s** at 32K, **227 tok/s** at 131K, and
**211 tok/s** at 246K tokens.

### Long context, vision, and accuracy

| Check | Result |
| --- | --- |
| Needle retrieval, 32K / 128K / 254K tokens at 10%, 50%, 90% depth | **9/9 exact**, 1.5 s / 5.9 s / 12.0–12.5 s each |
| Three distinct prompts of 250,101, 252,125 and 254,034 tokens back to back | **3/3 exact**, 12.1–12.5 s each |
| Three-turn conversation on a 248K-token prefix | **3/3 exact**; turns 2 and 3 reused 248,057 / 248,088 cached tokens in **0.28 s / 0.27 s** |
| Six-turn conversation on a 60K-token prefix | Turns 2–6 reused 59,958–60,026 cached tokens in **0.044–0.053 s** each |
| Vision smoke checks (single image + two-image prompt) | Passed; repeat image hit 100/100 `cached_tokens` |
| GSM8K, first 200 test problems, thinking on, temperature 0 (`C=8`) | **197/200 (98.5%)** in **28.7 s** |
| Peak sampled VRAM during the 254K stress run | **32,018 of 32,607 MiB** (flat; **0** allocator retries or OOMs) |

The model card reports 98.5% (197/200) for this NVFP4 checkpoint on its own
200-problem GSM8K subset. Needle, vision, and GSM8K runs are synthetic checks,
not full-context quality or long-agent reliability certification.

## How it fits in 32 GB

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/vram.dark.svg">
  <img alt="Hyperflare VRAM: 24.00 GiB weights (NVFP4 target, vision, DFlash2), 2.13 GiB kernels and 83 CUDA graphs, 5.14 GiB KV cache (450,560 tokens), 0.57 GiB headroom" src="assets/vram.light.svg">
</picture>

Hyperflare pre-compiles every forward graph offline via `ignition export` and
serves from a static Rust binary (`flare`), eliminating PyTorch's runtime memory
overhead and dynamic allocator fragmentation:

- **Weights (`24.00 GiB`):** NVFP4 routed experts, BF16 dense/attention/vision
  weights, and the DFlash2 draft (with `--online-mxfp8` and NVFP4 draft head).
  The 19.1 GiB FP8 PLE n-gram table lives in host RAM (`--embedding-table-storage ram`).
- **Kernels, 83 CUDA graphs & static buffers (`2.13 GiB`):** All prefill,
  speculative decode, snapshot, and vision graphs are pre-allocated once.
- **KV cache & snapshots (`5.14 GiB`):** `7,040` KV pages = **450,560 KV tokens**
  and `62` shared snapshot slots, plus a **28.0 GiB** host-DRAM prefix cache
  (`43,176` slots) with lossless CPU `ZKV1` compression.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/context.dark.svg">
  <img alt="KV tokens in 32 GB: SGLang cookbook 32,768; SGLang DFlash2+vision 182,592; SGLang patched text-only 262,144; Hyperflare DFlash2+vision+C=8 450,560; SGLang no-spec FP4 KV 630,208" src="assets/context.light.svg">
</picture>

## RadixArk checkpoint compatibility patch

[patches/radixark_ple_scale.py](patches/radixark_ple_scale.py) is mounted at
export time and makes four minimal, fail-loudly adjustments to the upstream
`qwen38` recipe so `RadixArk/Qwen4-35B-A3B-NVFP4` exports cleanly without
re-downloading a different checkpoint:

1. **FP32 PLE global scale:** `RadixArk`'s `ngram_embedding.weight_scale` is
   stored as `F32` (`0.005126953125`, exact in `BF16`) whereas the recipe schema
   expects `BF16`; the patch accepts `F32` and casts to `BF16` at load time.
2. **Offline local draft path:** reads the mounted `/models/draft` directly so
   `export.sh` runs completely offline (`HF_HUB_OFFLINE=1`).
3. **32 GB export VRAM headroom guard:** lowers `decoder.py`'s hardcoded 8 GiB
   weight-loading margin (written for larger checkpoints) to 6 GiB so the
   22.97 GiB `RadixArk` target weights pass the guard on a 32 GB RTX 5090.

## Configuration

### Export variables (`export.sh`)

| Variable | Default | Meaning |
| --- | --- | --- |
| `GPU_UUID` / `GPU` | `0` | Single GPU for export, by UUID or index |
| `SPEC` | `dflash2` | `dflash2` (default) or `mtp` (built-in MTP head) |
| `MAX_CONCURRENCY` | `8` | Maximum simultaneous requests baked into CUDA graphs |
| `PREFILL_CHUNK` | `4096` | Prefill chunk size (multiple of 64) |
| `AUTOTUNE_EFFORT` | `default` | `off`, `default`, or `audit` |
| `COMPILE_WORKERS` | `min(nproc, 12)` | Parallel TorchInductor worker budget during export |
| `MODEL_ROOT`, `FLARE_CACHE_DIR` | see `config.sh` | Source weights directory and persistent Flare core/kernel cache |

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
| `RESPONSE_METRICS` | `0` | `1` adds vLLM-style `metrics` (`time_to_first_token_ms`, `mean_itl_ms`) to chat and completion responses for llama-swap's Prefill and Decode columns |
| `MIN_FREE_MIB` | `31000` | Free VRAM required before starting |
| `EXTRA_ARGS` | empty | Extra `flare run` flags (e.g. `--no-mtp-adaptive-verification`) |

## llama-swap

[examples/llama-swap.yaml](examples/llama-swap.yaml) runs `serve.sh` in the
foreground. `serve.sh` execs `docker run` and `exec flare` inside the container,
so `${PID}` is the Docker client and the container is named
`qwen4-35b-a3b-${PORT}-${PID}`. `cmdStop` stops that container cleanly. Startup takes ~35 s, and `/health` returns HTTP 200 when ready. Setting
`RESPONSE_METRICS=1` enables the opt-in patch
([patches/flare_response_metrics.py](patches/flare_response_metrics.py)) so
`flare` emits vLLM-style per-request `metrics` for llama-swap's Prefill and
Decode Activity columns.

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
(Hyperflare) and [validation/2026-12-04](validation/2026-12-04/README.md)
(previous SGLang baselines and speed-patch ablations).

## Credits

- [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference)
  (PR [#732](https://github.com/NVIDIA/hyperflare-inference/pull/732)),
  [local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes)
  (PR [#167](https://github.com/local-inference-lab/hyperflare-recipes/pull/167)),
  and [local-inference-lab/flashinfer](https://github.com/local-inference-lab/flashinfer)
  for the Hyperflare runtime, Qwen4 Blackwell recipe, and FlashInfer kernels.
- [RadixArk](https://huggingface.co/RadixArk) for the NVFP4 checkpoint and
  DFlash2 draft.

## Files

| Path | Purpose |
| --- | --- |
| `Dockerfile` | Builds Rust `flare` binary and pinned Hyperflare preparation stack |
| `config.sh` | Pinned model, draft, Hyperflare, recipe, and FlashInfer revisions |
| `build.sh` | Builds the local Docker image |
| `export.sh` | One-time GPU core export via `ignition export` |
| `install.sh` | End-to-end setup: build image, fetch weights, export core |
| `serve.sh` | Foreground `flare run` container (execs `docker run`) |
| `start.sh`, `stop.sh` | Background server with `server-${PORT}.pid` and `.log` |
| `patches/` | Export-time compatibility patch for `RadixArk` checkpoints |
| `scripts/` | Download, smoke, needle, benchmark, and chart scripts |
| `assets/` | Banner and light/dark SVG charts |
| `validation/` | Raw benchmark JSONs and run logs |
| `examples/llama-swap.yaml` | Gateway entry |

## License

MIT for this repository. The NVFP4 checkpoint is Apache-2.0; the draft model's
card states no license. Check both model cards and Hyperflare's upstream license
before redistributing weights or exported cores.
