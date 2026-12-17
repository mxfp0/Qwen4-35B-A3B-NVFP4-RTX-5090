<p align="center">
  <img src="assets/banner.jpeg" alt="Qwen4 35B-A3B on one RTX 5090 with Hyperflare" width="100%">
</p>

# Qwen4 35B-A3B on a single RTX 5090

Serve [JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid](https://huggingface.co/JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid)
on one 32 GB RTX 5090 with **997,568 NVFP4 KV tokens, DFlash2 speculative
decoding, vision, and 8 concurrent streams at the same time** (or `895,616`
tokens at `C=16`), packaged in Docker on
[Hyperflare](https://github.com/NVIDIA/hyperflare-inference) (native Rust
`flare` runtime + compiled Blackwell CUDA graphs, zero Python at serve time).

**JMNI is the default.** Choose [Swift MXFP8](#try-swift-qwen4) for shorter
coding turns or keep JMNI for faster prefill on long, uncached prompts.
You can also [switch by model ID with llama-swap](#llama-swap).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero.dark.svg">
  <img alt="Headline numbers: 997,568 NVFP4 KV tokens with vision and C=8, 33.4K peak prefill (254K in 8.89 s), 1,453 tok/s aggregate decode at C=8 (2,320 at C=16), 463 tok/s coding-agent decode (5.40 ms T=0 step)" src="assets/hero.light.svg">
</picture>

The default recipe combines the `JMNI-Labs` hybrid checkpoint (NVFP4 routed experts,
calibrated MXFP8 Gated DeltaNet and QSA attention weights, lossless FP8 PLE,
and BF16 shared experts, vision, and `lm_head`) with Hyperflare `main` (FP8
PLE, parallel startup, SM120 H2D deadlock fix, cold-admission retry, `b12x`
device-constant allocator, grammar+stop support, and single-GPU VMM snapshot
zeroing), SM120 `nvfp4_decode_tc` Tensor-Core MoE with PDL, ragged packed
verification, 3-kernel PDL decode hyperconnections, parallel PDL scalar-GDN
verify, fused QSA output gate, 4-warp QSA `QK^T`, an inline 144-byte **NVFP4
QSA KV cache** matching Qwen4's native block-16 E2M1/E4M3 QAT format
([patches/nvfp4_kv_cache.py](patches/nvfp4_kv_cache.py)), fused DFlash2 with
sparse top-k verification and multimodal M-RoPE alignment, and an `mxfp8` draft
head. See [CHANGELOG.md](CHANGELOG.md) for earlier builds,
[EXPERIMENTS.md](EXPERIMENTS.md) for profiling and A/B history, and
[WATCHLIST.md](WATCHLIST.md) for tracked upstream PRs.

| | Default configuration |
| --- | --- |
| GPU KV pool | **997,568 tokens** (`15,587` NVFP4 pages, `77` snapshot slots) + **28 GiB** compressed host DRAM cache (`66,727` slots; `MAX_CONCURRENCY=16` gives `895,616` tokens, `KV_FORMAT=fp8` gives `507,904`) |
| Concurrency | **Up to 8 streams** default (**1,453 tok/s** aggregate, `217 tok/s` per stream; `MAX_CONCURRENCY=16` scales to **2,320 tok/s**) |
| Vision | **Enabled** (multi-image, cached multimodal prefixes, M-RoPE aligned in DFlash2) |
| Prefill | **28.6K–33.4K tok/s** (`0.98 s` at 32K, **8.89 s** TTFT at 254K) |
| Single-stream decode | **383 prose / 564 code / 891 math** tok/s (`T=0`: `427 / 481 / 1,015` at **`5.40–5.86 ms/step`**) |
| Coding-agent decode (`8K / 32K / 100K`) | **482 / 500 / 418 tok/s** (**463 tok/s** pooled across 30 turns, `5.88 ms/step`) |
| Depth decode (`1K -> 500K`, thinking off) | **350 / 336 / 327 / 307 / 292 / 237 tok/s** |
| Long context | **9/9** needle retrieval up to 254K; exact **500K** (`20.5 s`), **750K** (`35.5 s`), and **900K** (`45.8 s`) retrieval; 248K cached follow-up in **0.22–0.24 s** |
| Quality, tools & reasoning | **196/200 (98.0%)** GSM8K (`29.2 s` at `C=8`); **8/10** tool/code eval (`5/5` tool calls); paired `v8` vs. `v7` hard audit (`T=0`): **29/30** multi-turn BFCL tools, **95/100** canonical (**96/100** verified) CRUXEval-O, **98/100** canonical (**99/100** verified, `0` wrong) MATH-500 L4–L5, **23/30** AIME 2024 (`23/23` finished, `0` wrong); decode PPL Δ `+0.18%` (`-2.62%` math), top-1 `92.89%` ([v8 report](validation/2026-12-10/precision-audit/v8_vs_v7_comparison_report.json), [NVFP4 vs. FP8 audit](EXPERIMENTS.md#inline-nvfp4-qsa-kv-cache-audit-nvfp4_v5-vs-fp8_v5-2026-12-08)) |
| Cold start | **~20–31 s** (static core load, zero runtime JIT) |
| VRAM (`254K` stress & `900K` needle) | **32,010 of 32,607 MiB** flat (**0** allocator retries or OOMs) |
| Features | Reasoning on by default, `reasoning_effort`, thinking off, tools, vision, streaming, GPU + DRAM prefix cache, `/metrics` |

## Requirements

- One NVIDIA Blackwell GPU with 32 GB of VRAM and nothing else running on it,
  including a desktop session: the static core uses `32,010` of `32,607 MiB` and
  stays flat through 254K stress and 900K needle prompts. Tested headless on an
  RTX 5090 (SM120), driver `595.99.02` (CUDA 13.2). `serve.sh` waits for
  `31,000 MiB` free VRAM.
- At least **64 GiB of host RAM** (125 GiB recommended): the FP8 PLE n-gram
  table uses ~19.1 GiB in host RAM (`PLE_STORAGE=ram`), and the warm host prefix
  cache defaults to `PREFIX_CACHE_MEM=32G` (lower `PREFIX_CACHE_MEM` on 64 GiB
  hosts, e.g. `16G` or `8G`). [Disk-backed PLE](#ple-storage) saves about
  15.1 GiB of host RAM.
- Docker with the NVIDIA Container Toolkit (`docker run --gpus` must work).
  `export.sh` and `serve.sh` pass `--security-opt seccomp=unconfined --ulimit memlock=-1:-1`
  so Hyperflare's `io_uring` loader and pinned host tables work inside Docker.
- About **110 GB of free disk** for JMNI (43 GB source weights + 45 GB exported
  core + Docker image and compiler caches). Adding Swift takes another 46.9 GB
  for shared Swift weights plus about 45 GB and a kernel cache per Swift profile.

## Quick start

With `QWEN4_PROFILE` unset, these commands install and serve JMNI on port
8041. To select a different checkpoint, see [Swift](#try-swift-qwen4) or
[NVIDIA](#try-nvidia-qwen4).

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
  kernel plans, compile forward graphs, capture 57 CUDA graphs (2,307 kernels),
  and write the reusable core to `~/.cache/flare-qwen4`. Expect ~15–20 minutes
  on a cold cache (`COMPILE_WORKERS` defaults to `min(nproc, 12)`).
- **Prefer calibrated FP8 KV over NVFP4 KV?** Export with
  `KV_FORMAT=fp8 ./export.sh` to use FP8 QSA KV pages (`507,904` GPU KV tokens
  at `C=16`, `~545K+` at `C=8`).
- **Need up to 16 simultaneous streams?** Export with `MAX_CONCURRENCY=16 ./export.sh`
  for `2,320 tok/s` aggregate decode at `C=16` (`895,616` NVFP4 KV tokens,
  `69` snapshot slots).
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

### Try Swift Qwen4

For [llama-swap](#llama-swap), run `QWEN4_PROFILE=swift-mxfp8-glp ./install.sh`
once for both Swift IDs and let the gateway manage startup and shutdown.

For standalone use, choose **`swift-mxfp8`**. The shorter
`swift` selector keeps BF16 attention. Neither requires installing JMNI.
Free the GPU before installing or switching profiles. If you started JMNI
with the quick start above, run `./stop.sh` first.

```bash
QWEN4_PROFILE=swift-mxfp8 ./install.sh
QWEN4_PROFILE=swift-mxfp8 ./start.sh
curl -fsS http://127.0.0.1:8047/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "swift-qwen4-35b-a3b-nvfp4-mxfp8",
  "reasoning_effort": "xhigh",
  "messages": [{"role": "user", "content": "Explain B-trees in two sentences."}],
  "max_tokens": 8192
}'
QWEN4_PROFILE=swift-mxfp8 ./stop.sh
```

Use the same profile for install, export, start and stop. These assignments
apply to one command each. After stopping Swift, plain `./start.sh` serves
JMNI again if you installed it.

The Swift profiles use [AdrienBrault's NVFP4A16 Four-Over-Six checkpoint](https://huggingface.co/AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6)
of [UkisAI's fine-tune](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B).
They share the Swift download and the RadixArk DFlash2 draft. Each profile
has its own compiled core, kernel cache, port and server log. Run one at a time.

In the [five-seed comparison](validation/2026-12-12/README.md), Swift MXFP8
used **43.9% fewer thinking tokens** than JMNI and finished 75 simulated
coding turns in **411.5 s vs 554.0 s** with explicit `xhigh`. These timings
measure individual responses. We did not execute generated code or tools.
At 131K input tokens, cold prefill reached 31,247 tokens/s on JMNI and
25,735 tokens/s on Swift MXFP8.

| `QWEN4_PROFILE` | Main GDN and QSA projections | Port | API model ID | Cache under `~/.cache/` |
| --- | --- | ---: | --- | --- |
| `jmni` (default) | Checkpoint MXFP8 | 8041 | `qwen4-35b-a3b-nvfp4` | `flare-qwen4` |
| `swift` | BF16 | 8046 | `swift-qwen4-35b-a3b-nvfp4` | `flare-swift-qwen4` |
| `swift-mxfp8` | MXFP8 at export | 8047 | `swift-qwen4-35b-a3b-nvfp4-mxfp8` | `flare-swift-qwen4-mxfp8` |
| `swift-mxfp8-glp` | MXFP8 at export + GLP | 8048 | `swift-qwen4-35b-a3b-nvfp4-mxfp8-glp` | `flare-swift-qwen4-mxfp8-glp` |
| `nvidia` | BF16 | 8049 | `nvidia-qwen4-35b-nvfp4` | `flare-nvidia-qwen4` |

Use `QWEN4_PROFILE=swift-mxfp8-glp` for the optional [Cyber GLP](https://huggingface.co/msuiche/Qwen4-35B-A3B-msuiche-cyber-GLP-L39)
profile. It includes MXFP8 attention and defaults to steering scale `0.5`.
The [GLP comparison](validation/2026-12-12/README.md#swift-mxfp8-with-cyber-glp)
covers general quality and speed. Use `swift-mxfp8` for the unsteered baseline.
Repeat installs reuse the newest core in the profile cache. Give custom steering
settings a separate `FLARE_CACHE_DIR`. If you already exported custom settings
there, unset those overrides and run `QWEN4_PROFILE=swift-mxfp8-glp FORCE_EXPORT=1 ./install.sh`
to restore the default GLP core.

All Swift profiles use W4A16 routed experts. Keep `SPEC=dflash2` and
`FORCE_MOE_A16=0` so Hyperflare detects the activation format. If you override
`FLARE_CACHE_DIR`, give each profile a different path. The launcher selects
the newest core in that directory. The [MXFP8 patch](patches/swift_mxfp8.patch)
converts 130 projections during export and leaves the source files untouched.

Send `"reasoning_effort": "xhigh"` in chat requests for Swift.
[UkisAI recommends this setting](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B#efficiency-across-reasoning-efforts).
The shared chat template defaults to `high`. The benchmark scripts send
`xhigh` for the Swift model IDs above. Set `REASONING_EFFORT=xhigh` for
both models when comparing with the default profile. This environment variable
affects benchmark clients only. Explicit request settings and thinking-off
checks take precedence.

### Try NVIDIA Qwen4

The `nvidia` profile uses [NVIDIA's pinned NVFP4 checkpoint](https://huggingface.co/nvidia/Qwen4-35B-NVFP4/tree/8e5a3e908c39c939720386f56dccabdcc4da79d1)
with BF16 attention projections, the shared DFlash2 draft and NVFP4 KV cache.
In the [RTX 5090 comparison](validation/2026-12-15/README.md), NVIDIA
reached 494 tokens/s on the coding prompt and allocated 815,552 KV tokens.
JMNI reached 537 tokens/s and allocated 997,568 KV tokens.

Stop any running profile before installing or starting NVIDIA.

```bash
QWEN4_PROFILE=nvidia ./install.sh
QWEN4_PROFILE=nvidia ./start.sh
curl -fsS http://127.0.0.1:8049/v1/models
QWEN4_PROFILE=nvidia ./stop.sh
```

### Combine NVIDIA and Swift

[The December 17 validation](validation/2026-12-17/README.md) combines untouched
NVIDIA ModelOpt W4A4 routed experts (`nvidia-swift-mxfp8`) with GPTQ-MXFP8
Swift attention refined on layers 36 to 39 via
[`scripts/exact_left_null_mxfp8.py`](scripts/exact_left_null_mxfp8.py) and
`SWIFT_ATTENTION_WEIGHTS`. On a single RTX 5090 at native `xhigh` with
unmodified prompts, this build (`AMX_WIDE_ELN20`) reached **86.74%** pooled
four-seed GPQA Diamond (`687/792`; `87.63%` on seeds 0/1) at **5,178** mean
completion tokens, **53.17%** loose / **44.33%** strict two-seed IFBench
(`6,827` mean tokens), **33.0K / 31.3K tok/s** cold 32K / 131K prefill, and
**357 / 598 / 893 tok/s** standard C1 prose / code / reasoning decode. The
default stays JMNI.

Earlier [December 16 comparisons](validation/2026-12-16/README.md) evaluate
both directions of the plain attention swap and Swift expert transfers with
NVIDIA's activation scales:

- **Accuracy at the original 260-case limits.** `nvidia-swift-calibrated` keeps
  BF16 attention. Its two passes averaged 247/260 in 156 seconds.
- **Speed without an attention overlay.** `nvidia-swift-calibrated-mxfp8`
  converts attention to MXFP8 directly. It averaged 243.5/260 in 145 seconds
  and has more KV capacity.

Use `reasoning_effort=xhigh` for tools. With thinking off the BF16 build
returned `[]` instead of a call twice through the gateway. Both builds
occasionally called a tool when required information was missing. Validate
arguments and permissions before executing tools.

```bash
# Export nvidia-swift-mxfp8 with a precomputed MXFP8-aligned attention overlay
SWIFT_ATTENTION_WEIGHTS=/path/to/wide_eln20.safetensors \
  QWEN4_PROFILE=nvidia-swift-mxfp8 ./export.sh
QWEN4_PROFILE=nvidia-swift-mxfp8 ./start.sh
curl -fsS http://127.0.0.1:8051/v1/models
QWEN4_PROFILE=nvidia-swift-mxfp8 ./stop.sh
```

To export a standalone hybrid without an attention overlay:

```bash
export QWEN4_PROFILE=nvidia-swift-calibrated-mxfp8
./install.sh
./start.sh
curl -fsS http://127.0.0.1:8054/v1/models
./stop.sh
unset QWEN4_PROFILE
```

| Profile | Base | Attention | Routed weights | Port |
| --- | --- | --- | --- | ---: |
| `nvidia-swift` | NVIDIA | Swift BF16 | NVIDIA | 8050 |
| `nvidia-swift-mxfp8` | NVIDIA | Swift MXFP8 | NVIDIA | 8051 |
| `swift-nvidia-mxfp8` | Swift | NVIDIA MXFP8 | Swift | 8053 |
| `nvidia-swift-calibrated-mxfp8` | NVIDIA | Swift MXFP8 | Swift with NVIDIA activation scales | 8054 |
| `nvidia-swift-calibrated` | NVIDIA | Swift BF16 | Swift with NVIDIA activation scales | 8055 |

Free the GPU first. Use Python 3.9+ on the host. Both pinned checkpoints
occupy about 88 GiB combined. Allow another 44 GiB per export, plus the
image, draft and kernel cache. Set `TMPDIR` to a directory with 25 GiB free
for the temporary copies (8 GiB for the Swift base). Export removes these
copies on exit. To reuse compiled kernels, set `FLARE_KERNEL_DIR` to an
existing `cache/flare/kernels` directory. Keep core caches separate.

With [llama-swap](#llama-swap) running, try this request. The optional
`thinking_token_budget` reserves space for the answer by cutting off
reasoning early. For the [BF16 result](validation/2026-12-16/README.md#isolating-attention-precision),
use model `nvidia-swift-qwen4-35b-nvfp4-calibrated` and omit that field.

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nvidia-swift-qwen4-35b-nvfp4-calibrated-mxfp8",
    "messages": [{"role": "user", "content": "What is 23 times 17?"}],
    "reasoning_effort": "xhigh",
    "max_tokens": 2048,
    "thinking_token_budget": 1792
  }'
```

Each hybrid uses `~/.cache/flare-<profile>-qwen4`. Get the model ID from
`/v1/models` on its port and send `reasoning_effort=xhigh`. Use the same
profile for install, start and stop. No combined checkpoint download is
needed. The [merge code](scripts/merge_swift.py) leaves the source files intact.

## API notes

- **Reasoning** is on by default and returned in `message.reasoning_content`
  with `usage.completion_tokens_details.reasoning_tokens`. Set `reasoning_effort`
  (`off`, `low`, `high`, `xhigh`) or disable thinking with
  `"chat_template_kwargs": {"enable_thinking": false}`.
- **Vision** is on by default via standard OpenAI `image_url` content parts
  (including base64 data URLs and multiple images per prompt). Image tokens are
  reported in `usage.prompt_tokens_details.multimodal_tokens` and cached across
  turns.
- **Tools.** OpenAI function calls return structured `tool_calls` with JSON
  `arguments` and `finish_reason: "tool_calls"`. For strict schemas, put
  `"strict": true` inside the function definition. The December 13 image
  [fixes strict calls on JMNI and Swift MXFP8](validation/2026-12-13/README.md).
  With a December 9 export, run `./build.sh` once and restart the server.
  Both profiles reuse their existing cores.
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

The results below are for JMNI with `C=8` and NVFP4 KV unless otherwise noted.
For Swift, see the [side-by-side comparison](validation/2026-12-12/README.md).

We ran [bench.py](scripts/bench.py), [agentbench.py](scripts/agentbench.py),
and [tool_code_eval.py](scripts/tool_code_eval.py) on December 10, 2026.
[charts.py](scripts/charts.py) generates the charts from the
[raw results](validation/2026-12-10/bench/hyperflare-v8).

### Prefill

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/prefill.dark.svg">
  <img alt="Prefill reaches 33.4K tok/s at 32K and 28.6K tok/s at 254K (8.89 s TTFT)" src="assets/prefill.light.svg">
</picture>

| Prompt tokens | TTFT | Throughput |
| ---: | ---: | ---: |
| 1,069 | 0.06 s | 18,990 tok/s |
| 4,125 | 0.14 s | 30,119 tok/s |
| 16,422 | 0.50 s | 32,565 tok/s |
| 32,845 | **0.98 s** | **33,408 tok/s** |
| 131,014 | 4.18 s | 31,358 tok/s |
| 254,206 | **8.89 s** | **28,582 tok/s** |

Unique filler prompts with thinking off and one output token (cold prompt body;
only the 13-token chat header can hit prefix cache). Medians of three runs up to
32K, two at 131K, and one at 254K. TTFT includes HTTP and tokenization.

### Concurrent decode

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/concurrency.dark.svg">
  <img alt="Concurrent decode scales from 388 tok/s at 1 stream to 1,453 tok/s at 8 streams with NVFP4 KV, DFlash2, and vision" src="assets/concurrency.light.svg">
</picture>

| Concurrent streams | Aggregate | Per stream | TTFT p50 |
| ---: | ---: | ---: | ---: |
| 1 | 388 tok/s | 393 tok/s | 0.040 s |
| 2 | 617 tok/s | 319 tok/s | 0.031 s |
| 4 | 895 tok/s | 251 tok/s | 0.415 s |
| **8** | **1,453 tok/s** | **217 tok/s** | 0.475 s |

Simultaneous 1,024-token prose streams with thinking on, DFlash2 active, vision
loaded, and the full 997,568-token NVFP4 KV pool available (exporting with
`MAX_CONCURRENCY=16` scales to `2,320 tok/s` across 16 streams at `895,616` KV
tokens).

### Single-stream and coding-agent decode

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/decode.dark.svg">
  <img alt="Single-stream decode: 383 prose, 564 code, and 891 reasoning tok/s" src="assets/decode.light.svg">
</picture>

| Prompt | Decode | Accept length |
| --- | ---: | ---: |
| Prose essay | **383 tok/s** | 2.06 |
| Python module with tests | **564 tok/s** | 3.29 |
| Math word problem | **891 tok/s** | 5.28 |

Median of three streams of up to 1,024 tokens with thinking on, timed from first
to last streamed token. Sampling at temperature 1.0 shifts accept length between
runs (the three code runs measured `559 / 564 / 674` tok/s at accept lengths
`3.20 / 3.29 / 3.98`; matched-prompt soaked `T=0` runs measured `427 / 481 / 1,015`
tok/s at `5.40 / 5.69 / 5.86 ms/step` vs. `5.85 / 5.82 / 5.82 ms/step` on v7).

**Coding-agent decode.** [scripts/agentbench.py](scripts/agentbench.py) builds
conversations of real Python source files returned as tool results (8K, 32K,
100K tokens), then runs five tasks twice each with thinking on and default
sampling. Model-generated tool calls are recorded, never run.

| History | Decode |
| ---: | ---: |
| 8K tokens | **482 tok/s** |
| 32K tokens | **500 tok/s** |
| 100K tokens | **418 tok/s** |
| Pooled across all 30 turns | **463 tok/s** (`5.88 ms/step`, `2.72` pooled accept length) |

### Decode as the context fills

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/depth.dark.svg">
  <img alt="Decode holds 350 tok/s at 1K, 336 at 8K, 327 at 32K, 307 at 131K, 292 at 246K, and 237 tok/s at 500K context" src="assets/depth.light.svg">
</picture>

Qwen4 keeps KV cache in only 10 of its 40 layers; the other 30 are Gated
DeltaNet layers with fixed-size recurrent state. With inline NVFP4 KV pages,
thinking-off story decode holds at **350 tok/s** at 1K, **336 tok/s** at 8K,
**327 tok/s** at 32K, **307 tok/s** at 131K, **292 tok/s** at 246K, and
**237 tok/s** at **500K** tokens.

### Long context, vision, tools, and accuracy

| Check | Result |
| --- | --- |
| Needle retrieval, 32K / 128K / 254K tokens at 10%, 50%, 90% depth | **9/9 exact**, 1.08 s / 4.18 s / 8.99 s mean each |
| Ultra-long single-GPU needle retrieval (500K / 750K / 900K tokens) | **Exact** at 500,307 (`20.45 s`), 750,268 (`35.53 s`), and **900,166 tokens (`45.75 s`, `C=8`)** |
| Three distinct prompts of 250,101, 252,125 and 254,034 tokens back to back | **3/3 exact**, 8.92–10.21 s each |
| Three-turn conversation on a 248K-token prefix | **3/3 exact**; turns 2 and 3 reused 248,057 / 248,088 cached tokens in **0.24 s / 0.22 s** |
| Smoke checks ([scripts/smoke.py](scripts/smoke.py)) | **7/7 passed** (`text_reasoning`, `thinking_off`, `stream`, `tool_call`, `tool_result_roundtrip`, `image`, `concurrent`) |
| Deterministic tool-calling & static code suite ([scripts/tool_code_eval.py](scripts/tool_code_eval.py)) | **8/10 passed** (`5/5` tool calls + `json_schema_code_review` + `2/4` code; `code_python_mutable_default` returned the exact value wrapped in markdown fences, `code_ml_vram_calc` hit its 512-token cap while thinking) |
| GSM8K, first 200 test problems, thinking on, temperature 0 (`C=8`) | **196/200 (98.0%)** in **29.2 s** |
| Paired `v8` vs. `v7` precision & hard audit (`T=0`, thinking on; [report](validation/2026-12-10/precision-audit/v8_vs_v7_comparison_report.json)) | **29/30** multi-turn BFCL tools, **95/100** canonical (**96/100** verified) CRUXEval-O, **98/100** canonical (**99/100** verified, `0` wrong) MATH-500 L4–L5, **23/30** AIME 2024 (`23/23` finished, `0` wrong); `245/260` (`247/260` verified) vs. `241/260` on v7; decode PPL Δ `+0.18%` (`-2.62%` math), top-1 `92.89%` |
| Peak sampled VRAM during 254K stress and 900K needle runs | **32,010 of 32,607 MiB** (flat; **0** allocator retries or OOMs) |

Needle, vision, tool/code, and GSM8K runs are synthetic checks, not full-context
quality or long-agent reliability certification.

## How it fits in 32 GB

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/vram.dark.svg">
  <img alt="VRAM budget: 23.10 GiB weights, 1.63 GiB kernels and 57 CUDA graphs, 6.53 GiB NVFP4 KV cache (997,568 tokens, C=8), 0.58 GiB headroom" src="assets/vram.light.svg">
</picture>

Hyperflare compiles every forward graph offline via `ignition export` and serves
from a static Rust binary (`flare`), avoiding PyTorch runtime memory overhead
and dynamic allocator fragmentation:

- **Weights (`23.10 GiB`):** `JMNI-Labs` NVFP4 routed experts, calibrated MXFP8
  GDN and QSA attention projections, BF16 shared experts, hyperconnections,
  indexer, `embed_tokens`, `lm_head`, vision tower, and the DFlash2 draft
  (`--online-mxfp8` + `--draft-head-quantization mxfp8`). The 19.1 GiB FP8 PLE
  n-gram table lives in host RAM by default (`--embedding-table-storage ram`).
- **Kernels, 57 CUDA graphs & static buffers (`1.63 GiB`):** All prefill,
  packed speculative decode (up to `C=8`, or `C=16` with `MAX_CONCURRENCY=16`),
  snapshot, and vision graphs are pre-allocated once (`498 MiB` graph capture
  pool, `2,307` kernels, ELF64 CUDA stack limit lowered `1,024 B -> 160 B`).
- **NVFP4 KV cache & snapshots (`6.53 GiB`):** `15,587` inline 144-byte KV pages
  (`128 B` E2M1 + `16 B` E4M3 block-16 scales per token-head) = **997,568 KV
  tokens** and `77` shared snapshot slots, plus a **28.0 GiB** host-DRAM prefix
  cache (`66,727` slots) with lossless CPU `ZKV1` compression.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/context.dark.svg">
  <img alt="KV tokens in 32 GB: 997,568 with NVFP4 KV and 8 streams (default), 895,616 at 16 streams, vs. 507,904 with FP8 KV" src="assets/context.light.svg">
</picture>

## Patches

The [Dockerfile](Dockerfile) pins upstream commits and applies the build
patches. [export.sh](export.sh) applies the remaining patches during export.

- [patches/nvfp4_kv_cache.py](patches/nvfp4_kv_cache.py): adds an inline
  144-byte NVFP4 QSA KV cache (`KV_FORMAT=nvfp4` default, matching Qwen4's
  block-16 E2M1/E4M3 QAT format with zero Rust changes) to `b12x`
  (`paged_kv_write`, `_SelectedPositionPagedForwardKernel`, `qsa`) and the
  `qwen38` recipe (`+67.7%` GPU KV capacity).
- [patches/inference_pr736_merge.patch](patches/inference_pr736_merge.patch):
  resolves conflicts between [Hyperflare #736](https://github.com/NVIDIA/hyperflare-inference/pull/736)
  and `main`. It keeps both sides' tests
  in `phase_tests.rs` and `cache_memory.rs`, and keeps the KV page zeroing call
  after `reserve_and_pack` in `runtime.rs` next to `main`'s feedback assert.
- [Hyperflare #982](https://github.com/NVIDIA/hyperflare-inference/pull/982)
  lets the strict grammar recognize Qwen4’s special tool delimiters. The
  Dockerfile applies the pinned commit only when building the Rust server.
- [patches/flare_response_metrics.py](patches/flare_response_metrics.py):
  opt-in (`RESPONSE_METRICS=1`) vLLM-style per-request `metrics` for llama-swap.
- [patches/radixark_ple_scale.py](patches/radixark_ple_scale.py) accepts F32
  PLE scales, uses the local draft when available, and sets the export
  headroom check to 6 GiB.
- [patches/swift_mxfp8.patch](patches/swift_mxfp8.patch) converts 130 GDN and
  QSA projections to MXFP8 during export for `swift-mxfp8` and `swift-mxfp8-glp`.
- [patches/glp_residual_steering.py](patches/glp_residual_steering.py): mounted
  at export time only when `CYBER_GLP=1` (or `STEERING_GGUF` /
  `STEERING_SIDECAR`) is set; adds 8,192-d `residual_stream_post_layer` rank-1
  GLP projection and configurable default `core_parameters.steering_scale`.

## Extras: Cyber GLP Steering (`CYBER_GLP=1`)

The default recipe is untouched unless you opt in. To add runtime GLP steering
from [msuiche/Qwen4-35B-A3B-msuiche-cyber-GLP-L39](https://huggingface.co/msuiche/Qwen4-35B-A3B-msuiche-cyber-GLP-L39)
(`qwen4-perlayer-glp.gguf`, 39 × 8,192-d post-layer residual projection vectors
for layers 1–39):

```bash
CYBER_GLP=1 ./install.sh          # or on an existing install: CYBER_GLP=1 ./export.sh
./start.sh
```

- **Default scale `0.5`:** Opt-in exports default `core_parameters.steering_scale`
  to `0.5` (recommended by `msuiche/Qwen4-35B-A3B-msuiche-cyber-GLP-L39` for security/cyber tasks; set
  `STEERING_DEFAULT=1.0` for full refusal removal or `STEERING_DEFAULT=0.0` for
  strictly per-request opt-in).
- **Per-request override (no restart):** Any `/v1/chat/completions` request can
  override the scale live in `[0.0, 1.0]`. Flare isolates prefix cache entries by scale.
  Setting `0.0` disables the projection. A separately compiled core can still give
  different token probabilities, as observed with Swift MXFP8.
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
| `KV_FORMAT` | `nvfp4` | QSA KV cache format (`nvfp4` inline 144-byte default, `997,568` tok at `C=8`; `fp8` calibrated FP8 fallback, `507,904` tok at `C=16`) |
| `SPEC` | `dflash2` | Swift requires `dflash2`. JMNI also supports `mtp` (built-in MTP head). |
| `MAX_CONCURRENCY` | `8` | Maximum simultaneous requests baked into CUDA graphs (set `16` for `2,320 tok/s` aggregate at `895,616` KV tokens) |
| `DRAFT_HEAD_QUANT` | `mxfp8` | Draft `lm_head` precision (`mxfp8` default; `nvfp4` saves ~238 MiB VRAM at lower accept length) |
| `FORCE_MOE_A16` | `0` | JMNI uses `nvfp4_decode_tc` by default. Set `1` for W4A16 decode + A4 prefill on JMNI. Swift already uses W4A16 and requires `0`. |
| `CYBER_GLP` | `0` | Set `1` to include [Cyber GLP](https://huggingface.co/msuiche/Qwen4-35B-A3B-msuiche-cyber-GLP-L39) steering in the core. The `swift-mxfp8-glp` profile sets this automatically. |
| `STEERING_DEFAULT` | `0.5` | Default `core_parameters.steering_scale` in `[0.0, 1.0]` when `CYBER_GLP=1` / `STEERING_GGUF` / `STEERING_SIDECAR` is enabled |
| `STEERING_GGUF` / `STEERING_SIDECAR` | empty | Optional path to a custom Qwen4 GLP v1 `.gguf` or converted `.safetensors` steering sidecar |
| `SWIFT_ATTENTION_WEIGHTS` | empty | Optional `.safetensors` override for the 130 BF16 attention projections on `nvidia-swift` / `nvidia-swift-mxfp8` (for example GPTQ-MXFP8 + `scripts/exact_left_null_mxfp8.py`) |
| `PREFILL_CHUNK` | `4096` | Prefill chunk size (multiple of 64) |
| `AUTOTUNE_EFFORT` | `default` | `off`, `default`, or `audit` |
| `COMPILE_WORKERS` | `min(nproc, 12)` | Parallel TorchInductor worker budget during export |
| `MODEL_ROOT`, `FLARE_CACHE_DIR` | see `config.sh` | Source weights root and persistent Flare core/kernel cache |

### Runtime variables (`serve.sh` / `start.sh`)

| Variable | Default | Meaning |
| --- | --- | --- |
| `QWEN4_PROFILE` | `jmni` | Select a [profile](#try-swift-qwen4) for install, export, start and stop |
| `PORT` | Profile default | Host port from the [profile table](#try-swift-qwen4) |
| `BIND_ADDRESS` | `127.0.0.1` | Host address to bind; `0.0.0.0` exposes to LAN |
| `GPU_UUID` / `GPU` | `0` | Single GPU, by UUID or index |
| `SERVED_MODEL_ID` | Profile default | Model ID advertised by `/v1/models` |
| `PLE_STORAGE` | `ram` | PLE embedding table placement (`ram` or `disk`). [Memory and speed comparison](#ple-storage) |
| `PREFIX_CACHE_MEM` | `32G` | Host DRAM prefix cache budget (lower on 64 GiB hosts, `0` to disable) |
| `KV_COMPRESSION` | `cpu` | Lossless KV checkpoint compression (`cpu`, `gpu`, or `off`) |
| `SCHEDULER_POLICY` | `balanced` | `balanced` or `throughput` |
| `AUTO_TRUST_LOCAL_DEV` | `1` | Auto-trust the locally generated `local-development` signing key on first run |
| `RESPONSE_METRICS` | `0` | `1` adds vLLM-style `metrics` (`time_to_first_token_ms`, `mean_itl_ms`) for llama-swap's Prefill and Decode columns |
| `MIN_FREE_MIB` | `31000` | Free VRAM required before starting |
| `EXTRA_ARGS` | empty | Extra `flare run` flags (e.g. `--no-mtp-adaptive-verification`) |

### PLE storage

Keep `PLE_STORAGE=ram` for speed if the 19.1 GiB FP8 n-gram table fits in
host RAM. Set `PLE_STORAGE=disk` to save about **15.1 GiB**. Hyperflare
prefetches rows from disk and keeps a 4 GiB row cache in host RAM.

On December 13, 2026, we tested the default JMNI profile with one stream
on an RTX 5090 and a Samsung 970 EVO NVMe SSD.

| Metric | RAM | Disk | Change with disk |
| --- | ---: | ---: | ---: |
| Prose generation | 372 tok/s | 351 tok/s | −5.8% |
| Time per decode step | 5.29 ms | 5.63 ms | +6.4% |
| Time to first token, 26K to 29K Python tokens | 832 ms | 1,069 ms | +28.5% |
| Time to first token, 32K synthetic tokens | 981 ms | 1,004 ms | +2.3% |

Generation rates pool four distinct 1,024-token responses at temperature 0.
First-token times are medians across four Python source prompts and three
synthetic prompts. The penalty depends on the drive, prompt content and
row cache hit rate.

## llama-swap

The [example config](examples/llama-swap.yaml) uses llama-swap v263. Install
the profiles you want with the GPU idle.

```bash
./install.sh
QWEN4_PROFILE=nvidia ./install.sh           # optional
QWEN4_PROFILE=nvidia-swift-calibrated ./install.sh  # optional BF16 hybrid
QWEN4_PROFILE=nvidia-swift-calibrated-mxfp8 ./install.sh  # optional hybrid
QWEN4_PROFILE=swift-mxfp8-glp ./install.sh  # both Swift IDs
```

Replace `/path/to` with the parent directory of this checkout. Remove any
unused profiles from both `models` and `members`. Before removing JMNI,
replace `<<: *qwen4` in the remaining entries with the shared fields from
JMNI. If you already have a single-GPU group, add the backend IDs to that
group. The `-glp` alias shares the Swift backend and needs no group entry.

The gateway keeps one Swift core loaded when switching IDs. The plain
`swift-qwen4-35b-a3b-nvfp4-mxfp8` ID defaults to steering scale `0.0`.
Appending `-glp` selects `0.5`. Explicit `core_parameters.steering_scale`
values override either default. The standalone GLP core still defaults to
`0.5`. Use the separate `swift-mxfp8` export only when you need the
[original unsteered baseline](validation/2026-12-12/README.md#swift-mxfp8-with-cyber-glp).

Send requests to the gateway using the [model ID](#try-swift-qwen4) you
want. Keep `"reasoning_effort": "xhigh"` for Swift. The gateway assigns
backend ports and unloads the previous model before starting the next one.

The example runs `serve.sh` in the foreground. The script replaces itself
with the Docker client, so `cmdStop` can stop the container by name
(`qwen4-35b-a3b-${PORT}-${PID}`). Startup takes about 30 seconds.
`/health` returns HTTP 200 when ready. Setting
`RESPONSE_METRICS=1` enables [patches/flare_response_metrics.py](patches/flare_response_metrics.py)
so `flare` emits per-request timing metrics for llama-swap's Prefill and Decode
Activity columns.

## Validation

To check Swift MXFP8 while it is running, use the standalone port below
or substitute your llama-swap URL.

```bash
python3 scripts/smoke.py http://127.0.0.1:8047 swift-qwen4-35b-a3b-nvfp4-mxfp8
python3 scripts/strict_tools.py http://127.0.0.1:8047 swift-qwen4-35b-a3b-nvfp4-mxfp8
```

- [scripts/smoke.py](scripts/smoke.py): reasoning, thinking off, streaming, tool
  call and tool-result roundtrip, vision image check, and four concurrent
  requests. Tool calls are never executed.
- [scripts/strict_tools.py](scripts/strict_tools.py) checks strict auto,
  required, typed, streamed and parallel tool calls, plus a non-strict control.
  Run again with `--effort off` to check the thinking-disabled path.
- [scripts/tool_code_eval.py](scripts/tool_code_eval.py): 10 deterministic
  (`T=0`) tool-calling, multi-turn roundtrip, strict JSON schema, and static
  C++/Python/Rust/VRAM code-reasoning checks (no model code executed).
- [scripts/needle.py](scripts/needle.py): exact retrieval from one long prompt.
- [scripts/bench.py](scripts/bench.py): `decode`, `prefill`, `depth_decode`,
  `needle`, `stress`, `concurrency`, and `gsm8k` suites. Use
  `decode --temperature 0` for greedy decoding. Run it without other clients.
  `step_ms` divides the time between the first and last streamed tokens by
  the change in the server's verification round counter.
- [scripts/agentbench.py](scripts/agentbench.py): coding-agent decode over long
  tool-result histories from any Python source tree.

See the [December 17 NVIDIA/Swift closure report](validation/2026-12-17/README.md),
[strict function call results](validation/2026-12-13/README.md),
[Swift comparison and reproduction steps](validation/2026-12-12/README.md),
and [JMNI validation](validation/2026-12-10/README.md).
Version history is in [CHANGELOG.md](CHANGELOG.md), and the full log of
profiling, microbenchmarks, and rejected options is in
[EXPERIMENTS.md](EXPERIMENTS.md).

## Credits

- The Qwen team for the Qwen4 35B-A3B base model.
- JMNI-Labs for the default [NVFP4 Hybrid checkpoint](https://huggingface.co/JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid)
  with calibrated MXFP8 attention and FP8 KV scales.
- UkisAI for the [Swift Qwen4 fine-tune](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B)
  and AdrienBrault for the [NVFP4A16 Four-Over-Six checkpoint](https://huggingface.co/AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6)
  used by all Swift profiles.
- RadixArk for the NVFP4 routed experts in JMNI and the
  [DFlash2 draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) shared by JMNI and Swift.
- [Matt Suiche](https://x.com/msuiche) for the optional
  [Cyber GLP steering vectors](https://huggingface.co/msuiche/Qwen4-35B-A3B-msuiche-cyber-GLP-L39).
- NVIDIA for the [Hyperflare runtime](https://github.com/NVIDIA/hyperflare-inference)
  and Local Inference Lab for the [Qwen4 Blackwell recipe](https://github.com/local-inference-lab/hyperflare-recipes)
  and [FlashInfer SM120 kernels](https://github.com/local-inference-lab/flashinfer).

See [config.sh](config.sh) and the [Dockerfile](Dockerfile) for pinned revisions.

## Files

| Path | Purpose |
| --- | --- |
| [`Dockerfile`](Dockerfile) | Builds Rust `flare` binary and pinned Hyperflare preparation stack |
| [`config.sh`](config.sh) | Profile defaults, ports, cache paths, and pinned revisions |
| [`build.sh`](build.sh) | Builds the local Docker image |
| [`export.sh`](export.sh) | One-time GPU core export via `ignition export` |
| [`install.sh`](install.sh) | Builds the image, fetches weights, and exports the core |
| [`serve.sh`](serve.sh) | Foreground `flare run` container (execs `docker run`) |
| [`start.sh`](start.sh), [`stop.sh`](stop.sh) | Background server with `server-${PORT}.pid` and `.log` |
| [`patches/`](patches) | [Build and export patches](#patches) for the runtime, KV cache, Swift MXFP8, and GLP |
| [`scripts/`](scripts) | Weight downloads, GLP conversion, validation, benchmarks, and charts |
| [`assets/`](assets) | Banner and light/dark SVG charts |
| [`validation/`](validation) | Reproduction steps, results, raw benchmark JSON, and run logs |
| [`CHANGELOG.md`](CHANGELOG.md) | Release history and comparisons with earlier builds |
| [`EXPERIMENTS.md`](EXPERIMENTS.md) | Profiling breakdown, A/B wins, and pruned dead ends on SM120 |
| [`WATCHLIST.md`](WATCHLIST.md) | Upstream changes and experiments under consideration |
| [`examples/llama-swap.yaml`](examples/llama-swap.yaml) | Single-GPU routing for JMNI, NVIDIA, both calibrated hybrids and both Swift MXFP8 IDs |

## License

This repository's code is licensed under the [MIT License](LICENSE).
Before using or redistributing weights or exported cores, check the license
for each set of weights and each third-party component involved.
