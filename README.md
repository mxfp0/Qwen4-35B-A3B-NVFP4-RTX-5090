# Qwen4 35B-A3B on a single RTX 5090

Serve [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
on one 32 GB RTX 5090 with the **full 262,144-token context and DFlash2
speculative decoding at the same time**, through SGLang's Qwen4 Docker image.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero.dark.svg">
  <img alt="Headline numbers: 262,144-token context, 328 tok/s code decode, 10.9K tok/s prefill at 254K tokens, 98.5% on 200 GSM8K problems" src="assets/hero.light.svg">
</picture>

SGLang's own RTX 5090 recipe for DFlash2 stops at 32,768 tokens. This setup
keeps DFlash2, stores the KV cache in FP8 and does not load the vision tower,
which frees exactly enough memory for one full-length request. It is
**text only**; one environment variable switches back to a vision profile.

| | |
| --- | --- |
| Context | 262,144 tokens, one request at a time |
| Decode | 216 tok/s prose, 328 code, 568 on a math word problem (DFlash2, single stream) |
| Prefill | 10,900–11,700 tok/s from 16K to 254K tokens; 23 s to first token at 254K |
| Accuracy | GSM8K 197/200 with thinking, in line with the model card's NVFP4 result |
| Long context | Exact retrieval at 10/50/90% depth up to 254K; 8K-token output after a 238K prompt |
| Features | Reasoning (on by default), `reasoning_effort`, thinking off, tool calls, streaming, prefix caching |

## Requirements

- One NVIDIA Blackwell GPU with 32 GB of VRAM and nothing else running on it,
  including a desktop session: a 254K-token prompt peaks at 32,074 of 32,607 MiB.
  Tested headless on an RTX 5090 (SM120), driver 595.99.02. `serve.sh` waits
  for 31,000 MiB of free VRAM before it starts.
- About **25 GiB of free host RAM**: the 19 GiB FP8 n-gram embedding table (PLE)
  lives in pinned host memory, not on the GPU.
- Docker with the NVIDIA Container Toolkit (`docker run --gpus` must work).
- About 45 GB of disk for weights and 55 GB for the unpacked image.

## Quick start

```bash
./install.sh          # pull the pinned image, download and check the model and draft
./start.sh            # serve on 127.0.0.1:8041 in the background
curl http://127.0.0.1:8041/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b-nvfp4",
  "messages": [{"role": "user", "content": "Explain B-trees in two sentences."}],
  "max_tokens": 4096
}'
./stop.sh
```

The first start compiles and autotunes kernels for about six minutes; later
starts reuse the `qwen4-35b-a3b-cache` Docker volume and take about two.
`./serve.sh` runs the same server in the foreground for supervisors such as
llama-swap or systemd.

Weights go to `~/models/RadixArk` unless `MODEL_ROOT` is set; set `HF_TOKEN` if
your Hugging Face access needs it. `install.sh` downloads inside the pinned
image, checks every file's size against the Hub at the pinned revision and that
every shard named in the index is present, then writes `.installed-revision`.
It does not verify checksums. `serve.sh` refuses to start without that marker.
Xet transfers are disabled during install because they stalled on our network;
plain HTTPS ran at 10–20 MiB/s.

## API notes

- **Reasoning** is on by default and returned in `message.reasoning_content`.
  Set `reasoning_effort` (`off`, `low`, `high`, `xhigh`; reasoning length grows
  with the level) or turn thinking off with `"chat_template_kwargs": {"enable_thinking": false}`.
- **Tools.** Standard OpenAI `tools`; the `qwen4` parser returns `tool_calls`
  with JSON `arguments`.
- **Sampling.** Leave it unset to inherit `generation_config.json` (temperature
  1.0, top_p 0.95, top_k 20). For thinking off the SGLang cookbook suggests
  temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5.
- **Text only.** Image requests are rejected in the default profile; start with
  `VISION=1 SPEC=none MEM_FRACTION=0.90` for images.
- **Usage.** `usage.prompt_tokens_details.cached_tokens` reports prefix-cache
  hits. Streaming clients get usage with `stream_options: {"include_usage": true}`.

## Benchmarks

Measured on December 4, 2026 with [scripts/bench.py](scripts/bench.py) directly
against the server port, one request at a time unless noted. Raw results are in
[validation/2026-12-04/bench](validation/2026-12-04/bench); the charts are
generated from those files by [scripts/charts.py](scripts/charts.py).

### Decode

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/decode.dark.svg">
  <img alt="Decode speed: DFlash2 216 prose, 328 code, 568 reasoning tok/s; no speculation 191 for all three" src="assets/decode.light.svg">
</picture>

| Prompt | DFlash2, text only (default) | Accept length | No speculation, vision |
| --- | ---: | ---: | ---: |
| Prose essay | 216 tok/s | 2.0 | 191 tok/s |
| Python module with tests | 328 tok/s | 3.1 | 191 tok/s |
| Math word problem | 568 tok/s | 5.4 | 191 tok/s |

One prompt per category, median of three streams of up to 1,024 tokens with
thinking on, timed from the first to the last streamed token. The word problem
runs finished early (two of three at about 870 tokens). The cookbook's 32K
recipe with BF16 KV measured 220 / 351 / 587 tok/s on the same prompts, so the
262K context costs 2–7% of decode speed. Accept length is generated tokens per verify
step from SGLang's `/metrics`. DFlash2 helps most where the next tokens are
predictable; on prose it is a modest gain.

### Prefill

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/prefill.dark.svg">
  <img alt="Prefill throughput rises from 5.9K tok/s at 1K tokens to about 11.7K at 64K and stays near 11K up to 254K" src="assets/prefill.light.svg">
</picture>

| Prompt tokens | Time to first token | Prefill tok/s |
| ---: | ---: | ---: |
| 1,050 | 0.18 s | 5,903 |
| 4,107 | 0.44 s | 9,413 |
| 16,403 | 1.49 s | 11,027 |
| 32,826 | 2.90 s | 11,327 |
| 65,546 | 5.59 s | 11,717 |
| 130,993 | 11.28 s | 11,617 |
| 196,578 | 17.62 s | 11,154 |
| 254,185 | 23.24 s | 10,936 |

Unique filler prompts with thinking off, one output token, no prefix-cache hits
(the script asserts `cached_tokens == 0`). Medians of three runs up to 32K, two
up to 128K and one above. TTFT includes HTTP and tokenization. The vision
profile without DFlash2 is within 3% at every size.

### Decode as the context fills

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/depth.dark.svg">
  <img alt="Decode speed stays between 189 and 208 tok/s from 1K to 246K tokens of context" src="assets/depth.light.svg">
</picture>

Qwen4 keeps a KV cache in only 10 of its 40 layers; the other 30 are Gated
DeltaNet layers with a fixed-size state. Decode barely slows down as the
context grows: 194 tok/s after 1K tokens, 189 tok/s after 246K (thinking off,
1,024-token story, DFlash2 on).

### Long context and accuracy

| Check | Result |
| --- | --- |
| Needle retrieval, 32K / 128K / 254K tokens at 10%, 50%, 90% depth | 9/9 exact, 3 s / 11.5 s / 23 s each |
| Three distinct prompts of 250,101, 252,125 and 254,034 tokens back to back | 3/3 exact, about 22.5 s each |
| Three-turn conversation on a 248K-token prefix | 3/3 correct; turn three reused 248,000 cached tokens and answered in 0.32 s |
| 8,192-token answer after a 238,060-token prompt | Completed in 56 s |
| GSM8K, first 200 test problems, thinking on, temperature 0 | **197/200 (98.5%)** |
| Peak sampled VRAM during the stress run | 32,074 of 32,607 MiB; no out-of-memory errors |

The model card reports 98.5% (197/200) for this NVFP4 checkpoint on its own
200-example GSM8K subset, not necessarily the same problems. Ours scored 196/200 in both
other profiles below, so neither FP8 KV, DFlash2 nor skipping the vision tower moved
accuracy beyond run-to-run noise. Needle prompts are synthetic, and these
checks are not a full-context quality or long-agent reliability certification.

Prefix caching works across turns. In a six-turn conversation on a 60K
prompt, turns two to six reused 60,032–60,160 cached tokens and reached the
first token in 0.12–0.16 s instead of 5.3 s. On the 248K conversation the
second turn reprocessed the prefix and the third hit the cache. During the first
prompt above 240K tokens, PyTorch's allocator retries a few allocations after
freeing its cache; it recovered every time in these runs.

## How it fits in 32 GB

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/vram.dark.svg">
  <img alt="VRAM: 22.51 GiB target weights, 1.28 draft, 3.12 KV cache, 2.84 runtime, 2.09 free" src="assets/vram.light.svg">
</picture>

The routed experts are NVFP4 and the rest of the network is BF16: 22.5 GiB on
the GPU with the vision tower skipped. The 19 GiB PLE n-gram table stays in
pinned host RAM (`--ple-offload-embedding`). The DFlash2 draft adds 1.3 GiB.
That leaves room for 262,144 tokens of FP8 KV for target and draft (3.1 GiB)
plus about 2 GiB of headroom, which long prefills need: each attention layer
packs the whole prefix into a temporary BF16 buffer that grows with the prompt.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/context.dark.svg">
  <img alt="KV tokens per configuration: recipe 32,768; DFlash2 with vision 182,592; default 262,144; no speculation 262,144; FP4 KV 630,208" src="assets/context.light.svg">
</picture>

What we tried on the way:

| Configuration | KV tokens | Result |
| --- | ---: | --- |
| SGLang cookbook RTX 5090 DFlash2 recipe (BF16 KV, vision) | 32,768 | Works; the recipe caps the pool, and Mamba state slots cap 16 requests to 2 |
| DFlash2, FP8 KV, vision, memory fraction 0.90 | 182,592 | Works, but short of 262K |
| DFlash2, FP8 KV, vision, memory fraction 0.94 | 262,144 | Allocates, then runs out of memory near 163K tokens of prefill |
| Built-in MTP head (`SPEC=mtp`) | 14,272 | The BF16 MTP head alone takes 3.5 GiB |
| DFlash2 with FP4 KV | — | Refused: the draft must share the KV format, and an FP4 draft fails CUDA graph capture |
| DFlash2 with paged experts in host RAM | — | Refused: paged experts only support the built-in MTP draft |
| **DFlash2, FP8 KV, vision tower skipped, 0.91** | **262,144** | **Default: stress run above passes** |
| No speculation, FP8 KV, vision, 0.90 | 262,144 | Works, 191 tok/s |
| No speculation, native FP4 KV, vision, 4 requests | 630,208 | Works, 189 tok/s single stream, 615 tok/s with four |

**Skipping the vision tower.** SGLang's `--language-model-only` flag rejects
Qwen4 in this image and `--disable-multimodal` still loads the weights. The
model code itself honours the config field `language_model_only`, so
`serve.sh` sets it with `--json-model-override-args` and startup logs
`skipped 333 visual weights` (0.83 GiB).

**Why FP8 KV.** Qwen4 is trained for an NVFP4 KV cache and SGLang uses FP4 KV
by default on Blackwell, but DFlash2 cannot run with it. FP8 is higher
precision than the trained format; the GSM8K results above show no difference.

## Other profiles

All are environment variables for `start.sh` or `serve.sh`:

| Profile | Variables | Context | Decode (single stream) |
| --- | --- | --- | --- |
| Default: DFlash2, text only | none | 262,144, 1 request | 216–568 tok/s |
| Vision, no speculation | `VISION=1 SPEC=none MEM_FRACTION=0.90` | 262,144, 1 request | 191 tok/s |
| Vision, four requests, native FP4 KV | `VISION=1 SPEC=none MEM_FRACTION=0.90 KV_CACHE_DTYPE=fp4_e4m3_block16 MAX_TOTAL_TOKENS=630208 MAX_RUNNING_REQUESTS=4 MAMBA_STRATEGY=extra_buffer_lazy MAMBA_CACHE_SIZE=16 PREFILL_CHUNK=2048` | 262,144 each, 630,208 shared | 189 tok/s; 325 aggregate with two streams, 615 with four |
| Cookbook DFlash2 recipe, vision | `VISION=1 MEM_FRACTION=0.90 KV_CACHE_DTYPE=auto DRAFT_KV_CACHE_DTYPE=bf16 MAX_TOTAL_TOKENS=32768 CONTEXT_LENGTH=32768 MAX_RUNNING_REQUESTS=16 MAMBA_CACHE_SIZE=12 PREFILL_CHUNK=2048` | 32,768 shared, 2 requests | 220–587 tok/s |

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `PORT` | `8041` | Host port |
| `BIND_ADDRESS` | `127.0.0.1` | Host address to publish on; `0.0.0.0` exposes it to the LAN |
| `GPU_UUID` / `GPU` | `0` | One GPU, by UUID or index |
| `SPEC` | `dflash` | `dflash`, `mtp` or `none` |
| `VISION` | `0` | `1` loads the vision tower and accepts images |
| `CONTEXT_LENGTH` | `262144` | Maximum tokens per request |
| `MAX_TOTAL_TOKENS` | `262144` | KV pool size shared by all requests |
| `MAX_RUNNING_REQUESTS` | `1` | Requests decoded at once |
| `KV_CACHE_DTYPE` / `DRAFT_KV_CACHE_DTYPE` | `fp8_e4m3` | Target and draft KV formats |
| `MEM_FRACTION` | `0.91` | SGLang `--mem-fraction-static` |
| `PREFILL_CHUNK` | `1024` | Prefill chunk size |
| `MAMBA_CACHE_SIZE`, `MAMBA_STRATEGY` | `5`, `extra_buffer` | Recurrent-state slots; each request holds five |
| `MIN_FREE_MIB` | `31000` | Free VRAM required before starting |
| `RESPONSE_METRICS` | `0` | `1` adds vLLM-style `metrics` (TTFT, mean inter-token latency) to chat responses for llama-swap's Prefill and Decode columns; patches the container's SGLang at start |
| `SERVED_MODEL_ID` | `qwen4-35b-a3b-nvfp4` | Model name in the API |
| `MODEL_ROOT`, `CACHE_VOLUME` | see `config.sh` | Weights path, JIT cache volume |

Change memory settings only together with fresh long-prompt checks:
`python3 scripts/bench.py stress --gpu 0 --output stress.json`.

## llama-swap

[examples/llama-swap.yaml](examples/llama-swap.yaml) runs `serve.sh` in the
foreground. `serve.sh` execs `docker run`, so llama-swap's `${PID}` is the
Docker client and the container is named `qwen4-35b-a3b-${PORT}-${PID}`; the
example's `cmdStop` stops exactly that container. The container only listens on
localhost, so the entry sets `proxy`. It also sets `RESPONSE_METRICS=1`: stock
SGLang returns no per-request timings, so without it the Activity page shows
Prefill and Decode as unknown.

## Validation

- [scripts/smoke.py](scripts/smoke.py): reasoning, thinking off, streaming, a
  tool call and tool-result roundtrip, an image (vision profiles) and four
  queued requests. It never executes model-generated tool calls.
- [scripts/needle.py](scripts/needle.py): exact retrieval from one long prompt.
- [scripts/bench.py](scripts/bench.py): the `decode`, `prefill`, `depth_decode`,
  `needle`, `stress`, `concurrency` and `gsm8k` suites behind every number here.

[validation/2026-12-04](validation/2026-12-04/README.md) lists every run,
including the configurations that failed.

## Credits

- [RadixArk](https://huggingface.co/RadixArk) for the NVFP4 checkpoint and the
  DFlash2 draft, and the [SGLang Qwen4 cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B)
  for the base flags and the PLE offload.
- [dbirks/home-k8s#181](https://github.com/dbirks/home-k8s/issues/181)
  documented MTP, DFlash2 and FP4 KV runs on another RTX 5090 with this image;
  it pointed at the Mamba state-slot and prefill-memory limits.

## Files

| Path | Purpose |
| --- | --- |
| `config.sh` | Pinned model, draft and image revisions |
| `install.sh` | Pull the image, download and check weights |
| `serve.sh` | Foreground server (execs `docker run`) |
| `start.sh`, `stop.sh` | Background server with `server-${PORT}.pid` and `.log` |
| `scripts/` | Download, smoke, needle, benchmark and chart scripts |
| `assets/` | Light and dark SVG charts |
| `validation/` | Raw results and the run log |
| `examples/llama-swap.yaml` | Gateway entry |

## License

MIT for this repository. The NVFP4 checkpoint is Apache-2.0; the draft model's
card states no license. Check both model cards before redistributing weights.
