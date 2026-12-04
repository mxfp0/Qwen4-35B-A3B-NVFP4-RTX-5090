# Qwen4 35B-A3B on a single RTX 5090

Serve [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
on one 32 GB RTX 5090 with the **full 262,144-token context and DFlash2
speculative decoding at the same time**, through SGLang's Qwen4 Docker image
and five small patches that make each DFlash2 step about 14% faster with the
target model's weights and precision unchanged.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero.dark.svg">
  <img alt="Headline numbers: 262,144-token context, 421 tok/s code decode, 11.2K tok/s prefill at 254K tokens, 98.5% on 200 GSM8K problems" src="assets/hero.light.svg">
</picture>

SGLang's own RTX 5090 recipe for DFlash2 stops at 32,768 tokens. This setup
keeps DFlash2, stores the KV cache in FP8 and does not load the vision tower,
which frees exactly enough memory for one full-length request. It is
**text only**; one environment variable switches back to a vision profile.

| | |
| --- | --- |
| Context | 262,144 tokens, one request at a time |
| Decode | 248 tok/s prose, 421 code, 660 on a math word problem (DFlash2, single stream); stock SGLang 216 / 328 / 568 |
| Coding-agent decode | 365 tok/s over 8K–100K tool-result histories; stock SGLang 307 |
| Prefill | 11,100–11,800 tok/s from 16K to 254K tokens; 22.6 s to first token at 254K |
| Accuracy | GSM8K 197/200 with thinking, the same as stock SGLang and the model card's NVFP4 result |
| Long context | Exact retrieval at 10/50/90% depth up to 254K; 8K-token output after a 238K prompt |
| Features | Reasoning (on by default), `reasoning_effort`, thinking off, tool calls, streaming, prefix caching |

## Requirements

- One NVIDIA Blackwell GPU with 32 GB of VRAM and nothing else running on it,
  including a desktop session: a 254K-token prompt peaks at 31,602 of 32,607 MiB.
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
  <img alt="Decode speed: patched DFlash2 248 prose, 421 code, 660 reasoning tok/s; stock SGLang 216, 328, 568; no speculation 191 for all three" src="assets/decode.light.svg">
</picture>

| Prompt | DFlash2, patched (default) | Accept length | DFlash2, stock SGLang | Accept length | No speculation, vision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prose essay | 248 tok/s | 2.0 | 216 tok/s | 2.0 | 191 tok/s |
| Python module with tests | 421 tok/s | 3.4 | 328 tok/s | 3.1 | 191 tok/s |
| Math word problem | 660 tok/s | 5.3 | 568 tok/s | 5.4 | 191 tok/s |

One prompt per category, median of three streams of up to 1,024 tokens with
thinking on, timed from the first to the last streamed token. The word problem
runs finished early (760–940 tokens). Accept length is generated tokens per
verify step from SGLang's `/metrics`; it varies from run to run (the three code
runs measured 338, 421 and 466 tok/s), so the steadier comparison is time per
step: 7.9–8.0 ms patched against 9.3–9.4 ms stock in all three categories.
The cookbook's 32K recipe with BF16 KV measured 220 / 351 / 587 tok/s with stock
SGLang. DFlash2 helps most where the next tokens are predictable; on prose it is
a modest gain.

**Coding-agent decode.** [scripts/agentbench.py](scripts/agentbench.py) builds
conversations of real source files returned as tool results (8K, 32K and 100K
tokens), then asks for five kinds of final turns twice each, thinking on and the
model's default sampling. Model-generated tool calls are recorded, never run.

| History | Patched (default) | Stock SGLang |
| ---: | ---: | ---: |
| 8K tokens | 374 tok/s | 303 tok/s |
| 32K tokens | 372 tok/s | 327 tok/s |
| 100K tokens | 350 tok/s | 294 tok/s |
| Time per DFlash2 step, all 30 turns | 8.26 ms | 9.63 ms |

### Prefill

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/prefill.dark.svg">
  <img alt="Prefill throughput rises from 5.7K tok/s at 1K tokens to about 11.6K at 64K and stays above 11K up to 254K" src="assets/prefill.light.svg">
</picture>

| Prompt tokens | Time to first token | Prefill tok/s |
| ---: | ---: | ---: |
| 1,050 | 0.19 s | 5,664 |
| 4,107 | 0.45 s | 9,162 |
| 16,403 | 1.48 s | 11,095 |
| 32,826 | 2.89 s | 11,361 |
| 65,546 | 5.64 s | 11,630 |
| 130,993 | 11.11 s | 11,795 |
| 196,578 | 17.19 s | 11,438 |
| 254,185 | 22.62 s | 11,235 |

Unique filler prompts with thinking off, one output token, no prefix-cache hits
(the script asserts `cached_tokens == 0`). Medians of three runs up to 32K, two
up to 128K and one above. TTFT includes HTTP and tokenization. The patches do
not touch prefill: stock SGLang and the vision profile without DFlash2 are
within 5% at every size.

### Decode as the context fills

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/depth.dark.svg">
  <img alt="Patched decode stays between 215 and 233 tok/s from 1K to 246K tokens of context; stock between 189 and 208" src="assets/depth.light.svg">
</picture>

Qwen4 keeps a KV cache in only 10 of its 40 layers; the other 30 are Gated
DeltaNet layers with a fixed-size state. Decode barely slows down as the
context grows: 233 tok/s after 1K tokens, 220 tok/s after 246K (thinking off,
1,024-token story, DFlash2 on; stock SGLang 194 and 189).

### Long context and accuracy

| Check | Result |
| --- | --- |
| Needle retrieval, 32K / 128K / 254K tokens at 10%, 50%, 90% depth | 9/9 exact, 3 s / 11.5 s / 23 s each |
| Three distinct prompts of 250,101, 252,125 and 254,034 tokens back to back | 3/3 exact, 22.6–23.2 s each |
| Three-turn conversation on a 248K-token prefix | 3/3 correct; turn three reused 248,000 cached tokens and answered in 0.30 s |
| Long answer after a 238,060-token prompt (8,192-token limit) | 6,497 tokens, stopped on its own, in 45 s |
| GSM8K, first 200 test problems, thinking on, temperature 0 | **197/200 (98.5%)** |
| Peak sampled VRAM during the stress run | 31,602 of 32,607 MiB; no out-of-memory errors |

The model card reports 98.5% (197/200) for this NVFP4 checkpoint on its own
200-example GSM8K subset, not necessarily the same problems. Stock SGLang scored
197/200 in this profile and 196/200 in both other profiles below, so neither FP8
KV, DFlash2, skipping the vision tower nor the patches moved accuracy beyond
run-to-run noise. Needle prompts are synthetic, and these
checks are not a full-context quality or long-agent reliability certification.

Prefix caching works across turns. In a six-turn conversation on a 60K
prompt, turns two to six reused 60,032–60,160 cached tokens and reached the
first token in 0.12–0.16 s instead of 5.3 s. On the 248K conversation the
second turn reprocessed the prefix and the third hit the cache. During the first
prompts above 240K tokens, PyTorch's allocator retries a few allocations after
freeing its cache (16 times in the patched stress run, 18 with stock SGLang); it
recovered every time in these runs.

## How it fits in 32 GB

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/vram.dark.svg">
  <img alt="VRAM: 22.51 GiB target weights, 1.87 draft and its FP8 lm_head copy, 3.12 KV cache, 2.21 runtime, 2.13 free" src="assets/vram.light.svg">
</picture>

The routed experts are NVFP4 and the rest of the network is BF16: 22.5 GiB on
the GPU with the vision tower skipped. The 19 GiB PLE n-gram table stays in
pinned host RAM (`--ple-offload-embedding`). The DFlash2 draft adds 1.4 GiB and
the patches' FP8 copy of the output head for the draft another 0.47 GiB, which
is why the default memory fraction is 0.925 instead of stock SGLang's 0.91.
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
| DFlash2, FP8 KV, vision tower skipped, 0.91, stock SGLang | 262,144 | Stress run passes; `SPEED_PATCHES=0` |
| DFlash2 with the patches at 0.91 | 240,000 | The FP8 head copy takes the room |
| **DFlash2 with the patches, FP8 KV, vision tower skipped, 0.925** | **262,144** | **Default: stress run above passes** |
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

## The patches

`serve.sh` mounts the files in [patches/](patches) into the container and runs
them before SGLang starts; each edits the installed SGLang source and fails
loudly if its anchor text is missing, so a different image cannot be patched
silently. They apply with `SPEC=dflash` (the default); `SPEED_PATCHES=0`
serves stock SGLang. They were measured only with one request and FP8 KV for
target and draft; use `SPEED_PATCHES=0` for other DFlash2 setups, such as the
cookbook recipe below, until they have been tested.

| Change | What it does | Time per step at 32K |
| --- | --- | ---: |
| None (stock SGLang) | | 9.62 ms |
| `--attention-backend triton` | SGLang's FlashInfer attention backend needs the sequence lengths on the CPU, so every DFlash2 step waited for a device-to-host copy and the GPU sat idle while the host caught up. The Triton backends need no copy. Qwen4's own sparse attention (QSA) and DeltaNet kernels are the same either way. | 9.14 ms |
| `dflash_splitkv_cuda.py`, `splitk_small_n.py` | Enable SGLang's split-KV kernel for the draft block's attention, which upstream limits to AMD GPUs and non-causal drafts (this draft is causal), and split the reduction of narrow BF16 projections across more of the GPU | 8.61 ms |
| `fp8_kernel.py`, `draft_fp8_head.py` | The draft scores its candidates against an FP8 copy of the 248,320 × 2,048 output head: 306 µs instead of 604 µs per step | 8.32 ms |
| `fp8_draft.py` | FP8 weights for the draft's MLP and attention output projections | 8.19 ms |

Steps are timed on the 32K coding-agent conversations, ten turns each. The
target model still computes every token it outputs from the original weights,
and the draft only proposes tokens for the target to accept or reject, so
draft precision changes speed, not output. Kernel changes do reorder floating
point sums: greedy outputs were scored against a BF16-KV reference without
speculation, and matched its top token 94.8% of the time patched, against
94.6% and 94.8% for stock SGLang with and without DFlash2.

**Opt-in: `FP8_DENSE=gdn,shared`.** Stores the target's DeltaNet projections
and shared experts in FP8 with per-channel scales: 7.61 ms per step and
402 tok/s on the 32K conversations, 7% faster than the default, but not free.
Greedy agreement with the reference fell to 94.4%, and teacher-forced scoring
raised the KL divergence from the reference by about 0.005 over the noise floor.
It is off by default.

What did not help, with details in [validation/2026-12-04](validation/2026-12-04/README.md):

| Tried | Result |
| --- | --- |
| vLLM with the Rust frontend, following its Qwen4 recipe | No DFlash2 support for Qwen4 (MTP and n-gram only). Best was MTP-3 with Marlin MoE: 283 tok/s at 32K, against 372 here; without speculation within 5% of SGLang |
| `--enable-torch-compile` | CUDA graph capture fails |
| Speculative attention mode `decode` | No change |
| A rewritten hyper-connection mixing kernel | 10.1 → 9.2 µs per call, under 1% per step; not shipped |
| FP8 for the draft's QKV and context projections | SGLang reads those weights directly; acceptance collapsed to 1.0. `fp8_draft.py` skips them |

## Other profiles

All are environment variables for `start.sh` or `serve.sh`:

| Profile | Variables | Context | Decode (single stream) |
| --- | --- | --- | --- |
| Default: DFlash2, text only, patched | none | 262,144, 1 request | 248–660 tok/s |
| Same, stock SGLang | `SPEED_PATCHES=0` | 262,144, 1 request | 216–568 tok/s |
| Vision, no speculation | `VISION=1 SPEC=none MEM_FRACTION=0.90` | 262,144, 1 request | 191 tok/s |
| Vision, four requests, native FP4 KV | `VISION=1 SPEC=none MEM_FRACTION=0.90 KV_CACHE_DTYPE=fp4_e4m3_block16 MAX_TOTAL_TOKENS=630208 MAX_RUNNING_REQUESTS=4 MAMBA_STRATEGY=extra_buffer_lazy MAMBA_CACHE_SIZE=16 PREFILL_CHUNK=2048` | 262,144 each, 630,208 shared | 189 tok/s; 325 aggregate with two streams, 615 with four |
| Cookbook DFlash2 recipe, vision | `SPEED_PATCHES=0 VISION=1 MEM_FRACTION=0.90 KV_CACHE_DTYPE=auto DRAFT_KV_CACHE_DTYPE=bf16 MAX_TOTAL_TOKENS=32768 CONTEXT_LENGTH=32768 MAX_RUNNING_REQUESTS=16 MAMBA_CACHE_SIZE=12 PREFILL_CHUNK=2048` | 32,768 shared, 2 requests | 220–587 tok/s |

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
| `MEM_FRACTION` | `0.925` with the patches, else `0.91` | SGLang `--mem-fraction-static` |
| `SPEED_PATCHES` | `1` | `0` serves stock SGLang; the patches only apply with `SPEC=dflash` |
| `FP8_DENSE` | empty | `gdn,shared` stores those target weights in FP8: faster, slightly less accurate (see above); measured only with DFlash2 and the patches |
| `DFLASH_BLOCK`, `QSA_INDEXER_DTYPE`, `MAMBA_SSM_DTYPE` | `8`, `fp8_e4m3`, `bfloat16` | Draft block size and the precision of the attention indexer and recurrent state; the quality reference used `bfloat16` and `float32` |
| `EXTRA_ARGS`, `EXTRA_ENV`, `EXTRA_PATCHES` | empty | Experiment hooks: more SGLang flags, container variables and patch scripts, space-separated |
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
- [scripts/agentbench.py](scripts/agentbench.py): decode speed on long
  coding-agent conversations, from any Python source tree.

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
| `patches/` | SGLang source patches applied at container start |
| `start.sh`, `stop.sh` | Background server with `server-${PORT}.pid` and `.log` |
| `scripts/` | Download, smoke, needle, benchmark and chart scripts |
| `assets/` | Light and dark SVG charts |
| `validation/` | Raw results and the run log |
| `examples/llama-swap.yaml` | Gateway entry |

## License

MIT for this repository. The NVFP4 checkpoint is Apache-2.0; the draft model's
card states no license. Check both model cards before redistributing weights.
