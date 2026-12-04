# Validation, December 4, 2026

## Environment

| Item | Value |
| --- | --- |
| GPU | RTX 5090 32 GB (SM120), PCIe 4.0 x16, 32,607 MiB visible |
| Driver | 595.99.02 |
| Host | 125 GiB RAM; the PLE table pins about 20 GiB |
| Docker | 29.1.3 with NVIDIA Container Toolkit |
| Image | `lmsysorg/sglang@sha256:1a2931d9…8165f` (`lmsysorg/sglang:qwen4`, SGLang `0.5.24.dev1+gcd1dc28`) |
| Model | `RadixArk/Qwen4-35B-A3B-NVFP4@7d83fac3c8f038eebf69d6373e332853fb5001a7` |
| Draft | `RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` |

## Benchmarks (`bench/`)

Produced by `scripts/bench.py` against the server port, one configuration per
directory. [configs.json](bench/configs.json) records the KV capacity of every
configuration and the VRAM budget of the default.

| Directory | Configuration | Files |
| --- | --- | --- |
| `dflash-textonly` | Default: DFlash2, FP8 KV, vision tower skipped, memory fraction 0.91 | `decode`, `prefill`, `depth-decode`, `depth-decode-short`, `needle`, `stress`, `gsm8k`, `api-checks` (reasoning effort, six-turn cache reuse), `startup.txt`, gateway smoke and 257K needle |
| `nospec-vision` | `VISION=1 SPEC=none MEM_FRACTION=0.90` | `decode`, `prefill`, `gsm8k` |
| `nospec-fp4` | Native FP4 KV, four requests, 630,208-token pool | `decode`, `concurrency`, `gsm8k` |
| `recipe` | Cookbook DFlash2 recipe: BF16 KV, vision, 32,768 tokens | `decode`; text and image smoke checks passed |

Summary:

| Measure | Default | No speculation, vision | FP4 KV, 4 requests | Cookbook recipe |
| --- | ---: | ---: | ---: | ---: |
| Decode prose / code / word problem, tok/s | 216 / 328 / 568 | 191 / 191 / 191 | 189 / 189 / 189 | 220 / 351 / 587 |
| Prefill at 254K tokens | 10,936 tok/s, 23.2 s | 11,241 tok/s, 22.6 s | — | — |
| GSM8K, first 200 test problems | 197/200 | 196/200 | 196/200 | — |
| Aggregate decode, 2 / 4 streams | — | — | 325 / 615 tok/s | — |

An image request to the default text-only profile returns HTTP 400 (`Model only
supports text input`) and the server stays healthy.

GSM8K answers are extracted from the text after the first `####`. The default
run was rescored from its saved answers after a parser fix that had counted
`#### 5 ####` as unanswered; the other two runs used the fixed parser.
Failures are listed per item in each `gsm8k.json`.

The stress run (`stress.json`) sent three distinct 250–254K-token needle
prompts, a three-turn conversation on a 248K prefix and an 8,192-token answer
after a 238K prompt. All passed; peak sampled VRAM was 32,074 MiB. The server
log showed 18 `allocation failed with OOM` allocator retries during the first
long prefill and no `OutOfMemoryError`.

## Configuration trials (`trials/`)

Earlier runs, kept as found. They used an earlier speed script that started its
clock after the response headers, so their TTFT fields read zero and their
speeds are not comparable to `bench/`.

| File | Configuration | Result |
| --- | --- | --- |
| `startup-cookbook-recipe.txt`, `first-start.jsonl`, `smoke.jsonl`, `speed.jsonl` | Cookbook DFlash2 recipe: BF16 KV, 32,768 tokens, 16 requests capped to 2 | Smoke checks passed; 216/340 tok/s prose/code |
| `smoke-262k.jsonl`, `needle-262k.jsonl` | No speculation, FP8 KV, 262,144, one request | Passed; 255K retrieval in 23 s |
| `fp4-*.jsonl` | No speculation, native FP4 KV, 630,208 tokens, four requests | Passed; 255K and two concurrent 200K retrievals |
| `fp8-final-*.jsonl` | No speculation, FP8 KV, vision, through the gateway | Passed |

Configurations that failed, from server logs that were not kept:

| Configuration | Failure |
| --- | --- |
| DFlash2, FP8 KV, vision, memory fraction 0.95, auto Mamba slots | CUDA out of memory in the warmup request |
| DFlash2, FP8 KV, vision, 0.93, two requests | 217,472 tokens; out of memory in QSA prefill packing at about 125K |
| DFlash2, FP8 KV, vision, 0.94, one request, 1024-token chunks | 262,144 tokens; out of memory at about 163K |
| `SPEC=mtp`, FP8 KV, 0.90 | Only 14,272 KV tokens: the BF16 MTP head takes 3.51 GiB |
| DFlash2 with paged experts | Refused: paged experts need the built-in NEXTN draft |
| `--language-model-only`, `--language-only` | Refused for `Qwen4ExpForConditionalGeneration` |
| `--disable-multimodal` alone | Starts, but still loads the vision weights (182,592 tokens with DFlash2 at 0.90) |

These are smoke checks and synthetic benchmarks, not full-context quality,
BF16-equivalence or long-agent reliability certification.
