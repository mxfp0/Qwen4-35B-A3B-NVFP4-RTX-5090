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
| `dflash-patched` | Default: DFlash2, FP8 KV, vision tower skipped, the five speed patches, Triton attention backends, memory fraction 0.925 | `decode`, `prefill`, `depth-decode`, `depth-decode-short`, `needle`, `stress`, `agent`, `gsm8k`, `smoke.jsonl`, `startup.txt`, `health.txt` (allocator retries) |
| `dflash-textonly` | The same with stock SGLang (`SPEED_PATCHES=0`), memory fraction 0.91 | `decode`, `prefill`, `depth-decode`, `depth-decode-short`, `needle`, `stress`, `agent`, `gsm8k`, `api-checks` (reasoning effort, six-turn cache reuse), `startup.txt`, gateway smoke and 257K needle |
| `nospec-vision` | `VISION=1 SPEC=none MEM_FRACTION=0.90` | `decode`, `prefill`, `gsm8k` |
| `nospec-fp4` | Native FP4 KV, four requests, 630,208-token pool | `decode`, `concurrency`, `gsm8k` |
| `recipe` | Cookbook DFlash2 recipe: BF16 KV, vision, 32,768 tokens | `decode`; text and image smoke checks passed |

Summary:

| Measure | Default (patched) | Stock SGLang | No speculation, vision | FP4 KV, 4 requests | Cookbook recipe |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decode prose / code / word problem, tok/s | 248 / 421 / 660 | 216 / 328 / 568 | 191 / 191 / 191 | 189 / 189 / 189 | 220 / 351 / 587 |
| Coding-agent decode at 8K / 32K / 100K, tok/s | 374 / 372 / 350 | 303 / 327 / 294 | — | — | — |
| Prefill at 254K tokens | 11,235 tok/s, 22.6 s | 10,936 tok/s, 23.2 s | 11,241 tok/s, 22.6 s | — | — |
| GSM8K, first 200 test problems | 197/200 | 197/200 | 196/200 | 196/200 | — |
| Aggregate decode, 2 / 4 streams | — | — | — | 325 / 615 tok/s | — |

An image request to the default text-only profile returns HTTP 400 (`Model only
supports text input`) and the server stays healthy.

GSM8K answers are extracted from the text after the first `####`. The default
run was rescored from its saved answers after a parser fix that had counted
`#### 5 ####` as unanswered; the other two runs used the fixed parser.
Failures are listed per item in each `gsm8k.json`.

The stress run (`stress.json`) sent three distinct 250–254K-token needle
prompts, a three-turn conversation on a 248K prefix and an answer of up to 8,192
tokens after a 238K prompt. All passed in both configurations. Stock SGLang
peaked at 32,074 MiB sampled VRAM and logged 18 `allocation failed with OOM`
allocator retries during the first long prefill; the patched default peaked at
31,602 MiB with 16 retries over the whole run. Neither logged an
`OutOfMemoryError`. Both GSM8K runs missed problems 12 and 119; stock also
missed 147 and the patched default 182.

The patched run logged three Triton kernels loading after serving had started
(`_sparse_gqa_chunk_prefill`, `_moe_align_small_numel_kernel`,
`_gather_qsa_compressed_keys_kernel`), with 0.50 GiB free. The stock server
behind the gateway logged the same three that afternoon with 0.54–0.55 GiB
free, so they are SGLang's own warm-up gap, not the patches.

The stock `agent.json` was recorded earlier the same evening (run B1 below)
with the same script and source tree; the source tree is the vLLM 0.29 wheel's
`vllm/v1` package, used only as realistic file contents.

## Speed patches (December 4, evening)

Each arm started a fresh server and ran the 32K coding-agent benchmark (five
tasks, two repeats, thinking on). Time per step is generated tokens divided by
the accept length, summed over the turns; it does not depend on how many draft
tokens a particular run happened to accept.

| Arm | Change from the row above | ms per step | tok/s |
| --- | --- | ---: | ---: |
| Stock | DFlash2 block 8, FP8 KV, FlashInfer attention, 0.91 | 9.62 | 317 |
| `--speculative-attention-mode decode` | instead of the next row | 9.63 | 304 |
| Triton draft attention only | `--speculative-draft-attention-backend triton` | 9.15 | 325 |
| Triton attention | `--attention-backend triton` | 9.14 | 325 |
| Split-KV draft attention, split-K narrow GEMV | `dflash_splitkv_cuda.py`, `splitk_small_n.py` | 8.61 | 331 |
| FP8 draft output head, 0.91 | `fp8_kernel.py`, `draft_fp8_head.py`; KV pool falls to 240,000 | 8.32 | 355 |
| Same at 0.925 | KV pool back to 262,144 | 8.32 | 357 |
| FP8 draft linears | `fp8_draft.py` (default) | 8.19 | 369 |
| FP8 target DeltaNet projections and shared experts | `FP8_DENSE=gdn,shared` (opt-in) | 7.61 | 402 |

Host profiling (py-spy on the scheduler) and PyTorch profiler kernel traces showed the stock DFlash2 step waiting on a device-to-host copy
of the sequence lengths that only the FlashInfer backend needs. After the
patches, the two passes over the 248,320-token output head (draft candidates and
target verify) were the largest single cost, about 0.9 ms of the 8.2 ms step,
and most BF16 projections ran at 1.5–1.7 TB/s.

Quality. Greedy continuations (up to 768 tokens) of 43 prompts in nine categories
(code, knowledge, math, multilingual, prose, tool use, and 32K, 120K and 200K
contexts) were scored teacher-forced by a reference server: no speculation,
BF16 KV, FP32 recurrent state, BF16 QSA indexer. Agreement is how often each
generated token was the reference's top token.

| Configuration | Agreement |
| --- | ---: |
| Stock, DFlash2 | 94.64% |
| Stock, no speculation | 94.81% |
| Patched default, started by `serve.sh` | 94.85% |
| Patched default + `FP8_DENSE=gdn,shared`, started by `serve.sh` | 94.38% |
| Earlier arms: patches without `fp8_draft.py` / with the opt-in | 94.93% / 94.18% |

The same reference configuration was started four times: once for the two
stock arms, once for each earlier arm and once for the final two; every corpus
was scored by exactly one start. The two final rows ran from this repository's
`serve.sh` and its final patch files; the opt-in's 7.61 ms row above is from
that run (7.73 ms in the earlier arm).

Teacher-forced scoring of one fixed sampled corpus, with weights rounded to FP8
in place and compared with a stock server, measured the opt-in's cost more
directly. A second stock run set the noise floor at KL 0.0409 and 94.65% top-1
match. FP8 DeltaNet projections and shared experts gave KL 0.0465 and 94.25%;
an FP8 target output head alone stayed at the floor (KL 0.0403, 94.45%).

Not adopted:

| Arm | Result |
| --- | --- |
| vLLM `0.1.dev26393` image with `VLLM_USE_RUST_FRONTEND=1`, NVFP4 KV, MTP-3 | 270 tok/s at 32K with FlashInfer MoE, 283 with Marlin; DFlash2 is refused for Qwen4 ("supports only its native MTP checkpoint and linear n-gram proposers"); 331,827 KV tokens |
| vLLM without speculation | 5.2–5.6 ms per token; SGLang without speculation 5.4 ms |
| vLLM `--moe-backend b12x` | Fails: the MTP head's MoE is unquantized |
| `--enable-torch-compile` with the patches | CUDA graph capture fails (`NotImplementedError`) |
| Rewritten hyper-connection mix kernel (one grid barrier) | 10.08 → 9.23 µs per call at 8 rows, about 0.07 ms per step; not shipped |
| FP8 draft QKV and context projections | Acceptance 1.0: SGLang reads those weights directly as BF16 matrices |
| DFlash2 blocks 4 and 6, stock | 287 and 306 tok/s at 32K, against 317 for block 8 |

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
