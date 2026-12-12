# Swift Qwen4 on one RTX 5090, December 12, 2026

**Keep JMNI as the default.** Swift with MXFP8 attention had the best average on our 260-task suite. Its lead was small relative to repeat variation. Both Swift profiles use W4A16 NVFP4 experts. BF16 and MXFP8 below refer to the main attention projections.

## Methodology

We tested one profile at a time on the same RTX 5090. Each thinking-enabled request explicitly set `reasoning_effort` to `xhigh`. We measured quality and response time separately.

- **Quality.** We ran the same 260 tasks twice at temperature 0. Each correct answer counts once. We report the mean of the two totals and include truncated responses in the denominator.
- **Coding.** We timed 75 independent turns per profile at temperature 1. We summed server-reported thinking tokens and client-measured response times. Savings equal 100 × (1 − profile total / stock total). We did not score the generated code.
- **Python tracing.** We ran the same 100 CRUXEval-O problems at temperature 0 in the quality suite and at temperature 1 across five seeds in a separate test. We compared the extracted result with the expected text or a Python literal of the same type and value.
- **Sampling.** For CRUXEval-O, we shuffled the first 200 test indices with Python's `random.Random(1337)`, took the first 100 and sorted them. For MATH-500, we used one `random.Random(42)` instance to shuffle level 4 then level 5 and took 50 from each. We used all 30 AIME 2024 problems.

See [setup and controls](#setup-and-controls) for the runtime settings and [coding test instructions](#repeating-the-coding-test) for the exact request parameters.

## Explicit `xhigh` results

| Profile | Correct out of 260, two passes | Mean score | Mean thinking tokens per pass | Mean wall time | Time vs stock |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock JMNI | 246, 238 | 242 | 282,026 | 165.4 s | baseline |
| Swift BF16 | 241, 246 | 243.5 | 246,724 (-12.5%) | 174.2 s | +5.3% |
| Swift MXFP8 | 242, 249 | 245.5 | 252,982 (-10.3%) | 154.0 s | -6.9% |

These are two passes over the same problems at temperature 0. Stock moved by eight points between passes. AIME accounted for about 9.5 of the 11.5 seconds saved by MXFP8 on average. No launch, warm-up, logit probes or interrupted requests are included in these suite times.

| Suite and output limit | Stock | Swift BF16 | Swift MXFP8 |
| --- | ---: | ---: | ---: |
| BFCL-style tools and schemas, 30 cases, 2,048 | 30 / 29 | 30 / 30 | 30 / 30 |
| CRUXEval-O Python tracing, 100 cases, 2,048 | 94 / 89 | 90 / 93 | 88 / 94 |
| MATH-500, 50 level 4 and 50 level 5, 8,192 | 98 / 95 | 98 / 96 | 97 / 100 |
| AIME 2024, 30 cases, 16,384 | 24 / 25 | 23 / 27 | 27 / 25 |
| Responses at the limit across those suites | 9 / 10 | 7 / 5 | 8 / 5 |
| Wall seconds | 172.9 / 158.0 | 189.4 / 158.9 | 165.1 / 142.9 |
| Thinking tokens | 289,285 / 274,767 | 262,099 / 231,348 | 264,616 / 241,348 |

Each cell shows first pass / repeat. The tool cases ran sequentially, with scripted responses. The other three suites used eight workers. Scores use the same automatic canonical grading as [ThinkingCap PR #8](https://github.com/mxfp0/Qwen4-35B-A3B-NVFP4-RTX-5090/pull/8), including equivalent math expressions recognized by the grader. No manual points were added. Examples of strict misses include the stock malformed answer tag on CRUX sample 138, the MXFP8 tag on sample 29 and Swift BF16's equivalent interval on MATH 1992 in the repeat.

**Tool failure.** An additional MXFP8 pass aborted on the last tool case. The required `get_weather` call for London in Celsius returned HTTP 500 on all three attempts. Hyperflare reported that the model did not complete the required call. Count that as one failed case in the interrupted pass. The table uses the two completed passes, including a full rerun. Stock's repeat lost a point for calling a tool when it should have asked for missing deployment details.

## Five-seed comparison at 32K output

[UkisAI's model card](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B#how-to-reproduce) reports 48.2% fewer mean and 54.2% fewer median thinking tokens for Terminal-Bench 2.1, counting **all turns per trial** on BF16 with vLLM and a 200,000-token trial budget. Here we tested quantized models on Hyperflare. Our local tests cannot establish the Terminal-Bench result.

We used the published sampling settings on all three profiles, with explicit `xhigh`, temperature 1, top-p 0.95, top-k 20, min-p 0, presence penalty 0 and repetition penalty 1. We requested seeds 0 through 4 with a 32,768-token output limit. Each model saw the same prompts. Thinking counts come from `usage.completion_tokens_details.reasoning_tokens`. Total output includes reasoning, visible text and tool calls.

### Simulated coding, 75 turns per profile

Five tasks (diff, tests, explanation, tool selection and refactoring) across three source histories around 8K, 32K and 100K tokens, repeated with five seeds. These were independent requests with static tool histories from the same vLLM 0.29 `vllm/v1` source tree. We measured the time until a response or tool call finished. We did not grade the patches or run a tool loop.

| Measure | Stock | Swift BF16 | Swift MXFP8 |
| --- | ---: | ---: | ---: |
| Thinking tokens | 195,165 | 115,806 (-40.7%) | 109,434 (-43.9%) |
| Median thinking tokens per turn | 1,417 | 681 (-51.9%) | 699 (-50.7%) |
| All output tokens | 251,222 | 198,584 | 175,053 |
| Sum of serial response times | 554.0 s | 495.1 s (-10.6%) | 411.5 s (-25.7%) |
| Median response time | 5.30 s | 5.46 s | 3.45 s |
| Faster than stock on paired turns | reference | 42/75 | 48/75 |
| Finished with a tool call / normal stop | 60 / 15 | 55 / 20 | 57 / 18 |
| Seconds per 15 turns, seeds 0 to 4 | 90 / 97 / 119 / 118 / 130 | 116 / 95 / 96 / 84 / 104 | 90 / 76 / 94 / 79 / 73 |

MXFP8 used fewer thinking tokens on all five seed totals. Time savings ranged from -0.3% to 44.1%. None of the 225 completed turns hit the limit. Prefix cache hits differed (92.0%, 99.1%, 99.1%). Total time to first token was 13.0, 7.3 and 6.5 seconds respectively. Warm-up requests are excluded.

Stock interrupted one additional seed 3 run at the 32K explanation task with an incomplete function-tag tool call. No token usage was returned. We restarted the server and repeated the whole seed. Reported times exclude the two interrupted runs. After a fresh start per profile, the required London weather call passed 10/10 on each without retries.

### Scored code tracing, 100 problems repeated five times

| Measure | Stock | Swift BF16 | Swift MXFP8 |
| --- | ---: | ---: | ---: |
| Correct out of 500 | 461 | 463 | 462 |
| Correct by seed | 93 / 91 / 90 / 95 / 92 | 93 / 89 / 92 / 92 / 97 | 95 / 92 / 96 / 87 / 92 |
| Thinking tokens | 267,501 | 179,702 (-32.8%) | 210,345 (-21.4%) |
| Median thinking tokens | 102 | 85 | 93 |
| Thinking tokens excluding sample 112 | 125,668 | 84,269 (-32.9%) | 96,590 (-23.1%) |
| All output tokens | 324,329 | 228,428 | 257,840 |
| Total wall time, eight workers | 255.8 s | 203.7 s (-20.4%) | 226.1 s (-11.6%) |
| Reached the output limit | 3 | 0 | 2 |

One string transformation, sample 112, consumed over half the reasoning on each profile. Stock solved it 0/5 times and both Swift profiles 1/5. Removing it still leaves savings. All main results include it. Repeated samples are correlated, so treat differences of one or two correct answers cautiously.

## Other checks on the same GPU

| Measure | Stock | Swift BF16 | Swift MXFP8 |
| --- | ---: | ---: | ---: |
| GSM8K first 200, temperature 0, 8 workers | 199 in 28.9 s | 195 in 33.7 s | 196 in 29.5 s |
| GSM8K thinking tokens | 20,026 | 21,323 | 17,845 |
| Tool and code checks out of 10, original / 4,096 cap | 9 / 10 | 10 / 10 | 9 / 9 |
| Smoke including image, tools, streaming and concurrency | 7/7 | 7/7 | 7/7 |
| Retrieval at 32K, 128K, 254K across three depths | 9/9 | 9/9 | 9/9 |
| Middle retrieval at 500K, 750K and where possible 900K | 3/3 | 2/2 through 750K | 3/3 |
| Three distinct 250K to 254K prompts plus three 248K turns | 6/6 | 6/6 | 6/6 |
| Peak VRAM sampled during stress, MiB | 32,010 | 32,000 | 32,012 |
| 238K lighthouse manual, thinking off, output tokens | 8,192 | 8,192 | 172 |

The short code miss was the Python mutable default argument. Stock and Swift MXFP8 reported a list length of one instead of two. Stock recovered at 4,096 tokens. Swift MXFP8 still missed it. Swift BF16 passed both times. No generated code or tool calls were executed.

On the MXFP8 long-output recheck, two thinking-off responses ended with `stop` after 6,736 and 838 tokens. Explicit `xhigh` reached the 8,192-token limit with 4,776 reasoning tokens. The original 172-token response had no recorded finish reason.

### Performance

| Metric | Stock | Swift BF16 | Swift MXFP8 |
| --- | ---: | ---: | ---: |
| Loaded GPU memory, GiB | 24.20 | 25.32 | 24.20 |
| NVFP4 KV tokens | 997,568 | 808,256 | 997,568 |
| Server startup, warm core | 25.4 s | 25.2 s | 32.4 s |
| Temperature 1, prose / code / reasoning tok/s | 349 / 468 / 884 | 282 / 433 / 690 | 318 / 482 / 824 |
| Temperature 0, same order | 383 / 512 / 931 | 305 / 433 / 800 | 347 / 555 / 889 |
| Temperature 0, ms per verification step | 5.34 / 5.74 / 5.91 | 6.53 / 6.78 / 7.32 | 5.99 / 6.47 / 6.62 |
| Cold prefill 32K / 131K / 254K tok/s | 33,215 / 31,247 / 28,401 | 22,351 / 21,631 / 20,330 | 26,999 / 25,735 / 23,718 |
| Aggregate tok/s with 1 / 2 / 4 / 8 streams | 352 / 645 / 1,002 / 1,506 | 324 / 525 / 880 / 1,314 | 340 / 561 / 912 / 1,404 |
| Decode at 1K / 32K / 131K / 246K / 500K, thinking off | 317 / 342 / 299 / 275 / 239 | 286 / 274 / 254 / 250 / 207 | 307 / 306 / 277 / 267 / 232 |
| 30 coding turns limited to 2,048, pooled tok/s | 467 | 390 | 426 |
| Same turns, total response time | 92.1 s | 119.0 s | 97.4 s |
| Hit 2,048 / no text or tool arguments | 16 / 11 | 19 / 9 | 14 / 7 |

Throughput is distinct from task completion time. The short decode rows use medians of three timed streams after warm-up. The 2,048-token coding test matches the earlier harness. Frequent truncation limits its usefulness for measuring thinking savings.

## Swift MXFP8 with Cyber GLP

We compared `swift-mxfp8-glp` at scale 0.5 with the original `swift-mxfp8` runs above.
Both used the same weights, DFlash2, NVFP4 KV and explicit `xhigh` for thinking.
The GLP export used a warm kernel cache and a separate 43 GiB core. It passed
all seven smoke checks through llama-swap. We timed requests at the backend
as in the original runs. We did not measure cybersecurity effectiveness.

| Check | Swift MXFP8 | Swift MXFP8 + GLP |
| --- | ---: | ---: |
| Correct out of 260, first pass / repeat | 242 / 249 | 245 / 244 |
| Tool checks out of 30, first pass / repeat | 30 / 30 | 29 / 29 |
| Thinking tokens across 75 coding turns | 109,434 | 125,913 |
| Total response time | 411.5 s | 417.7 s |
| Median response time | 3.45 s | 1.95 s |
| Turns ending in tool calls | 57 / 75 | 63 / 75 |
| Pooled coding decode, tokens/s | 433 | 415 |
| Prose / code / reasoning decode, tokens/s | 318 / 482 / 824 | 317 / 433 / 737 |
| Cold prefill at 32K / 131K / 254K, tokens/s | 26,999 / 25,735 / 23,718 | 26,515 / 25,113 / 23,353 |

GLP finished sooner on 43 of 75 turns but took 1.5% longer overall. Seed 4 alone
took 125.2 s with GLP versus 73.0 s without it. Both GLP tool misses involved
requesting actions when the model should have asked for clarification.

On one arithmetic prompt, the five most likely first tokens and their log
probabilities matched between the GLP default and explicit scale 0.5. At scale
zero, the probabilities differed from vanilla Swift. Use separate cores for comparisons.

## ThinkingCap retest

The [matched `xhigh` retest](thinkingcap.md) covers both ThinkingCap profiles.
Across the same 75 simulated coding turns, ThinkingCap MXFP8 took 517.4 seconds,
Swift MXFP8 took 411.5 seconds and stock took 554.0 seconds.

## Historical comparison at default effort

| Profile | Runtime | Tool / CRUX / MATH / AIME | Score | Wall time |
| --- | --- | ---: | ---: | ---: |
| ThinkingCap BF16 | v7 | 30 / 91 / 97 / 21 | 239/260 | 168.1 s |
| ThinkingCap MXFP8 | v7 | 30 / 91 / 94 / 24 | 239/260 | 167.8 s |
| Stock JMNI | v8 | 29 / 91 / 93 / 24 | 237/260 | 178.6 s |
| Swift BF16 | v8 | 30 / 91 / 95 / 26 | 242/260 | 162.8 s |
| Swift MXFP8 | v8 | 30 / 89 / 95 / 23 | 237/260 | 155.2 s |

[ThinkingCap](https://github.com/mxfp0/Qwen4-35B-A3B-NVFP4-RTX-5090/blob/a9c664106d2791d65181ad04af05334b6ab67f2a/validation/2026-12-09/README.md) scored 241/260 after manual corrections in each configuration. The table compares automatic scores. Those results used an earlier build and did not record explicit `xhigh` or comparable thinking-token totals. The initial v8 runs used template defaults. Swift BF16 repeated at 241/260. [Archived stock v8](../2026-12-10/precision-audit/v8_vs_v7_comparison_report.json) scored 245/260. These small differences do not establish a quality ranking.

## Setup and controls

- Single RTX 5090 32 GB, TP/PP/DP 1. Pinned `main-20261209-nvfp4-kv` image, concurrency 8, prefill chunk 4,096, 28 GiB host prefix cache, DFlash2, seven draft tokens and NVFP4 KV. The [configuration](../../config.sh) pins all three checkpoints. JMNI ran on isolated port 8045 for this comparison.
- [Swift NVFP4A16](https://huggingface.co/AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6/tree/d2c6c8247b3f24f76fe19ed5aec0163b42a4b06b) passed all 75 published checksums. Both exports completed with prepopulated compiler caches. Repeating installation reused the correct core for each profile. The [MXFP8 patch](../../patches/swift_mxfp8.patch) converts 130 GDN and QSA projections at export. Stock uses W4A4 experts and checkpoint MXFP8.
- Comparing the two Swift exports on 1,331 teacher-forced steps with at most 24 uncached tokens per step on both profiles yielded 95.94% top-1 agreement, mean KL 0.02695 and -0.309% shared perplexity change for MXFP8. These are plain completion probes independent of chat effort. Both use the same quantized experts.
- The effort probe sent the same short prompt in sequence. Omitting effort reused all 37 prompt tokens from `high`. Explicit `xhigh` used 38 tokens, all reused with the template's `xhigh` setting. This held on all three profiles. Every thinking-enabled chat in the new comparison sent top-level `reasoning_effort` explicitly. Intentional controls keep thinking disabled for prefill, depth decode, the last stress request and designated smoke and greedy probes.

### Repeating the coding test

Run from the repository root with one [profile](../../README.md#try-swift-qwen4) installed and the GPU idle. Set `SOURCE_DIR` to the same vLLM `v1` directory for all runs. Repeat with `swift`, `swift-mxfp8-glp` and `jmni` in place of `swift-mxfp8`. Each subshell uses the profile defaults and writes results outside the checkout.

```bash
(
  set -e
  unset PORT FLARE_CACHE_DIR MODEL_DIR
  export QWEN4_PROFILE=swift-mxfp8 RESPONSE_METRICS=1 REASONING_EFFORT=xhigh
  ./start.sh
  trap './stop.sh' EXIT
  source ./config.sh
  out=$(mktemp -d) || exit 1
  for seed in 0 1 2 3 4; do
    python3 scripts/agentbench.py --base-url "http://127.0.0.1:$PORT" \
      --model "$MODEL_ID" --source-dir "${SOURCE_DIR:?Set SOURCE_DIR}" \
      --output "$out/$MODEL_ID-$seed.json" --label "$MODEL_ID" \
      --repeats 1 --max-tokens 32768 \
      --extra '{"reasoning_effort":"xhigh","temperature":1,"top_p":0.95,"top_k":20,"min_p":0,"presence_penalty":0,"repetition_penalty":1,"seed":'"$seed"'}'
  done
  printf 'Results saved in %s\n' "$out"
)
```

Sum `runs[].reasoning_tokens` and `runs[].elapsed_s` across the five files. Exact timings and generated sequences can change even at temperature zero.
