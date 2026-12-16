# Combining Swift and NVIDIA Qwen4 on one RTX 5090

**Use `nvidia-swift-calibrated-mxfp8` for speed.** On the original 260 tasks
the hybrid tied Swift BF16 at 243.5 correct on average, two points ahead of
NVIDIA. It finished in 145 seconds on average, 13% sooner than Swift and
24% sooner than NVIDIA. It missed two tool abstentions on both passes.
Keep JMNI as the default.

The [December 12 Swift MXFP8 results](../2026-12-12/README.md#explicit-xhigh-results)
remain higher at 245.5 on average and 249 on the best pass. The comparisons
below use fresh NVIDIA and Swift BF16 controls. The earlier Swift MXFP8
result is historical. Two runs on the same questions cannot establish a
reliable one or two point lead.

## Original output limits

Each cell gives the first run and its repeat. We screened two variants once
and repeated the parents and two most promising merges. Caps count responses
ending in `length`, even when the answer was already correct. Each run used
263 requests for 260 cases, including three extra tool turns.

| Profile | Tools /30 | CRUX /100 | MATH /100 | AIME /30 | Total /260 | Caps | Thinking tokens | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NVIDIA | 29 / 30 | 91 / 92 | 95 / 95 | 27 / 24 | 242 / 241 | 7 / 12 | 280,349 / 317,128 | 182.0 / 200.5 |
| Swift BF16 | 29 / 28 | 92 / 90 | 97 / 98 | 26 / 27 | 244 / 243 | 7 / 6 | 223,712 / 234,282 | 161.9 / 173.0 |
| NVIDIA + Swift BF16 | 30 / 30 | 91 / 91 | 97 / 95 | 27 / 25 | 245 / 241 | 5 / 8 | 269,732 / 246,419 | 175.9 / 160.2 |
| NVIDIA + Swift MXFP8 | 30 | 85 | 99 | 26 | 240 | 6 | 249,325 | 158.4 |
| Reverse MXFP8 | 30 | 94 | 94 | 23 | 241 | 14 | 335,865 | 197.9 |
| Calibrated MXFP8 | 28 / 28 | 91 / 92 | 98 / 100 | 27 / 23 | 244 / 243 | 5 / 6 | 208,426 / 251,982 | 135.8 / 153.9 |

The [profile table](../../README.md#combine-nvidia-and-swift) maps each swap
to its launch command. The first NVIDIA quality run overlapped some host
checksum work. On the second pass the calibrated merge also finished ahead
of both parents. It used 230,204 thinking tokens on average, close to Swift's
228,997 and 23% below NVIDIA's 298,739. Faster responses reflect both the
number of tokens generated and the speed of the server.

All six builds passed all seven smoke checks, including vision. All passed
the five strict tool cases and one non-strict control at `xhigh`. With
thinking off, Swift BF16 added prose on the control and one strict case
and scored 4/6. The other five builds scored 6/6.
The wider tool suite exposed a separate weakness. The calibrated hybrid
substituted a supported warehouse for an invalid one and queried a database
when deployment details were missing. Validate proposed calls before use.

## Reserving space for an answer

The [server's reasoning limit](https://github.com/NVIDIA/hyperflare-inference/blob/ef77afa6d5269b81b3f82ff317fa18504bedaaaa/helios/src/server/request.rs#L401-L425)
can force the transition to the final answer. We set `thinking_token_budget`
to seven eighths of each total limit, leaving 256, 1,024 or 2,048 tokens
for the answer. A probe confirmed the server reported exactly 32 reasoning
tokens with a budget of 32. We kept the original prompts, total limits
and grading. Treat these results as a separate serving configuration.

| Profile | Tools /30 | CRUX /100 | MATH /100 | AIME /30 | Total /260 | Caps | Thinking tokens | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NVIDIA | 30 / 30 | 95 / 91 | 100 / 99 | 27 / 28 | 252 / 248 | 0 / 1 | 300,368 / 287,850 | 196.5 / 192.2 |
| Swift BF16 | 27 / 30 | 93 / 88 | 100 / 97 | 27 / 26 | 247 / 241 | 0 / 0 | 277,074 / 246,328 | 191.7 / 175.4 |
| NVIDIA + Swift BF16 | 30 | 90 | 97 | 28 | 245 | 1 | 230,869 | 162.5 |
| Calibrated MXFP8 | 29 / 30 | 95 / 90 | 98 / 99 | 27 / 28 | 249 / 247 | 1 / 0 | 242,624 / 241,469 | 152.8 / 145.6 |

**NVIDIA led on score.** It averaged 250/260 in 194.4 seconds. The hybrid
averaged 248 in 149.2 seconds and Swift BF16 averaged 244 in 183.6 seconds.
The reserve reduced the hybrid's capped responses from 11 to one over
two runs, with 4.5 more correct answers per pass. It also improved NVIDIA
by 8.5 points. The hybrid still made an unnecessary database call in its
first run. On the second it answered all 30 tool cases correctly but
missed ten Python traces. The variation exceeds the two-point mean gap.
Comparing the same tasks on the first reserved pass, only the hybrid
solved five and only NVIDIA solved eight. The repeat split was five and
six. Against Swift BF16 the splits were six and four, then eleven and five.

## Separate public holdout

These are 50 different Python traces and 50 different MATH questions.
The [public grader](../../scripts/holdout.py) uses strict matching. For
a sensitivity check we also ran the main suite's math grader on the same
saved predictions, keeping the strict Python score. The latter accepts
more equivalent expressions, including some `\dfrac` and `\frac` variants.
Both methods can still reject correct answers with different units or
notation. For example, the hybrid returned `36` against `\$36`. No manual
overrides. Each setting ran once.

| Profile | Reserve | Python /50 | Strict math /50 | Strict total /100 | With main math grader /100 | Caps |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| NVIDIA | No | 47 | 33 | 80 | 91 | 2 |
| Swift BF16 | No | 49 | 30 | 79 | 90 | 2 |
| NVIDIA + Swift BF16 | No | 46 | 31 | 77 | 87 | 1 |
| Calibrated MXFP8 | No | 46 | 32 | 78 | 90 | 1 |
| NVIDIA | Yes | 47 | 32 | 79 | 92 | 0 |
| Swift BF16 | Yes | 49 | 32 | 81 | 94 | 0 |
| Calibrated MXFP8 | Yes | 46 | 32 | 78 | 90 | 0 |

The hybrid's holdout scores stayed flat even though it avoided one
truncation. The improvement on the 260 tasks did not carry over here.

## Tool guidance and gateway requests

We tried the following system instruction with the reserve enabled whenever
the request included tools.

> Use tools only when they directly serve the request. If required information is missing or a requested value is unsupported, ask for clarification before making any calls. Do not guess or silently substitute values.

The final case required a specific weather call. With the instruction,
all five runs failed there, once on Swift BF16 and twice each on NVIDIA
and the hybrid. All three attempts failed in each run. The final response
was HTTP 500 because the model did not complete the required call. Each
interruption counts as a failed case. The runner did not save partial
grades. We stopped the Swift trial after the first interruption.

For the gateway comparison we limited that instruction to automatic tool
selection. Forced calls and schema requests had no extra instruction.
Ordinary text requests used this system message.

> Check your result independently before answering. Preserve exact values, types, order, case and whitespace. Follow the requested output format exactly and keep the final answer concise.

The gateway test uses the same prompts, seven-eighths reasoning budget and
original output limits. The Swift MXFP8 gateway ID uses the shared GLP core
with steering explicitly set to zero. This differs from the standalone
December 12 export. We warm each profile before timing.

| Gateway profile | Tools /30 | CRUX /100 | MATH /100 | AIME /30 | Total /260 | Caps | Thinking tokens | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NVIDIA | 30 | 92 | 97 | 28 | 247 | 1 | 300,586 | 194.3 |
| Swift MXFP8 | 30 | 93 | 97 | 27 | 247 | 0 | 233,367 | 144.3 |
| Calibrated MXFP8 | 30 | 92 | 99 | 25 | 246 | 0 | 278,233 | 163.9 |

With these prompts the hybrid passed all five abstention cases, including
the two it previously missed. It missed five AIME problems. This one pass
gives no reason to enable the verification message by default.

We also tested the [example request](../../README.md#combine-nvidia-and-swift)
against llama-swap on port 8000. It switched from Swift MXFP8 to the
calibrated profile and returned 391 for 23 × 17. The hybrid passed 7/7
smoke checks and 6/6 tool checks each with thinking off and at `xhigh`.
These checks used the normal client prompts.

## Voting across saved answers

We also tested a more expensive strategy on the same saved responses.
We used the first reserved run for tools, avoiding repeated actions.
For each remaining task we took the most common extracted answer from
both reserved runs and both original runs, in that order. Ties went to
the earliest candidate. We used the Python representation of parsed
literals, exact extracted math text and integer AIME answers. We skipped
missing and invalid candidates and kept the first response if all were
invalid. Selection used predictions alone.

| Profile | Tools | CRUX | MATH | AIME | Total /260 | Included suite seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NVIDIA | 30 | 97 | 100 | 28 | 255 | 723.7 |
| Swift BF16 | 27 | 93 | 100 | 28 | 248 | 654.2 |
| Calibrated MXFP8 | 29 | 96 | 99 | 28 | 252 | 549.3 |

The hybrid gained four points over its reserved mean at about 3.7 times
the cost. Seconds sum the included suite timings, excluding vote counting.
These results use 953 requests per model. Keep them separate from a
single pass with 263 requests.

A cheaper retrospective variant repeated only text requests capped at 2,048 tokens without
tools or schemas. In this suite that selects all 100 Python traces. We
used the gateway response first, then both reserved responses without
the added prompt. Everything else used one gateway response. Across
463 requests the hybrid scored 96 on Python and 250 overall in 199.4
seconds of included suite time. NVIDIA scored 94 on Python and 249
overall in 233.7 seconds. These runs mix gateway and backend responses.
We did not validate this strategy on fresh tasks.

## What the merge changes

Both sources have 40 language layers and the same tokenizer. We compared the
BF16 bytes outside routed experts, vision and MTP. Only 130 of 891 common text
tensors differed. They cover 30 Gated DeltaNet layers (QKV, Z and output) and
10 QSA layers (Q, K, V and output). Together they occupy 2,558,525,440 bytes.
Swapping the other 761 tensors, including the router and shared experts,
would leave the model unchanged.

- [NVIDIA](https://huggingface.co/nvidia/Qwen4-35B-NVFP4/tree/8e5a3e908c39c939720386f56dccabdcc4da79d1)
  supplies calibrated NVFP4 weights and activations for routed experts.
  Token embeddings are BF16. The 20.5B n-gram embedding table is FP8.
- [Swift 4/6](https://huggingface.co/AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6/tree/d2c6c8247b3f24f76fe19ed5aec0163b42a4b06b)
  uses NVFP4 expert weights with 16-bit activations. [UkisAI](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B#training-approach)
  trained the routed blocks for shorter reasoning, so the attention swap
  alone might lose that benefit.

[The merger](../../scripts/merge_swift.py) replaces byte ranges in temporary
copies, then the exporter mounts those shards read-only over the base checkpoint.
The base supplies the tokenizer, embedding tables, output head, vision encoder,
expert routing and all untouched tensors. The draft stays fixed. MXFP8 runs
apply [the same conversion](../../patches/swift_mxfp8.patch) at export.

For the first attention swap we independently compared SHA-256 digests of
every tensor in NVIDIA shards 2 through 4 with the intended source. All 130
projections matched Swift and all 124,008 remaining tensors matched NVIDIA.
The headers also matched NVIDIA. Shard 1 was mounted unchanged.

## Test conditions

One 32 GB RTX 5090, TP1, [pinned stack](../../config.sh), December 13 server,
eight slots, 4,096-token prefill chunks, DFlash2 with seven draft tokens,
NVFP4 KV, vision on, RAM embedding table and a 32G host prefix budget.
No steering. Each core ran alone. We excluded export, startup and warm-up
from timings. Throughput used the local backend. All generated calls and
code were inspected as data.

The [December 12 protocol](../2026-12-12/README.md#methodology) uses
temperature zero, explicit `xhigh` when thinking, and the same fixed caps.

| Suite | Cases | Output limit | Workers |
| --- | ---: | ---: | ---: |
| Local BFCL-style tools and schemas | 30 | 2,048 | 1 |
| [CRUXEval-O](https://huggingface.co/datasets/cruxeval-org/cruxeval) | 100 | 2,048 | 8 |
| [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) levels 4 and 5 | 100 | 8,192 | 8 |
| [AIME 2024](https://huggingface.co/datasets/Maxwell-Jia/AIME_2024) | 30 | 16,384 | 8 |

CRUXEval uses the sorted first 100 indices after shuffling 0 through 199
with Python `random.Random(1337)`. For MATH, one `random.Random(42)` shuffles
level 4 then level 5, selecting the first 50 of each. We counted canonical
answers, including equivalent Python literals and simple symbolic math.
Truncations stay in the denominator. No manual points. The local grader,
30 scripted tool cases and precision corpus are external to this repository.

## Repeating the public checks

Run the following in Bash from the repository root on an idle GPU, one
profile at a time. [Install the selected profile](../../README.md#combine-nvidia-and-swift)
first. The temporary directory stores the datasets and client results.

```bash
(
  set -euo pipefail
  export QWEN4_PROFILE=nvidia-swift-calibrated-mxfp8 REASONING_EFFORT=xhigh RESPONSE_METRICS=1
  source ./config.sh
  out=$(mktemp -d)
  echo "$out"
  ./start.sh
  trap './stop.sh' EXIT
  base="http://127.0.0.1:$PORT"
  common=(--base-url "$base" --model "$MODEL_ID")
  python3 scripts/smoke.py "$base" "$MODEL_ID"
  status=0
  for effort in off xhigh; do
    python3 scripts/strict_tools.py "$base" "$MODEL_ID" --effort "$effort" || status=1
  done
  python3 scripts/bench.py decode "${common[@]}" --temperature 0 --runs 5 --output "$out/decode.json"
  python3 scripts/bench.py prefill "${common[@]}" --sizes 32768 131072 --output "$out/prefill.json"
  python3 scripts/holdout.py "${common[@]}" --data-dir "$out/data" --output "$out/holdout.json"
  python3 scripts/holdout.py "${common[@]}" --reserve-answer --data-dir "$out/data" --output "$out/reserved.json"
  exit "$status"
)
```

[The public holdout](../../scripts/holdout.py) uses CRUXEval indices 200 to
249 and positions 60 to 84 in each shuffled MATH level, all zero-based.
We checked the IDs for overlap with the 260 tasks. The holdout grades
Python literals by value and type, including nested elements. For math
it compares the final boxed expression after removing whitespace and
LaTeX sizing commands. Equivalent expressions can fail this stricter test.

## Transfer checks

We verified the original shard SHA-256 values against the cached download
metadata at the [pinned revisions](../../config.sh). In the reverse direction
all 130 donor projections and 1,119 unchanged tensors in the two Swift
shards matched their expected sources. The forward BF16 and MXFP8 builds
used byte-identical input shards.

The calibrated variant replaces 30,720 packed routed matrices and their
30,720 FP8 block scales on top of the forward swap. NVIDIA stores a global
multiplier where Swift stores its reciprocal. The maximum absolute error
of their product from one was 1.35 × 10⁻⁷ or less. All activation scales
were positive and finite. We retained NVIDIA's original activation scales
without recalibrating on Swift outputs. The independent check matched
61,570 transferred and 62,568 untouched tensors. The result is a local
experiment. Neither publisher evaluated this combination.

## Throughput on the first pass

Tokens per second, median (minimum to maximum). Each decode prompt used
one warm-up and five single-stream requests at temperature zero, capped
at 1,024 tokens. Prefill used thinking off and at most 32 cached tokens.
The 32K and 131K columns use three and two trials respectively. The
benchmarks ran in blocks as the cores became available. The small samples
and overlapping ranges limit speed claims, particularly for code.

| Profile | Prose | Code | Reasoning | Cold 32K | Cold 131K |
| --- | ---: | ---: | ---: | ---: | ---: |
| NVIDIA | 330 (330 to 347) | 492 (467 to 615) | 818 (776 to 878) | 26,599 (26,504 to 26,852) | 25,283 (25,244 to 25,322) |
| Swift BF16 | 299 (297 to 342) | 489 (405 to 522) | 695 (692 to 712) | 22,720 (22,528 to 22,723) | 21,548 (21,545 to 21,551) |
| NVIDIA + Swift BF16 | 302 (294 to 347) | 537 (378 to 579) | 809 (771 to 845) | 26,632 (26,475 to 26,829) | 25,319 (25,274 to 25,365) |
| NVIDIA + Swift MXFP8 | 363 (353 to 387) | 543 (408 to 798) | 906 (854 to 979) | 33,421 (33,364 to 33,599) | 31,220 (31,153 to 31,287) |
| Reverse MXFP8 | 335 (321 to 354) | 433 (398 to 486) | 785 (742 to 785) | 27,122 (27,068 to 27,314) | 25,660 (25,616 to 25,704) |
| Calibrated MXFP8 | 349 (339 to 357) | 537 (450 to 643) | 894 (865 to 903) | 33,326 (33,077 to 33,468) | 31,193 (31,093 to 31,293) |

We repeated cold prefill after restarting the three finalists. Combined
with the first pass, six trials per size gave these medians and ranges.

| Profile | Cold 32K | Cold 131K |
| --- | ---: | ---: |
| NVIDIA | 26,552 (25,976 to 26,852) | 25,471 (25,244 to 25,737) |
| Swift BF16 | 22,393 (21,899 to 22,723) | 21,571 (21,538 to 21,648) |
| Calibrated MXFP8 | 33,031 (32,521 to 33,468) | 31,161 (30,848 to 31,293) |

Every measured decode generated tokens and advanced the DFlash2 verification
counter. On the code prompt Swift BF16 took 7.45 ms per verification step
with 3.63 generated tokens per round. The calibrated core took 6.17 ms
with 3.31 tokens per round. Both step time and draft acceptance affect
throughput. The different completions make this a serving comparison.

The NVIDIA and forward BF16 runs loaded 25.31 GiB, Swift BF16 loaded
25.32 GiB, and all three MXFP8 merges loaded 24.20 GiB. Runtime allocations
were 808,256 KV tokens with BF16 and 990,272 with MXFP8. This pool is
shared across requests.

## Distribution checks against Swift BF16

The reference itself uses quantized experts. At concurrency one, we scored
1,350 teacher-forced positions, 450 each from code, math and prose.
Only positions with at most 24 uncached tokens in both runs enter this table.
KL and Jensen-Shannon divergence use the returned top 20 and residual mass.
The perplexity delta uses only targets present in both top-20 lists.
These are estimates on overlapping subsets. A lower value indicates closer
predictions, without establishing better task performance.

| Compared with Swift BF16 | Positions | Shared targets | Top-1 match | Mean KL | Mean JS | PPL change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NVIDIA | 1,327 | 1,259 | 92.39% | 0.06462 | 0.01345 | +1.880% |
| NVIDIA + Swift BF16 | 1,320 | 1,249 | 92.35% | 0.06269 | 0.01304 | +1.094% |
| NVIDIA + Swift MXFP8 | 1,320 | 1,252 | 92.05% | 0.06950 | 0.01460 | +1.240% |
| Reverse MXFP8 | 1,325 | 1,259 | 94.64% | 0.03209 | 0.00724 | +1.351% |
| Calibrated MXFP8 | 1,322 | 1,254 | 92.28% | 0.06046 | 0.01181 | +0.714% |

All five comparisons diverged on all 28 free-running greedy prompts.
For the calibrated merge the median shared prefix was 10 tokens with
thinking off and 22 with thinking on. These measurements do not support
byte-for-byte output compatibility.

## Coding turns and long context

The [coding probe](../../scripts/agentbench.py) timed 15 independent
responses per model, five tasks at each of roughly 8K, 32K and 100K prompt
tokens. It used the local vLLM 0.29 `vllm/v1` source tree, one worker,
`xhigh`, seed 0, temperature 1, top-p 0.95, top-k 20, min-p 0, no presence
penalty, repetition penalty 1 and a 32,768-token output limit. The prefix
was warmed per context. The timing ends at a final answer or tool request.

| Profile | Total seconds | Thinking tokens | Pooled decode, tokens/s | Tool requests ending a turn | Capped | Prompt tokens reused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NVIDIA | 195.40 | 60,061 | 449 | 9 | 0 | 98.9% |
| Swift BF16 | 117.71 | 28,344 | 398 | 11 | 0 | 98.7% |
| NVIDIA + Swift BF16 | 126.43 | 44,232 | 484 | 12 | 1 | 94.1% |
| Calibrated MXFP8 | 47.22 | 13,683 | 518 | 12 | 0 | 89.4% |

The calibrated merge finished sooner on 14 of 15 turns against NVIDIA
and 10 of 15 against Swift. On the 12 pairs with the same finish reason
as Swift, total time was 41.0 vs 89.4 seconds. The merge produced less
reasoning and often stopped to request a tool. This single seed measures
response latency. It does not measure whether a patch works, how many
turns the agent needs or time to complete a task.

On the calibrated merge, retrieval found the requested value in all
nine cases at target sizes of 32K, 131K and 254K and depths of 10%, 50%
and 90%. One concurrent prose sweep reached 385, 975 and 1,490 aggregate
tokens/s at 1, 4 and 8 streams.

Insert these commands before `exit "$status"` in the public checks above.
`VLLM_SRC` points to the `vllm/v1` directory in the installed package.

```bash
python3 scripts/agentbench.py "${common[@]}" --source-dir "$VLLM_SRC" \
  --max-tokens 32768 --repeats 1 --output "$out/agent.json" \
  --extra '{"reasoning_effort":"xhigh","temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0.0,"presence_penalty":0.0,"repetition_penalty":1.0,"seed":0}'
python3 scripts/bench.py needle "${common[@]}" --sizes 32768 131072 253952 --depths 0.1 0.5 0.9 --output "$out/needle.json"
python3 scripts/bench.py concurrency "${common[@]}" --streams 1 4 8 --output "$out/concurrency.json"
```
