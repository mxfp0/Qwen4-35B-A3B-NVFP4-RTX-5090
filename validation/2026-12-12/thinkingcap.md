# ThinkingCap retest with explicit `xhigh`

**Swift MXFP8 finished the 75 simulated coding turns fastest.** It took 411.5 seconds, compared with 517.4 for ThinkingCap MXFP8 and 554.0 for stock. ThinkingCap finished the separate Python tracing benchmark faster, with more formatting failures. The two MXFP8 profiles finished the 260-task suite within one second of each other on average.

This retests the [ThinkingCap checkpoint from PR #8](https://huggingface.co/bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4/tree/0a6ccbe978b122d85a55140a711390b56fd5b735) against the [same-day stock and Swift runs](README.md). Every thinking-enabled evaluation request specified `reasoning_effort: xhigh`. Percentages compare with stock. BF16 and MXFP8 refer to the main attention projections. Both fine-tunes use NVFP4 W4A16 experts.

## Coding turns

| Profile | Thinking tokens | Median thinking | Output tokens | Wall time | Faster than stock | Tool-call turns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| JMNI | 195,165 | 1,417 | 251,222 | 554.0 s | reference | 60 |
| Swift BF16 | 115,806 (-40.7%) | 681 | 198,584 | 495.1 s (-10.6%) | 42/75 | 55 |
| ThinkingCap BF16 | 157,636 (-19.2%) | 1,040 | 252,077 | 637.4 s (+15.1%) | 35/75 | 53 |
| Swift MXFP8 | 109,434 (-43.9%) | 699 | 175,053 | 411.5 s (-25.7%) | 48/75 | 57 |
| ThinkingCap MXFP8 | 153,223 (-21.5%) | 1,069 | 220,301 | 517.4 s (-6.6%) | 36/75 | 60 |

We used five tasks, three static source histories around 8K, 32K and 100K tokens and five seeds. These were serial, independent turns. Wall time includes first-token latency. Stock reused 92.0% of prompt tokens. Both ThinkingCap profiles reused 99.1%. Total time to first token was 13.0 seconds for stock, 7.0 for ThinkingCap BF16 and 6.4 for ThinkingCap MXFP8. The tool column counts turns ending in a tool call. No completed turn hit the 32,768-token cap. We measured response speed without executing tools or grading proposed code. Stock had one interrupted run and repeated that seed.

ThinkingCap MXFP8 used fewer thinking tokens than stock across all five seed totals but was quicker on just 36 of 75 individual turns. ThinkingCap BF16 used fewer thinking tokens overall yet generated slightly more total output than stock.

## Scored Python tracing

| Profile | Correct / 500 | Thinking tokens | Wall time | Tag misses | Including tag fixes | Cutoffs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| JMNI | 461 | 267,501 | 255.8 s | 5 | 466 | 3 |
| Swift BF16 | 463 | 179,702 (-32.8%) | 203.7 s | 4 | 467 | 0 |
| ThinkingCap BF16 | 446 | 127,605 (-52.3%) | 147.5 s | 15 | 461 | 0 |
| Swift MXFP8 | 462 | 210,345 (-21.4%) | 226.1 s | 2 | 464 | 2 |
| ThinkingCap MXFP8 | 447 | 160,042 (-40.2%) | 175.3 s | 13 | 460 | 0 |

Each profile traced the same 100 Python snippets at five seeds, with eight workers. Both this and the coding test used temperature 1, top-p 0.95, top-k 20, min-p 0, presence penalty 0 and repetition penalty 1. We kept the original automatic scores.

The tag check counts only strict misses with an intact `[ANSWER]` opening, the exact expected literal, and a malformed closing tag such as `[/_ANSWER]` or `[／ANSWER]`. It applies the same rule to every profile. Allowing just these fixes narrows the MXFP8 gap from 15 answers to four. A strict tool or parser would still reject the malformed output.

## Quality and tools

| Profile | Two scores / 260 | Mean | Mean thinking tokens | Mean wall time | GSM8K / 200 | Tool and code / 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| JMNI | 246 / 238 | 242 | 282,026 | 165.4 s | 199 | 9 / 10 |
| Swift BF16 | 241 / 246 | 243.5 | 246,723.5 | 174.2 s | 195 | 10 / 10 |
| ThinkingCap BF16 | 242 / 244 | 243 | 228,863 | 158.9 s | 197 | 10 / 10 |
| Swift MXFP8 | 242 / 249 | 245.5 | 252,982 | 154.0 s | 196 | 9 / 9 |
| ThinkingCap MXFP8 | 241 / 237 | 239 | 233,314.5 | 153.1 s | 196 | 10 / 10 |

The two passes used temperature 0 on the same 30 tool and schema cases, 100 CRUXEval-O snippets, 100 hard MATH-500 problems and 30 AIME 2024 problems. The tool and code column shows the original suite and a rerun with a 4,096-token cap. Each ThinkingCap profile passed 10/10 separate forced calls. Three of the four ThinkingCap passes lost a tool point for calling a tool with missing deployment details.

The [original ThinkingCap evaluation](https://github.com/mxfp0/Qwen4-35B-A3B-NVFP4-RTX-5090/pull/8) reported 239/260 on both profiles before manual corrections. This retest used Hyperflare v8 and explicit `xhigh`. The older run used v7, so we cannot attribute score changes to effort alone. Stock varied by eight points between passes.

## Validation details

- Same RTX 5090, concurrency 8, 4,096-token prefill chunks, NVFP4 KV and DFlash2 as [Swift](README.md#setup-and-controls). We verified the 32 files against the pinned revision and all 95,849 tensors against the index. We added the missing `metadata.total_size` to a temporary index using the sum of tensor bytes across five shards, 45,703,447,034 bytes. The two profiles used the original projections and the same [MXFP8 conversion](../../patches/swift_mxfp8.patch) as Swift.
- Both profiles confirmed that an omitted effort reused all 37 prompt tokens from `high`. Explicit `xhigh` produced 38 tokens matching template-level `xhigh`. The original thinking-off controls remained disabled.
- BF16 attention passed 11/11 retrieval checks through 750K. MXFP8 passed 12/12 through 900K. Both passed seven smoke checks and six scored long-context stress checks. The unscored 238K writing test with thinking off returned only 24 and 325 tokens respectively with an 8,192-token limit. The harness did not record the finish reason.
- A paired logit comparison across 1,326 teacher-forced steps with at most 24 uncached tokens on both profiles showed 95.55% top-1 agreement, mean KL 0.0280 and a -0.78% shared perplexity change for MXFP8. These plain completion probes are independent of chat effort.
- We used the [same data selection and grading](README.md#methodology) as Swift and stock. The retest used temporary exports and left the serving configuration unchanged.
