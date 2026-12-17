# Wider calibration on the RTX 5090

**Keep the installed profiles unchanged.** Increasing the calibration
set improved expert coverage and reduced attention rounding error on
independent inputs. It did not improve GPQA accuracy or coding time
over the pilot. On the [larger precision check](#expanded-precision-results)
the pilot had the lowest estimated perplexity of the three hybrids.
The size of the difference depends on which targets are measurable.

## GPQA Diamond

All 198 questions ran once per seed on one RTX 5090. Both exports
used the [same guided request](recalibration.md#run-the-two-screening-benchmarks)
with eight workers, temperature 1, top-p 0.95, top-k 20, explicit
`xhigh`, 12,288 requested reasoning tokens and 100,000 total output
tokens. The dataset, option order, system message and sampling settings
matched. These are local development results on two seeds with the
same questions. The published evaluation used a different stack.

| Export | Seed 1 | Seed 0 | Combined | Mean output | Median output |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8K pilot | 168/198 | 169/198 | 337/396 (85.10%) | 3,481.4 | 1,138 |
| Wider fit | 165/198 | 171/198 | 336/396 (84.85%) | 3,394.1 | 1,069.5 |
| Target | | | ≥344/396 (≥86.70%) | ≤5,902 | ≈1,025 or less |

The wider fit gained 21 answers and lost 22. Its mean output fell
2.51% relative to the pilot. Seed 1 averaged 3,369.1 and seed 0
averaged 3,419.1 tokens. No request failed or hit its total output
limit. One answer with no recognized option counted as incorrect.
Both builds cleared the mean token requirement. Neither cleared
accuracy or the approximate [median target](recalibration.md#score-and-token-targets).
Because the wider fit missed GPQA, we stopped before repeating IFBench.
The pilot's IFBench scores do not transfer to this build.

## Why the original perplexity result needed checking

The [earlier estimate](recalibration.md#coding-turns-and-precision)
put the pilot 1.94% above Swift and the original hybrid 0.64% above
Swift on the same 1,241 targets. Relative to the original hybrid,
the pilot increased estimated perplexity by 1.29%, or 0.0129 nats per
token in mean negative log likelihood. A passage-level bootstrap
gave a range of −1.52% to +4.26%. Nine short passages leave considerable
uncertainty. The increase was concentrated in prose. Math improved.
These percentages do not translate directly into accuracy points.

Adding the wider fit to the original comparison reduced the common
sample to 1,238 targets. The reference uses Swift BF16 attention with
NVFP4 expert weights and 16-bit expert activations. These are estimates
on shared high-probability targets. They exclude every target outside
any model's top 20.

| Original nine passages | Top match on 1,315 positions | Est. perplexity vs Swift | Code | Math | Prose |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original hybrid | 92.32% | +0.76% | +1.87% | +4.04% | −3.98% |
| 8K pilot | 93.00% | +1.82% | +1.85% | +1.10% | +2.62% |
| Wider fit | 91.56% | +1.39% | +3.52% | +0.01% | +0.64% |

The wider fit improved math and prose on this small sample but lost
ground on code and top predictions. All 28 free-running responses
diverged from Swift. The server clamps requested temperature zero
to the export's lower bound of 0.7. Exact agreement is sensitive to
sampling.

## Expanded precision results

We fixed the [60 passages](#expanded-precision-check) before fitting.
The planned comparison matched the original hybrid, wider fit and
Swift. On 7,091 common targets, excess perplexity vs Swift was +1.12%
for the original hybrid and **+1.58% for the wider fit**. The wider
fit missed the 1.5% screen. Agreement on 7,463 top predictions was
91.79% and 92.28%, respectively. The wider fit's estimated perplexity
relative to the original hybrid rose 0.45%, with a 95% passage bootstrap
range from −0.62% to +1.52%.

We then rebuilt the 8K pilot from its saved 129 projections and 604
scales, verified the original correction hash and checked all overlay
tensors. The table uses the **same 7,048 targets** across all four models,
including Swift. The input corpus contained 7,680 scored positions.

| Hybrid | Top match on 7,434 positions | Est. perplexity vs Swift | Code (2,406) | Math (2,448) | Prose (2,194) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original hybrid | 91.79% | +1.18% | +3.26% | −0.23% | +0.50% |
| 8K pilot | 92.22% | +0.42% | +2.81% | −1.12% | −0.43% |
| Wider fit | 92.29% | +1.65% | +4.36% | −0.12% | +0.71% |

On these common targets the wider fit increased estimated perplexity
by **1.22% vs the pilot**, with a 95% passage bootstrap range of +0.13%
to +2.36%. Top predictions matched slightly more often. A model can
pick the same most likely token while assigning less probability to
the observed text.

Two sensitivity checks show why this is insufficient to claim a
general regression or a win.

- Requiring only Swift and the two fits to expose the target added
  22 positions. On 7,070 targets, the wider fit was +1.00% vs the
  pilot (−0.11% to +2.16%).
- Removing five math passages seen in a previous public check left
  6,437 targets common to all four models. The wider fit was +1.03%
  vs the pilot (−0.12% to +2.26%). On the original three-model
  comparison without the pilot it was +1.75% vs Swift on 6,475 targets.

The top-20 restriction selects easier tokens and can change the
estimate when only a few positions change. A stronger follow-up would
score every target directly from the full logits and isolate the
effects of changing expert scales and attention rounding.

## Local accuracy and throughput

We used the [original local settings](README.md#reserving-space-for-an-answer)
with the seven-eighths reasoning reserve and no extra system message.
One pass per build gives weak evidence about task quality.

| Local checks | Tools /30 | Python /100 | MATH /100 | AIME /30 | Total /260 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original hybrid, fresh control | 30 | 93 | 98 | 26 | 247 |
| 8K pilot | 30 | 91 | 100 | 27 | 248 |
| Wider fit | 30 | 94 | 98 | 27 | 249 |

The wider fit had no truncations. The Python score counts one response
that omitted the required string quotes as a miss, consistent with the
original literal-value grader. All seven smoke checks passed.

| Tokens per second | Original hybrid | 8K pilot | Wider fit, median (min to max) |
| --- | ---: | ---: | ---: |
| Single-stream prose | 349 | 349 | 379 (365 to 409) |
| Single-stream code | 537 | 562 | 542 (484 to 759) |
| Single-stream reasoning | 894 | 928 | 887 (811 to 917) |
| Cold 32K prefill | 33,031 | 33,614 | 33,171 (33,002 to 33,297) |
| Cold 131K prefill | 31,161 | 31,223 | 31,236 (31,196 to 31,346) |

We used the [standard speed prompts](recalibration.md#throughput-of-the-corrected-build)
on the same RTX 5090. Five timed decode runs per prompt, six prefill
runs per size and no more than 13 reused prefill tokens. All 27 calls
succeeded. The server counters matched the generated counts and
speculative verification advanced on decode. All ten prose and code
requests spent their entire 1,024-token allowance on reasoning.
These tests measure generation speed. The runs were not interleaved.
The wider fit loaded 24.20 GiB with 990,272 shared KV tokens.

On the [15-turn coding probe](README.md#coding-turns-and-long-context),
the wider fit used 24,680 reasoning tokens and 84.82 seconds at 469
pooled decode tokens/s. Ten responses ended in tool calls and five in
final answers. None hit the 32,768 cap. The pilot used 28,562 and
84.86 seconds at 561 tokens/s. Despite 99.9% prompt reuse on the wider
fit and 95.4% on the pilot, both took much longer than the original
hybrid's 47.22 seconds. This is one seed with no extra guidance or
12,288-token reasoning limit. The probe never executes generated code.

## What changed

The earlier [8,192-token pilot](recalibration.md) calibrated on eight
project files. The larger run used **131,072 training tokens** plus
16,384 each for selection and checking. Calibration uses Swift BF16
attention and 16-bit expert activations with quantized expert weights.
The candidate serves MXFP8 attention with NVFP4 routed experts and
activations. The scaling rule, rounding algorithm and inference settings
stayed fixed. This tests the combination of changing volume, mix and
data splits. It cannot isolate volume by itself.

Each split contains the same number of 2,048-token sequences from
each of eight sources. These are English and multilingual books from
Project Gutenberg, Go code, Git documentation, OpenStax calculus and
chemistry, OpenAssistant conversations and Hermes tool-use examples.
Training, selection and checking used 107, 16 and 14 distinct documents,
respectively. No document ID or full-text hash crossed splits. Tool
instruction templates can repeat. The sequences cover short contexts.
This run only tests text.

| Training coverage | Pilot | Wider |
| --- | ---: | ---: |
| Expert assignments across 40 layers | 2,621,440 | 41,943,040 |
| Unseen layer/expert pairs out of 10,240 | 233 | 4 |
| Pairs with fewer than 32 observations | 2,433 | 42 |
| Pairs with fewer than 128 observations | 5,589 | 182 |
| Attention rows per projection used for fitting | 4,096 | 32,768 |

The four remaining unseen pairs include one that appeared in the pilot.
The expert scales used only training peaks and routing counts. We
sampled 32,768 training positions uniformly for attention corrections.
Each projection kept its correction only if summed squared output
error fell on the 4,096 selection rows. A different 4,096 rows from
the check split measured projection error after that choice.

### Held-out numerical checks

We evaluated the saved pilot corrections and the wider corrections on
**the same check inputs**. For each attention matrix, compute the
output error from simulated MXFP8 packing relative to the Swift BF16
matrix. Sum its squares over all output features, 4,096 positions
and 130 matrices. For the down projections, count layer/expert pairs
whose peak over 16,384 check tokens exceeds `input_scale × 448 × 6`.
Use a relative tolerance of one part per million for FP32 roundoff.

| Weight and scale choice | Summed squared error | Reduction from ordinary packing | Pairs over range |
| --- | ---: | ---: | ---: |
| Ordinary MXFP8, inherited scales | 688,109 | | 13 |
| Pilot corrections | 570,829 | 17.04% | 10 |
| Wider corrections | 335,072 | 51.31% | 1 |

The wider fit reduced error by **41.30% relative to the pilot**.
The pilot's previously reported 41.85% reduction used another dataset
and compared it with ordinary packing. Its gain was smaller on the
more diverse check set. One peak still exceeded the wider range by
12.7%. We left it unchanged to keep the check split independent.

The fit retained all 130 attention corrections and changed 776 of
10,240 down-projection input scales, increasing 15 and reducing 761.
We checked all 124,138 tensors across three overlay shards against
the sources, saved corrections and independently reapplied scale rule
before export. The end-to-end checks above
test the resulting model.

## Reproduce the wider calibration

Use the [experiment snapshot](https://github.com/mxfp0/Qwen4-35B-A3B-NVFP4-RTX-5090/tree/611296f31945ae4a86512e9a464fc3b042cc5568)
for the commands below. The temporary research scripts and calibration
export path are archived there. The current serving profiles use the
standard merger.

Use Bash with the [same installed checkpoints and pinned image](recalibration.md#rebuild-the-candidate).
Set `GPU_UUID` to an idle RTX 5090 and `CALIBRATION_PYTHON` to an interpreter
with CUDA PyTorch, NumPy, safetensors and tokenizers. Allow about 27 GiB
for the activation samples plus 25 GiB for a temporary merge and space
for export staging. We reused one read-only merge across the three
collections and used a separate fresh merge for fitting. The commands
below rebuild the same merge for each collection.

The [builder](https://github.com/mxfp0/Qwen4-35B-A3B-NVFP4-RTX-5090/blob/611296f31945ae4a86512e9a464fc3b042cc5568/scripts/swift_corpus.py) records source URLs, checksums
and document IDs in the manifest. The book URLs can change. Preserve
the source cache and verify the resulting token arrays before comparing
two runs. Keep source text, weights, activations and raw runs local.

```bash
set -euo pipefail
: "${GPU_UUID:?Set GPU_UUID}" "${CALIBRATION_PYTHON:?Set CALIBRATION_PYTHON}"
export GPU_UUID CALIBRATION_PYTHON
export QWEN4_PROFILE=nvidia-swift-calibrated-mxfp8 PORT=18527
export FLARE_CACHE_DIR="$(mktemp -d "$HOME/.cache/flare-wide.XXXXXXXX")"
source ./config.sh
work="$(mktemp -d "${TMPDIR:-/tmp}/swift-wide.XXXXXXXX")"
export SWIFT_CALIBRATION_DIR="$work/samples"
"$CALIBRATION_PYTHON" scripts/swift_corpus.py \
  --tokenizer "$NVIDIA_DIR/tokenizer-compat/tokenizer.json" \
  --cache "$work/cache" --out "$work/data"
(
  cd "$work/data"
  sha256sum -c - <<'HASHES'
641b6f40bdc1103663f0d5d8f4c0d1e1ecf949d1f600141a48b9fe6dd13f69bf  train.json
adfb744da93092f2bca2bbb4d31e4e81bc97284f0087ab4fcfdb8e75e2113833  selection.json
cecbd1b38fdf65147405db3f26d58676209610ab212070c4fcafccf5502a9ae7  check.json
HASHES
)
for split in train selection check; do
  rows=4096
  if [[ "$split" == train ]]; then rows=32768; fi
  bash scripts/collect_swift.sh "$work/data/$split.json" \
    "$SWIFT_CALIBRATION_DIR/$split" "$rows"
done
./export.sh
```

### Expanded precision check

The new corpus comprises 20 passages per domain, each with a 64-token
prefix and 128 scored positions. We excluded all MATH cases in the
local 100-question suite. Five rows (11, 24, 43, 69 and 82) also
appeared in an earlier, separate 50-question public check. They were
never used for calibration. No 32-token subsequence in the scored
passages or their prefixes occurred in the calibration splits or the
original nine precision passages.

Use the same NVIDIA compatibility tokenizer with special tokens
disabled, decoding each ID separately with `skip_special_tokens=False`.
Take the first 192 tokens after the following offsets, counted in
Unicode characters. The MATH offsets are zero-based **row indices**.

- Ubuntu `libpython3.12-stdlib` version `3.12.3-1ubuntu0.18`,
  offset 1,600 in each of the following files under `/usr/lib/python3.12`
  `csv ipaddress zipapp bisect asyncio/locks configparser colorsys calendar copy dataclasses difflib filecmp fractions functools html/parser pickle random textwrap statistics traceback`
  with the `.py` suffix.
- [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)
  test rows `1 7 9 11 24 25 33 41 43 47 50 52 62 68 69 82 88 89 96 100`.
  Format as `Problem: {problem}\n\nSolution:\n{solution}\n`.
- [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext)
  test split. Join the nonblank text fields from the first 300 rows
  with newline characters. Use offsets 15,000 through 72,000 in steps of 3,000.

The SHA-256 of the UTF-8 encoded Python `json.dumps` array of records
is `c33074b460f9045bdd267568113244383833fe890e0fe71b164a6f0bfe93c56d`.
The ordered keys are `id, domain, token_ids, token_strs, warmup, n_score`.
Use domains `code`, `math` and `prose` and IDs formed by joining domain
and file stem (including subdirectory), row index or offset with an underscore.

For each model, warm up with a 63-token prefix. Submit each exact prefix
of length 64 through 191 sequentially to `/v1/completions` with integer
IDs, one generated token, requested temperature zero and 20 logprobs.
Keep only positions with at most 24 uncached input tokens and nonempty
predictions on every model. Exclude ambiguous replacement characters
in target or top strings. Score top agreement by comparing the highest
logprob strings. For the perplexity estimate, also require the target
in every top-20 list. Compute `100 × (exp(mean(logp_ref − logp_model)) − 1)`.
Resample entire passages with replacement using Python `random.Random(1216)`,
10,000 draws of 60 passages. Pool all retained target positions within each
draw and report the 2.5th and 97.5th percentiles. This measures sensitivity
to the passage mix. It does not account for omitted targets or hardware noise.
