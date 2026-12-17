# Swift recalibration on one RTX 5090

The candidate uses **MXFP8 attention projections and NVFP4 routed experts
with NVFP4 activations**. BF16 attention and W4A16 experts provide a
reference signal during calibration only. This is a separate research
export under the existing calibrated MXFP8 model ID. Use a distinct cache
and results directory per build.

## Score and token targets

Both guided IFBench runs cleared 52.58% under both scoring rules
and used fewer than 6,185 tokens on average. Across 600 responses,
strict accuracy was **55.33%** and loose accuracy was **60.50%**.
Output averaged **4,420 tokens**, 53.33% below Swift's published base.
Median output was 2,673.5 tokens. The base median is unavailable.

GPQA with the same guidance scored **337/396 (85.10%)** across
the two seeds. The threshold is 344 correct. Output averaged **3,481
tokens** against a 5,902 ceiling. The median was 1,138.0, compared
with an approximate ceiling of 1,025 inferred from Swift's rounded
median reduction and reported median output.

![Scores and mean output compared with NVIDIA and Swift targets](recalibration.png)

[Running averages by seed](guided-progress.png) show how the scores
and token counts changed as longer answers arrived. Both charts
include reasoning and visible output in completion tokens.

| Benchmark | Seed | Reasoning limit | Accuracy | Mean tokens | Median | Swift savings retained¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **GPQA Diamond target** | | | **≥86.70%** | **≤5,902** | | **≥90%** |
| GPQA Diamond | 0 | None | 169/198 (85.35%) | 5,071.8 | 929.0 | 131.5% |
| GPQA Diamond | 1 | 24,576 | 176/198 (88.89%) | 4,314.7 | 1,041.0 | 169.4% |
| GPQA Diamond | 0 | 24,576 | 162/198 (81.82%) | 4,728.5 | 1,186.5 | 148.7% |
| GPQA Diamond + guidance | 1 | 12,288 | 168/198 (84.85%) | 3,450.9 | 1,161.0 | 212.6% |
| GPQA Diamond + guidance | 0 | 12,288 | 169/198 (85.35%) | 3,512.0 | 1,088.0 | 209.5% |
| **IFBench target** | | | **≥52.58%** | **≤6,185** | | **≥90%** |
| IFBench | 0 | None | 46.00% strict / 54.67% loose | 6,856.1 | 3,183.5 | 71.6% |
| IFBench | 1 | 12,288 | 41.00% strict / 50.33% loose | 4,964.0 | 3,051.5 | 123.5% |
| IFBench + guidance | 1 | 12,288 | 56.33% strict / 61.67% loose | 4,398.4 | 2,543.5 | 138.9% |
| IFBench + guidance | 0 | 12,288 | 54.33% strict / 59.33% loose | 4,441.6 | 2,916.5 | 137.8% |

¹ Share of Swift's published mean saving, using (base − local) / (base − Swift). GPQA uses 7,702 and 5,702 tokens. IFBench uses 9,470 and 5,820. Values over 100% mean the local run used fewer tokens than Swift. Median savings need the base medians.

The guidance rows add the same 42-token system message on every
request. The full text appears in the commands below. These rows test
a serving configuration with the corrected weights. They cannot isolate
the contribution of the weights alone. AllenAI's standalone scorer
agreed on all 1,200 IFBench responses in both modes. One guided IFBench
response reported 12,289 reasoning tokens against a request for 12,288.
All token statistics use reported usage.

One GPQA response with no reasoning limit hit the total cap and counted
as a miss. The unguided 24,576-budget repeat resumed after 105 saved
responses. Counts exclude interrupted work. No completed run had a
request error. Other benchmarks and five-seed parity remain unverified.

## What changed

We started from the calibrated MXFP8 hybrid at `12055a4`. Its source
overlay already combines Swift attention and expert weights with NVIDIA
input scales. We adjusted 604 of the 10,240 down-projection input scales.
The 20,480 gate and up scales stayed unchanged. We corrected 129 of 130
attention matrices before the stock MXFP8 loader packed them. Layer 35's
value projection retained the original Swift weights. We checked all
124,138 tensors in the three overlay shards against the intended sources
and saved corrections before discarding the temporary files.

The [experiment log](../../EXPERIMENTS.md#mxfp8-recalibration-and-error-correction-december-16)
records the numerical checks, failed scale search and targets. These
checks measure rounding and clipping on sampled activations. Only the
end-to-end evaluations measure accuracy and token use.

## Throughput of the corrected build

We rebuilt the research export on the same 32 GB RTX 5090. It passed
7/7 smoke tests, loaded 24.20 GiB and allocated 990,272 shared KV
tokens. The installed hybrid is a distinct, earlier build. Its
[original speed measurements](README.md#throughput-on-the-first-pass)
serve as historical context. These runs were not interleaved.

| C1 decode, tokens/s | Earlier hybrid | Corrected, standard | Corrected, guided |
| --- | ---: | ---: | ---: |
| Prose | 349 | 349 (335–353) | 363 (358–373) |
| Code | 537 | 562 (464–579) | 539 (534–585) |
| Reasoning | 894 | 928 (819–969) | 894 (833–938) |

Each number is a median of five single-stream requests after one
warm-up per prompt. Parentheses give the range. All 30 timed requests
generated tokens, with matching server counts and advancing DFlash2
verification counters. Standard median client decode time per
verification round was 5.83, 6.16 and 6.18 ms respectively. Tokens per
round were 2.02, 3.46 and 5.76. The prompt affects how many draft
tokens the model accepts. The ranges overlap the earlier results.

- Standard used the same three prompts, requested temperature 0,
  `xhigh` and 1,024 total output tokens as in the original comparison.
  The server clamps temperature to the export's 0.7 to 1.0 range.
  All ten prose and code runs spent the full allowance on reasoning.
- Guided used the same prompts with the 42-token system message,
  `xhigh`, temperature 1, top-p 0.95, top-k 20, seed 0, a 12,288
  reasoning budget and a 16,384 total output cap. **All five guided
  code runs reached both caps.** These figures measure generation
  speed. They cannot establish that the generated module works.

| Cold prefill | Earlier hybrid, tokens/s | Corrected tokens/s | Median time to first token |
| --- | ---: | ---: | ---: |
| 32K | 33,031 | 33,614 (33,318–33,656) | 0.977 s |
| 131K | 31,161 | 31,223 (30,935–31,329) | 4.201 s |

Six requests per size used thinking off and one output token.
All 12 succeeded. Each reused at most 13 prompt tokens. Prefill
throughput divides actual prompt tokens by time to first token.
A separate single prose sweep at 1, 4 and 8 streams yielded 374,
957 and 1,476 aggregate tokens/s, including time to first token.

### Coding turns and precision

The [15-turn coding probe](README.md#coding-turns-and-long-context)
used its original settings without the extra message or 12,288 limit.
The corrected model took **84.86 seconds** with 28,562 thinking tokens
and pooled decode of 561 tokens/s. Eleven turns ended with a tool
request and four with a final answer. None hit the 32,768 cap. The
earlier hybrid took 47.22 seconds with 13,683 thinking tokens at
518 tokens/s. Prompt cache reuse was 95.4% versus 89.4% previously.
Faster pooled generation did not offset the extra tokens
in this run. This single-seed probe times responses and never executes
the generated code or tool calls.

We compared fixed-prefix predictions with the same Swift reference
used in the [original precision check](README.md#distribution-checks-against-swift-bf16).
It uses BF16 attention with quantized expert weights and 16-bit
expert activations. Of 1,350 positions, 1,316 had at most 24 uncached
tokens on all three builds. One had an empty top-20 list on the earlier
hybrid. We compared the top prediction at the remaining 1,315, then
estimated perplexity on the 1,241 whose target token appeared in all
three top-20 lists.

| Compared with Swift on common positions | Top prediction matches | Perplexity change |
| --- | ---: | ---: |
| Earlier MXFP8 hybrid | 92.32% | +0.64% |
| Corrected MXFP8 hybrid | 93.00% | +1.94% |

The corrected model matched more top predictions but assigned a lower
geometric mean probability to the observed tokens. This subset estimate
excludes rare targets outside the top-20 lists. It cannot certify full
model quality. All 28 free-running responses diverged from the
reference at some point.

On the [260-case local suite](README.md#reserving-space-for-an-answer)
the corrected model scored **248/260** in one pass with the original
seven-eighths reserve and no guidance. It passed 30/30 tools, 91/100
Python tracing, 100/100 MATH and 27/30 AIME with no truncations.
The earlier control scored 247/260 (30, 93, 98, 26). Both are single
runs. The one-point change is too small to establish an improvement.

## What the conversion and the prompt changed

The [export patch](../../patches/swift_mxfp8.patch) packs selected BF16
attention projections as MXFP8 during loading. The routed experts keep
NVFP4 weights and activations. The original checkpoints stay read-only.
The 130 source matrices become 80 groups because the loader concatenates
the input projections. Across 30 Gated DeltaNet layers and 10 QSA layers
it packs one input group and one output matrix per layer.

The **rebuild export command took 7 minutes 12 seconds** on one RTX
5090 with cached kernels and RAM-backed staging. This excludes the
separate calibration, merging, verification and deployment steps.
The original log's 181.6 seconds covers just the final native core
export phase. The same phase took 111.8 seconds on the rebuild.

| One-time operation | Measured duration |
| --- | ---: |
| Collect calibration trace, including temporary merge | 73.3 s |
| Fit attention corrections, including Python startup and I/O | 37.4 s |
| Merge shards for export | 47.8 s |
| Apply saved corrections to the overlay | 4.8 s |
| Rebuild the engine | 431.8 s |
| ↳ Load target weights within that rebuild | 24.8 s |
| ↳ Pack attention within weight loading | 0.285 s |

To isolate packing, we synchronized CUDA before and after each
conversion at the four call sites added by the patch. The 80 calls
processed 2,558,525,440 BF16 bytes. An earlier instrumented attempt
took 0.289 seconds for those calls before we restarted it to correct
a temporary storage mount. Both measurements exclude reading and
grouping the tensors. The phases can overlap and should not be summed.

### What the checks establish

- The fresh 8,192-token trace and the 129 corrected BF16 projections
  matched the original SHA-256 digests. Expert counts and activation
  maxima matched across all 40 layers. We rechecked all 124,138 tensors
  in the three overlay shards, including 604 changed input scales.
  This verifies the export inputs. Numerical equivalence after rounding
  requires separate testing.
- The [rounding code](https://github.com/mxfp0/Qwen4-35B-A3B-NVFP4-RTX-5090/blob/611296f31945ae4a86512e9a464fc3b042cc5568/scripts/correct_mxfp8.py) estimates which
  input features tend to occur together. After rounding one weight,
  it adjusts the remaining weights to offset the expected error in the
  layer's output. A separate window of activations checks the change
  before it is retained. The 41.85% reduction measures summed squared
  projection error on another 2,048 tokens. It does not measure accuracy.
- Eight repository files provided a narrow calibration sample. Although
  eight experts ran per token in each layer (2,621,440 assignments),
  2,433 of 10,240 layer/expert pairs had fewer than 32 observations,
  including 233 with none. The scale rule leaves sparse ranges intact
  unless a larger observed peak requires expanding the range.
- A separate 4,096-token check from four other repository files
  activated 103 of those 233 previously unseen pairs. Down-projection
  input peaks exceeded the representable range on 13 pairs with the
  inherited scales and five with the revised scales. This compares
  each peak with `input_scale × 448 × 6`. The unit is a layer/expert
  pair. This check informed scale selection.
  Broader validation needs independent code, math, conversation, tool and long
  context data, with coverage checked as sample size increases.

### Why request 12,288 reasoning tokens?

In the initial IFBench run, 11 of the 41 responses using at least
12,288 reasoning tokens passed strict scoring. The long tail made
a limit worth testing. We chose the exact number experimentally.
At seed 1 the limited run scored 41.00% strict. Adding the fixed
system message at the same seed and budget gave 56.33% and lowered
mean output from 4,964 to 4,398 tokens. Scheduling differed.
The [full instruction](#run-the-two-screening-benchmarks) adds 42
input tokens. Reasoning and visible answer tokens both count toward
the mean. The model still has the original total output allowance.

We repeated the guided IFBench run on the rebuilt export without a
separate reasoning limit. The request settings otherwise matched,
including seed 1, all 300 prompts and the 81,920 total limit. Both
runs used eight workers. The control is separate from the charts above.

| Guided IFBench | Strict | Loose | Mean output | Median output | Max reasoning |
| --- | ---: | ---: | ---: | ---: | ---: |
| No separate limit | 168/300 (56.00%) | 183/300 (61.00%) | 5,969.0 | 2,706 | 71,645 |
| 12,288 requested | 169/300 (56.33%) | 185/300 (61.67%) | 4,398.4 | 2,543.5 | 12,289 |

Both cleared the strict score and mean output targets. The capped run
used **26.31% fewer output tokens** (1,319,511 vs 1,790,712). It passed
38 prompts the control missed and missed 37 the control passed. Both
completed without errors or total-limit truncations. AllenAI's standalone
scorer agreed on every grade. Scheduling can change sampled responses
even at a fixed seed. This comparison supports the token saving but
cannot establish equal quality, an optimal limit or the effect on GPQA.

## Evaluation conditions

The [NVIDIA card](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4#evaluation)
reports vLLM on four GB300 GPUs with BF16 KV, expert parallelism and
no multi-token prediction. NVIDIA specifies up to 131,072 new tokens.
This experiment uses the [same local stack as
the hybrid comparison](README.md#test-conditions) with NVFP4 KV and
DFlash2. The [Swift card](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B#benchmarks)
uses BF16 vLLM for its base and fine-tune. Its base and NVIDIA's
quantized model are different comparisons.

The [public Swift scripts](https://github.com/UkisAI/Benchmark_configs/tree/b17d9b9f18c26b6c149471283021c42380dbbf1c/benchmarks)
supply the prompts, option order, output caps and grading. We used one
response per question, temperature 1, top-p 0.95, top-k 20, min-p 0,
presence penalty 0, repetition penalty 1 and eight workers per benchmark.
The initial run used seed 0 with no reasoning limit or extra system
message. No run used voting or post-processing. We explicitly
requested `xhigh` in the chat template, including on IFBench. Swift's
IFBench client inherits the server default. Swift's serving example
sets that default to `xhigh`. Its exact run pins are private. These are
local screens using different hardware and fewer than five seeds.
The unguided GPQA repeat at 24,576 shared the GPU with the unguided
IFBench run at 12,288. Scheduling can affect the answers at a fixed seed.

- GPQA Diamond uses all 198 questions and a 100,000-token output limit.
  Use the last recognized letter in the visible answer. The CSV comes
  from [OpenAI simple-evals](https://github.com/openai/simple-evals/blob/main/gpqa_eval.py).
- IFBench uses all 300 prompts and an 81,920-token limit. Report both
  strict and loose prompt-level accuracy from the pinned AllenAI scorer.
  NVIDIA's card does not specify which metric it used.
- Keep errors, empty responses and truncations in the score denominator.
  Use completion tokens, including the final response, for single-turn
  mean and median. Require complete usage coverage for a token claim.
  A result with a different prompt, limit or effort needs its own row.

## Rebuild the candidate

Use the [experiment snapshot](https://github.com/mxfp0/Qwen4-35B-A3B-NVFP4-RTX-5090/tree/611296f31945ae4a86512e9a464fc3b042cc5568)
for the commands below. The temporary research scripts and calibration
export path are archived there. The current serving profiles use the
standard merger.

Use Bash from the repository root with the pinned NVIDIA, Swift and
draft weights installed. Set `GPU_UUID` to an idle RTX 5090. The Python
environment for export needs CUDA PyTorch, NumPy, safetensors and
tokenizers. The pinned image runs the collector. Keep at least 70 GiB
of disk available for staging when using tmpfs for the 25 GiB overlay
and activation samples. The exported core occupies about 43 GiB.

The calibration set uses the first 1,024 token IDs from each of eight
files at the original commit. It contains no evaluation questions or
answer keys. The tokenizer is the NVIDIA checkpoint's compatibility
tokenizer. The original trace also recorded up to 32 routed rows per
expert for scale diagnostics. Only maxima, routing counts and attention
inputs are required to rebuild.

```bash
set -euo pipefail
: "${GPU_UUID:?Set GPU_UUID to the idle RTX 5090 from nvidia-smi -L}"
export GPU_UUID
export QWEN4_PROFILE=nvidia-swift-calibrated-mxfp8 PORT=18516
export TMPDIR=/dev/shm
export CALIBRATION_PYTHON="${CALIBRATION_PYTHON:-python3}"
export FLARE_CACHE_DIR="$(mktemp -d "$HOME/.cache/flare-recal.XXXXXXXX")"
source ./config.sh
printf "Test cache %s\n" "$FLARE_CACHE_DIR"
work="$(mktemp -d "$TMPDIR/swift-calibration.XXXXXXXX")"
export SWIFT_CALIBRATION_DIR="$work/samples"
"$CALIBRATION_PYTHON" - "$NVIDIA_DIR/tokenizer-compat/tokenizer.json" "$work/tokens.json" <<'PY'
import hashlib, json, pathlib, subprocess, sys
from tokenizers import Tokenizer
tok = Tokenizer.from_file(sys.argv[1])
parts = []
for name in ("README.md", "scripts/merge_swift.py", "CHANGELOG.md",
             "scripts/convert_glp_gguf.py", "scripts/charts.py", "serve.sh",
             "config.sh", "export.sh"):
    text = subprocess.check_output(["git", "show", "12055a4:" + name]).decode()
    parts.append(tok.encode(text, add_special_tokens=False).ids[:1024])
data = json.dumps([a+b for a,b in zip(parts[::2], parts[1::2])]).encode()
assert hashlib.sha256(data).hexdigest() == "6d4bf098fe522b72b4877d18990581273fa4c89561d8fa2c0d15095ad13e3602"
pathlib.Path(sys.argv[2]).write_bytes(data)
PY
bash scripts/collect_swift.sh "$work/tokens.json" "$SWIFT_CALIBRATION_DIR"
./export.sh
```

The collector mounts the NVIDIA directory read-only and overlays the
three merged shards. The export creates a new temporary overlay from
the same sources and fits the corrections there. Keep the cache path
and original environment for the tests. The original run fit and
verified corrections in separate steps before export.

## Run the two screening benchmarks

Use a separate virtual environment for the AllenAI dependencies.
The GPQA CSV is subject to the [dataset terms](https://huggingface.co/datasets/Idavidrein/gpqa).
Keep the datasets and generated responses outside this checkout.

```bash
results="$(mktemp -d "$HOME/swift-eval.XXXXXXXX")"
curl -fsSL https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv \
  -o "$results/gpqa.csv"
echo "41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305  $results/gpqa.csv" | sha256sum -c -
git clone https://github.com/allenai/IFBench "$results/IFBench"
git -C "$results/IFBench" checkout --detach 36e538d6c7fd293a810c662db36f2e359f87855d
python3 -m venv "$results/venv"
"$results/venv/bin/python" -m pip install -r "$results/IFBench/requirements.txt"
(
  export RESPONSE_METRICS=1
  ./start.sh
  trap './stop.sh' EXIT
  common=(--base-url "http://127.0.0.1:$PORT" --model "$MODEL_ID" --workers 8)
  python3 scripts/benchmark_gpqa.py "${common[@]}" --seed 0 --dataset "$results/gpqa.csv" \
    --output "$results/gpqa"
  "$results/venv/bin/python" scripts/benchmark_ifbench.py "${common[@]}" --seed 0 \
    --ifbench-dir "$results/IFBench" --reasoning-effort xhigh --output "$results/ifbench"

  gpqa_limited() {
    python3 scripts/benchmark_gpqa.py "${common[@]}" --seed "$1" \
      --dataset "$results/gpqa.csv" --thinking-token-budget 24576 \
      --output "$results/gpqa-limited-$1"
  }
  gpqa_limited 1
  gpqa_limited 0 &
  repeat_pid=$!
  ifbench_args=("${common[@]}" --ifbench-dir "$results/IFBench"
                --reasoning-effort xhigh --thinking-token-budget 12288)
  "$results/venv/bin/python" scripts/benchmark_ifbench.py "${ifbench_args[@]}" \
    --seed 1 --output "$results/ifbench-limited"
  wait "$repeat_pid"

  # Separate serving experiment with one additional system message.
  guidance="Follow all explicit constraints, including formatting. Return only the requested content. Use plain text unless the task calls for another format. Before answering, check that the final response satisfies each requirement."
  for seed in 1 0; do
    "$results/venv/bin/python" scripts/benchmark_ifbench.py "${ifbench_args[@]}" \
      --seed "$seed" --system-prompt "$guidance" --output "$results/ifbench-guidance-$seed"
    python3 scripts/benchmark_gpqa.py "${common[@]}" --dataset "$results/gpqa.csv" \
      --seed "$seed" --system-prompt "$guidance" --thinking-token-budget 12288 \
      --output "$results/gpqa-guidance-$seed"
  done

  # Follow-up control with the same guidance and total output allowance.
  "$results/venv/bin/python" scripts/benchmark_ifbench.py "${common[@]}" --seed 1 \
    --ifbench-dir "$results/IFBench" --reasoning-effort xhigh --system-prompt "$guidance" \
    --output "$results/ifbench-guidance-no-reasoning-limit-1"
)
```

Reuse the same output directory only to resume the same model and
configuration. For a five-seed run of either original command, use
`--seed 0 --seed 1 --seed 2 --seed 3 --seed 4` in place of `--seed 0`
and a fresh output directory.

### Repeating the speed checks

Use the isolated export with `RESPONSE_METRICS=1` from the commands
above. Run serially inside the server block with `guidance` set.
For the cold prefill measurement we used six fresh random prefixes
per size, rejecting requests with more than 32 reused tokens.
The stock command below samples three 32K and two 131K requests per
invocation. Repeat with fresh outputs for more trials.

```bash
export REASONING_EFFORT=xhigh
base="http://127.0.0.1:$PORT"
speed=(--base-url "$base" --model "$MODEL_ID")
python3 scripts/bench.py decode "${speed[@]}" --temperature 0 --runs 5 \
  --max-tokens 1024 --output "$results/decode.json"
python3 scripts/bench.py prefill "${speed[@]}" --sizes 32768 131072 \
  --output "$results/prefill.json"
PYTHONPATH=scripts python3 - "$base" "$MODEL_ID" "$guidance" <<'PY'
import statistics, sys
from bench import Client, DECODE_PROMPTS
base, model, guidance = sys.argv[1:]
client = Client(base, model)
for kind, prompt in DECODE_PROMPTS.items():
    messages = [{"role": "system", "content": guidance},
                {"role": "user", "content": prompt}]
    speeds = []
    for trial in range(6):
        result = client.chat(messages, 16384, temperature=1.0, top_p=0.95,
            top_k=20, min_p=0, presence_penalty=0, repetition_penalty=1,
            seed=0, thinking_token_budget=12288,
            chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "xhigh"})
        if trial:
            speeds.append(result["decode_tok_s"])
    print(kind, statistics.median(speeds), min(speeds), max(speeds))
PY
```

Use the same isolated server and corrected cache for the [coding
probe](README.md#coding-turns-and-long-context). Set `VLLM_SRC` to
the installed vLLM 0.29 package's `vllm/v1` directory.

```bash
python3 scripts/bench.py concurrency "${speed[@]}" --streams 1 4 8 \
  --max-tokens 1024 --output "$results/concurrency.json"
python3 scripts/agentbench.py "${speed[@]}" --source-dir "$VLLM_SRC" \
  --max-tokens 32768 --repeats 1 --output "$results/agent.json" \
  --extra '{"reasoning_effort":"xhigh","temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0.0,"presence_penalty":0.0,"repetition_penalty":1.0,"seed":0}'
```
