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
)
```

Reuse the same output directory only to resume the same model and
configuration. For a five-seed run of either original command, use
`--seed 0 --seed 1 --seed 2 --seed 3 --seed 4` in place of `--seed 0`
and a fresh output directory.
