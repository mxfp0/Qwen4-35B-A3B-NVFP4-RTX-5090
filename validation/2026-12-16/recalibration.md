# Swift recalibration on one RTX 5090

The candidate uses **MXFP8 attention projections and NVFP4 routed experts
with NVFP4 activations**. BF16 attention and W4A16 experts provide a
reference signal during calibration only. This is a separate research
export under the existing calibrated MXFP8 model ID. Use a distinct cache
and results directory per build.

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
no speculative decoding. This experiment uses the [same local stack as
the hybrid comparison](README.md#test-conditions) with NVFP4 KV and
DFlash2. The [Swift card](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B#benchmarks)
uses BF16 vLLM for its base and fine-tune. Its base and NVIDIA's
quantized model are different comparisons.

The [public Swift scripts](https://github.com/UkisAI/Benchmark_configs/tree/b17d9b9f18c26b6c149471283021c42380dbbf1c/benchmarks)
supply the prompts, option order, output caps and grading. We used one
response per question, temperature 1, top-p 0.95, top-k 20, min-p 0,
presence penalty 0, repetition penalty 1, seed 0 and eight workers. No
forced reasoning cutoff, voting or extra system message. We explicitly
requested `xhigh` in the chat template, including on IFBench. Swift's
IFBench client inherits the server default. Swift's serving example
sets that default to `xhigh`. Its exact run pins are private. Single-seed
results are local screening evidence only.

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
  common=(--base-url "http://127.0.0.1:$PORT" --model "$MODEL_ID" --workers 8 --seed 0)
  python3 scripts/benchmark_gpqa.py "${common[@]}" --dataset "$results/gpqa.csv" \
    --output "$results/gpqa"
  "$results/venv/bin/python" scripts/benchmark_ifbench.py "${common[@]}" \
    --ifbench-dir "$results/IFBench" --reasoning-effort xhigh --output "$results/ifbench"
)
```

Reuse the same output directory only to resume the same model and
configuration. To run the five seeds, replace `--seed 0` with
`--seed 0 --seed 1 --seed 2 --seed 3 --seed 4`.
