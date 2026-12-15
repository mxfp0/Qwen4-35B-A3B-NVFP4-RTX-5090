# Qwen4 on the RTX 5090, December 15

## NVIDIA and JMNI

JMNI was faster on all five timing probes and had room for 182,016 more KV tokens.
We ran the [two pinned checkpoints](../../config.sh) one at a time on a 32 GB RTX 5090
with the December 13 Hyperflare build, eight configured streams, DFlash2, NVFP4 KV
cache and vision enabled. The default JMNI profile uses MXFP8 for the main GDN
and QSA attention projections. The NVIDIA profile keeps those projections in BF16.

| Measure | JMNI baseline | NVIDIA |
| --- | ---: | ---: |
| GPU memory loaded, GiB | 24.20 | 25.31 |
| Aggregate KV pool, tokens | 997,568 | 815,552 |
| Cold prefill at 32K, tokens/s | 33,800 | 26,921 |
| Cold prefill at 131K, tokens/s | 31,411 | 25,391 |
| Cold time to first token at 32K / 131K, s | 0.97 / 4.17 | 1.22 / 5.16 |
| Decode prose / code / reasoning, tokens/s | 367 / 537 / 945 | 332 / 494 / 820 |
| Gateway smoke | 7/7 | 7/7 |
| Local BFCL-style subset | 30/30 | 30/30 |
| Strict tool suite, thinking off | 5/6 | 6/6 |
| Strict tool suite, xhigh | 6/6 | 6/6 |

Timings are medians measured against the managed backend. Cold prefill used three requests at 32K and two at 131K with thinking off. Decode used one stream at temperature zero, three runs per prompt, and a 1,024-token output cap. The KV figures are startup allocations shared across all requests.

JMNI's only strict-tool miss came with thinking off. It returned one structured weather call when the request required three parallel calls. The local BFCL-style subset covered single-tool and parallel calls, multi-turn exchanges, abstention, and JSON schema. The checks inspected responses without executing generated tools or code.

The JMNI run overlapped the NVIDIA checkpoint download. The profiles use different weights and attention precision, and the timing sweeps were short. The results describe these serving configurations on this run. They cannot isolate the effect of precision or establish general output quality.

## Reproduce the timing and gateway checks

Install both profiles and configure [llama-swap](../../README.md#llama-swap).
From the repository root, run this Bash block for JMNI, then change the first
assignment to `QWEN4_PROFILE=nvidia` and repeat. The smoke checks load the model through the
gateway. The timing probes use the backend port assigned by llama-swap.

```bash
(
  export QWEN4_PROFILE=jmni
  source ./config.sh
  gateway=http://127.0.0.1:8000
  out=$(mktemp -d)
  echo "Benchmark output in $out"
  python3 scripts/smoke.py "$gateway" "$MODEL_ID"
  backend=$(curl -fsS "$gateway/running" | python3 -c '
import json, sys
print(next(m["proxy"] for m in json.load(sys.stdin)["running"] if m["model"] == sys.argv[1]))
' "$MODEL_ID")
  args=(--base-url "$backend" --model "$MODEL_ID")
  python3 scripts/bench.py prefill "${args[@]}" --sizes 32768 131072 --output "$out/prefill.json"
  python3 scripts/bench.py decode "${args[@]}" --temperature 0 --runs 3 --max-tokens 1024 --output "$out/decode.json"
  python3 scripts/strict_tools.py "$gateway" "$MODEL_ID" --effort off
  python3 scripts/strict_tools.py "$gateway" "$MODEL_ID" --effort xhigh
)
```

The 30 BFCL-style cases came from a separate local evaluation harness.

## Swift gateway

Both Swift MXFP8 IDs appeared in `/v1/models` and routed to one GLP core. Nine isolated llama-swap v263 echo checks verified defaults of `0.0` for the plain ID and `0.5` for `-glp`, explicit overrides including zero, and preservation of other request fields. Swapping to another model released the Swift backend. In two live rounds, top-five first-token log probabilities matched the explicit scale for each default and for the `-glp` override to zero. The two scales gave distinct results on the tested prompt. [Gateway example](../../examples/llama-swap.yaml)
