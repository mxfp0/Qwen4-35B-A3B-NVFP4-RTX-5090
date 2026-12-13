# Qwen4 on the RTX 5090, December 13

## Strict function calls

**Use the December 13 server with the existing JMNI and Swift MXFP8 cores.**
Both tokenizers mark `<tool_call>` and `</tool_call>` as special tokens.
The earlier strict grammar treated them as ordinary text. The new server
recognizes their token IDs. This fixes a serving failure independently of
the model’s ability to choose the right tool.

| Profile | Thinking | Previous | With #982 | Additional requests with #982 |
| --- | --- | ---: | ---: | ---: |
| JMNI | off | 2/6 | 6/6 | 6/6 |
| JMNI | xhigh | 2/6 | 6/6 | 6/6 |
| Swift MXFP8 | off | 2/6 | 6/6 | 6/6 |
| Swift MXFP8 | xhigh | 2/6 | 6/6 | 6/6 |

In each set, the previous server passed the non-strict call and the strict
no-call control. Strict auto terminated without a structured call. Required
typed and parallel requests returned HTTP 500. The stream opened with HTTP
200 and then reported an error. The new server returned the correct function,
arguments, finish reason and unique IDs. The probe assembled streamed
argument fragments and rejected stream errors.

The additional requests used three previously unseen single-argument
functions, each with `auto` and `required`. We checked `lookup_station(code="AMS")`,
`query_inventory(item_id=7042)` and `read_calendar(month="April")` at
temperature zero with a 1,024-token limit. We ran these holdouts only on
the patched server. Both builds passed all seven smoke checks and both midpoint
retrieval prompts per profile.

## Speed experiments

The strict fix changes grammar handling. We found no repeatable speed
improvement to ship. Cold prefill and aggregate eight-stream decode are in
tokens/s. The short-prompt column sums median client TTFTs at six sizes.
Coding is pooled single-stream decode over ten simulated turns.

| Profile and build | Cold 32K | Cold 131K | 8 streams | Short prompts, ms | Coding, tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| JMNI control | 33,869 | 31,516 | 1,439 | | |
| JMNI #982 | 33,784 | 31,386 | 1,495 | 514 | 510 |
| JMNI #982 plus scheduler subset | 33,817 | 31,408 | 1,449 | 511 | 481 |
| Swift control | 27,415 | 25,434 | 1,416 | | |
| Swift #982 | 27,444 | 25,834 | 1,424 | 634 | 486 |
| Swift #982 plus scheduler subset | 27,380 | 25,822 | 1,423 | 627 | 442 |
| Swift #982 plus alpha 1.5 | 27,442 | 25,841 | 1,433 | 628 | 458 |

Blank cells were not measured. The scheduler comparison uses #982 as its
control. Alpha 1.5 shortened speculative prefixes. It helped on the Swift
red-black tree prompt but failed to generalize to coding histories. On JMNI,
raising alpha on the original engine lowered median accepted tokens per
round from 2.98 to 2.49 on the same prompt at temperature zero.

The coding comparison used vLLM 0.29’s `vllm/v1` source tree, five tasks at
each of 8K and 32K, temperature 0, seed 137 and a 1,024-token cap. Between
four and six turns per run reached the cap. This only measures throughput.
See [the experiment log](../../EXPERIMENTS.md#2026-12-13--jmni-and-swift-mxfp8-tuning)
for rejected candidates.

## Repeat checks

On a second launch of each build, we ran the ordinary tool/code suite three
more times and each decode prompt five more times at both temperatures.
The table reports all four suite scores and the **second launch** decode
medians in prose / code / reasoning order. The second launch ran tool checks
before decode instead of the initial prefill sweep. Compare within each launch
order. We sampled 2,962 to 2,977 MHz during the decode repeats.

| Build | Ordinary tools/code out of 10 | Total | T0 tok/s | T1 tok/s | T0 ms/step |
| --- | --- | ---: | --- | --- | --- |
| JMNI control | 10, 10, 9, 9 | 38/40 | 361 / 518 / 885 | 368 / 437 / 862 | 5.78 / 6.21 / 6.23 |
| JMNI #982 | 8, 9, 10, 10 | 37/40 | 354 / 488 / 889 | 344 / 530 / 866 | 5.74 / 6.22 / 6.24 |
| Swift control | 10, 8, 8, 9 | 35/40 | 341 / 429 / 815 | 326 / 427 / 724 | 6.22 / 6.45 / 6.94 |
| Swift #982 | 9, 10, 10, 9 | 38/40 | 337 / 490 / 842 | 333 / 458 / 786 | 6.20 / 6.78 / 6.93 |

These are repeated prompts. The small score differences do not establish a
change in general accuracy. JMNI T0 code throughput was lower with #982 on
both launches (511 → 492 and 518 → 488), while the difference reversed at
T1 on repeat. T0 verification time for code differed by 0.01 ms on repeat.
The strict-call fix is the reason for the upgrade.

The release image repeated 6/6 in each strict set on both profiles.
In a separate check of the VRAM arithmetic question, changing the output
limit from 1,024 to 4,096 raised JMNI from 1/3 to 3/3 on each build.
Swift went from 0/3 to 3/3 on the control and scored 3/3 at both limits
on the new server. Every miss stopped at the shorter limit. The original
suite scores above retain those misses. This only tests one reasoning-heavy question.

## Controls

We ran each profile alone on one RTX 5090 with driver 595.112.07. The two
installed cores reported 24.20 GiB loaded, 990,272 live KV tokens and eight
streams. Free VRAM at startup affects the exact KV capacity. We kept each
profile’s weights and graph captures fixed, including DFlash2 at depth seven,
4,096-token prefill chunks and inline NVFP4 KV.

The control was `89da64b` with image `main-20261209-nvfp4-kv`. The grammar
candidate applied [Hyperflare #982](https://github.com/NVIDIA/hyperflare-inference/pull/982)
at `ecf60177` to the Rust server after #736. The three upstream
`qwen_special_token` Rust tests passed. The scheduler experiment also took
`policy.rs` and `utility.rs` from the diff of [#964](https://github.com/NVIDIA/hyperflare-inference/pull/964)
at `afc41b66`, plus the first hunk exposing `PrefillCatalogCost` in
`checkpoints.rs`. This isolates the graph selection changes from the rest of
the merge, including changes to cache retention and the frontend.

The full `./build.sh` image and the isolated #982 build produced identical
`/usr/local/bin/flare` binaries. SHA-256 was
`f882a69c447f5dee7f1296e642400a5cfb42be334c205c0540704d6fe6ff5157`.

## Reproduce the screen

Run from the repository root in a fresh Bash shell with the GPU idle and
port 18041 unused. Select `jmni` or `swift-mxfp8` before sourcing the config.
Use the commented exports to reproduce the original control or its alpha
variant. Leave both commented to test the current default.

```bash
# export IMAGE=qwen4-hyperflare-rtx5090:main-20261209-nvfp4-kv
# export EXTRA_ARGS='--mtp-adaptive-verification-alpha 1.5'
export QWEN4_PROFILE=jmni PORT=18041 PREFIX_CACHE_MEM=28G RESPONSE_METRICS=1
export REASONING_EFFORT=xhigh
source ./config.sh
url=http://127.0.0.1:$PORT
out=$(mktemp -d)
[[ ! -e server-$PORT.pid ]] || exit 1
./start.sh || exit 1
trap './stop.sh' EXIT
bench() {
    local name=$1
    shift
    python3 scripts/bench.py "$@" --base-url "$url" --model "$MODEL_ID" --output "$out/$name.json"
    nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv
}
bench warm decode --temperature 0 --runs 1 --max-tokens 512
bench pre prefill --sizes 32768 131072
bench t0 decode --temperature 0
bench t1 decode --temperature 1
bench con concurrency --streams 1 4 8
python3 scripts/tool_code_eval.py "$url" "$MODEL_ID" --out "$out/tools.json"
# For the additional scheduler and Swift alpha comparisons, also run
# bench tail prefill --sizes 240 480 960 1920 3840 7936
# python3 scripts/agentbench.py --base-url "$url" --model "$MODEL_ID" --source-dir "$VLLM_V1" \
#   --contexts 8192 32768 --repeats 1 --max-tokens 1024 --extra '{"temperature":0,"seed":137}' --output "$out/agent.json"
python3 scripts/strict_tools.py "$url" "$MODEL_ID" --effort off
python3 scripts/strict_tools.py "$url" "$MODEL_ID" --effort xhigh
python3 scripts/smoke.py "$url" "$MODEL_ID"
bench needle --sizes 32768 131072 --depths 0.5
./stop.sh
trap - EXIT
```

Cold prefill uses actual prompt tokens divided by client time to first token,
with three runs at 32K and two at 131K. The harness rejects more than 32 cached
tokens. Decode uses the median of three streams per workload, capped at 1,024
tokens each. Speculative step time divides the streamed decode interval by
verification rounds. Throughput varies with accepted tokens and output length.
Concurrency measures one batch per load in the initial screen.
No generated calls or code were executed.
