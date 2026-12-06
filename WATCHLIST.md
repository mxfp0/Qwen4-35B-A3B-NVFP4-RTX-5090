# Upstream Watchlist

Tracked upstream PRs and checkpoint improvements relevant to serving Qwen4
35B-A3B on a single 32 GB RTX 5090 (SM120). We pin immutable upstream SHAs in
[Dockerfile](Dockerfile) instead of maintaining long-lived downstream forks;
revisit and rebuild once these merge upstream.

Last checked: **2026-12-06**

## New PRs to adopt once merged

| Repo / PR | Status | Why it matters (RTX 5090 / SM120) | Verify on adoption |
| --- | --- | --- | --- |
| [local-inference-lab/flashinfer#232](https://github.com/local-inference-lab/flashinfer/pull/232) — `perf(b12x/gemm): unblock tma_a16 candidates for narrow-M MXFP8 and wide-N NVFP4` | Open (mergeable) | Widens MXFP8 `tma_a16` autotune search to `M = 1..5` and wide-N NVFP4 (`N >= 16384`). Directly hits `MXFP8MultiRowTCGemv` (`19.6%` of `B=1` decode) on adaptive DFlash2 steps and the MXFP8 draft `lm_head`. Reported `1.1%–5.4%` faster on SM121. | Soaked `T=0` single-stream `step_ms`, `agentbench.py`, and cold-DRAM L2-flushed CUDA-graph check on SM120. |
| [local-inference-lab/flashinfer#211](https://github.com/local-inference-lab/flashinfer/pull/211) — `perf(b12x/bf16_gemv): extend >=96-SM DRAM split-K floor, exempt split_k=1, and fix tuning guards` | Open — rebased on `main` 2026-12-05, now mergeable | Targets `>= 96`-SM Blackwell GPUs (RTX 5090 has `170` SMs) on `b12x` BF16 GEMV (`14.0%` of `B=1` decode: `shared_expert` + target `lm_head`). | Soaked `T=0` single-stream `step_ms` and `agentbench.py` after upstream rebase/merge. |
| [NVIDIA/hyperflare-inference#757](https://github.com/NVIDIA/hyperflare-inference/pull/757) — `helios: retry cold admission when a cached prefix prevents reservation` | Open — merges cleanly onto `main` (`aecd3abc`) | Prevents spurious admission failures on an idle server when a pinned cached prefix blocks KV page reservation for a new near-256K prompt that would fit after eviction. | Long-context prefix-cache stress test near `254K` + `C=16` smoke check. |

## Pinned PRs already in `Dockerfile` (cleanup once merged)

These PRs are already merged into our Docker build via pinned SHAs and local
conflict-resolution patches in [patches/](patches/). Once merged into upstream
`main`, [Dockerfile](Dockerfile) can drop the corresponding merge step and
patch file.

| Repo / PR | Status | Pinned in `Dockerfile` as | Local patch to retire |
| --- | --- | --- | --- |
| [local-inference-lab/hyperflare-recipes#167](https://github.com/local-inference-lab/hyperflare-recipes/pull/167) — `qwen4-35b: support FP8 PLE, calibrated KV scales, opt-in NVFP4 MTP, fixed DFlash2, and 32 GiB Blackwell export` | **Merged** (`31b3156`, 2026-12-05) | `RECIPES_PR167_REV` (stale pre-merge `3b19a3e`) | — (base can move to `main` now) |
| [local-inference-lab/hyperflare-recipes#160](https://github.com/local-inference-lab/hyperflare-recipes/pull/160) — `qwen38,components: parameterize SM120 fused Triton prefill kernels for Qwen4 widths` | Open — rebased onto `main` as one commit (`25d0847`); pin `08435fce` is stale | `RECIPES_PR160_REV` | — |
| [local-inference-lab/hyperflare-recipes#166](https://github.com/local-inference-lab/hyperflare-recipes/pull/166) — `perf(dflash2,gdn_recovery,qwen38): fuse draft/context kernels, stream GDN commits, and shard top-k target verification` | Open — head `5345a41` now merges `main` incl. `#167`; on a `main` base only `tests/components/test_gdn_functional.py` conflicts | `RECIPES_PR166_REV` | [patches/recipes_pr166_merge.patch](patches/recipes_pr166_merge.patch) (likely retirable on a `main` base) |
| [local-inference-lab/hyperflare-recipes#170](https://github.com/local-inference-lab/hyperflare-recipes/pull/170) — `perf(qwen38,components): SM120 decode PDL hyperconnections, fused GDN projections, and zero-copy 3-tier MoE offload` | Open — head unchanged; now conflicts with `main` in `qwen38/decoder.py`, `qwen38/weights.py`, `test_tiered_moe_offload_cuda.py` | `RECIPES_PR170_REV` | [patches/recipes_pr170_kimi3.patch](patches/recipes_pr170_kimi3.patch) |
| [NVIDIA/hyperflare-inference#736](https://github.com/NVIDIA/hyperflare-inference/pull/736) — `fix(helios): zero reclaimed VMM-aliased snapshot KV pages before reuse` | Open — rebased (head `bb64202`); still conflicts only in `phase_tests.rs` | `HYPERFLARE_PR736_REV` | [patches/inference_pr736_tests.patch](patches/inference_pr736_tests.patch) |

## Landed upstream since last check (adopt on next rebuild)

| Repo / PR | Why it matters (RTX 5090 / SM120) |
| --- | --- |
| [local-inference-lab/flashinfer#236](https://github.com/local-inference-lab/flashinfer/pull/236) (`d7013292`) | Fixes `nvfp4_decode_tc` sub-capacity OOB (`m < plan_m` zeroed/read past buffers), declares parallel scalar-GDN `q_norm_scratch`, unifies device-constant registry. Correctness fix on our MoE decode path. Upstream recipes `main` already pins this. |
| [local-inference-lab/flashinfer#234](https://github.com/local-inference-lab/flashinfer/pull/234) (`01e963d0`) | SM120 NVFP4 direct-pool prefill ops and `M=1` decode fast path. |
| [NVIDIA/hyperflare-inference#759](https://github.com/NVIDIA/hyperflare-inference/pull/759) (`4d57ba2`) | Binds the `b12x` device-constant allocator in `CoreStorage`; pairs with flashinfer `#236`. |
| [local-inference-lab/hyperflare-recipes#182](https://github.com/local-inference-lab/hyperflare-recipes/pull/182) (`3713632`) | Wires declared `q_norm_scratch` for parallel scalar-GDN fused verify; pairs with flashinfer `#236`. |

## Future upstream / checkpoint items (no open PR yet)

- **MXFP8 target `lm_head` and/or `shared_expert`:** Target `lm_head`
  (`[248320, 2048]`, `~1.0 GB` in BF16) and `shared_expert` account for most of
  the `14.0%` (`~0.95 ms/step`) BF16 `TensorCoreGemv` slice at `B=1`. Block-32
  MXFP8 could reclaim `~0.3–0.5 ms/step` (`+5–8%` single-stream) and
  `~500–900 MiB` VRAM (`+40–70K` KV tokens), pending recipe support, a
  quantized checkpoint, and a full precision audit (KL/JSD/PPL + 260-task hard
  suite).
- **Upstream `b12x` MoE `M > 24` crossover and `SOURCE_NATIVE` prefill (`E401`):**
  Raising `NVFP4_DECODE_TC_MAX_ROUTED_ROWS` from `256` to `512` gives `+5–7%`
  MoE speedup at `M = 32..64` (`~3–5%` at `C=8..16`), and a faster
  `SOURCE_NATIVE` `M = 4096` prefill kernel would recover the `~5.2 ms` gap vs.
  `MMA_PACKED` `a4_prefill` on 32K prefill. Not worth a downstream fork; adopt
  if added upstream.
- **Inline CSF expert-scale decompression inside `nvfp4_decode_tc`:** Would
  reclaim `682 MiB` VRAM (`~+53K` KV tokens) without the `+4.4–10.6 ms/step`
  expansion overhead seen on W4A16 (`a16_csf` in [EXPERIMENTS.md](EXPERIMENTS.md)).

## Refresh PR status

```bash
for spec in \
  "local-inference-lab/flashinfer:232" \
  "local-inference-lab/flashinfer:211" \
  "NVIDIA/hyperflare-inference:757" \
  "NVIDIA/hyperflare-inference:736" \
  "local-inference-lab/hyperflare-recipes:167" \
  "local-inference-lab/hyperflare-recipes:160" \
  "local-inference-lab/hyperflare-recipes:166" \
  "local-inference-lab/hyperflare-recipes:170"
do
  repo="${spec%%:*}"; pr="${spec##*:}"
  curl -s "https://api.github.com/repos/$repo/pulls/$pr" \
    | python3 -c "import sys,json; p=json.load(sys.stdin); print(f'$repo#{p[\"number\"]:<4} state={p[\"state\"]:<6} merged={str(p[\"merged\"]):<5} mergeable={p.get(\"mergeable\")}  {p[\"title\"]}')"
done
```
