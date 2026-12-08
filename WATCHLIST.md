# Upstream Watchlist

Tracked upstream PRs and checkpoint improvements relevant to serving Qwen4
35B-A3B on a single 32 GB RTX 5090 (SM120). We pin immutable upstream SHAs in
[Dockerfile](Dockerfile) instead of maintaining long-lived downstream forks;
revisit and rebuild once these merge upstream.

Last checked: **2026-12-08**

## New PRs to adopt once merged

| Repo / PR | Status | Why it matters (RTX 5090 / SM120) | Verify on adoption |
| --- | --- | --- | --- |
| [local-inference-lab/flashinfer#232](https://github.com/local-inference-lab/flashinfer/pull/232) — `perf(b12x/gemm): unblock tma_a16 candidates for narrow-M MXFP8 and wide-N NVFP4` | Open | Widens MXFP8 `tma_a16` autotune search to `M = 1..5` and wide-N NVFP4 (`N >= 16384`). Directly hits `MXFP8MultiRowTCGemv` (`19.6%` of `B=1` decode) on adaptive DFlash2 steps and the MXFP8 draft `lm_head`. Reported `1.1%–5.4%` faster on SM121. | Soaked `T=0` single-stream `step_ms`, `agentbench.py`, and cold-DRAM L2-flushed CUDA-graph check on SM120. |
| [local-inference-lab/flashinfer#143](https://github.com/local-inference-lab/flashinfer/pull/143) / upstream QSA NVFP4 KV | Open | Once upstream `b12x` + `hyperflare-recipes` ship native QSA NVFP4 KV cache support, retire our local [patches/nvfp4_kv_cache.py](patches/nvfp4_kv_cache.py) patch. | Confirm `>= 850K` KV tokens at `C=16`, same-stack precision audit, and 500K/750K needle retrieval. |

## Pinned PRs already in `Dockerfile` (cleanup once merged)

These PRs are merged into our Docker build via pinned SHAs and local
conflict-resolution patches in [patches/](patches/). Once merged into upstream
`main`, [Dockerfile](Dockerfile) can drop the corresponding merge step and
patch file.

| Repo / PR | Status | Pinned in `Dockerfile` as | Local patch to retire |
| --- | --- | --- | --- |
| [local-inference-lab/hyperflare-recipes#166](https://github.com/local-inference-lab/hyperflare-recipes/pull/166) — `perf(dflash2,gdn_recovery,qwen38): fuse draft/context kernels, stream GDN commits, and shard top-k target verification` | Open | `RECIPES_PR166_REV` | — (head now merges `main` cleanly) |
| [local-inference-lab/hyperflare-recipes#202](https://github.com/local-inference-lab/hyperflare-recipes/pull/202) — `fix(fixtures,recipes): pass allow_pinned=True on retired transient pools` | Open | `RECIPES_PR202_REV` | — (needed with Hyperflare `#759`) |
| [NVIDIA/hyperflare-inference#736](https://github.com/NVIDIA/hyperflare-inference/pull/736) — `fix(helios): zero reclaimed VMM-aliased snapshot KV pages before reuse` | Open | `HYPERFLARE_PR736_REV` | [patches/inference_pr736_merge.patch](patches/inference_pr736_merge.patch) |

## Adopted upstream (2026-12-07)

Pins moved to the coherent set that recipes `main` `25492fac` locks in `uv.lock`:

- FlashInfer [#245](https://github.com/local-inference-lab/flashinfer/pull/245)
  (`_Nvfp4DecodeTcBundle` pickling; merged unchanged as `6a98d923`) and
  [#249](https://github.com/local-inference-lab/flashinfer/pull/249)
  (b12x prepare-phase discovery starvation / HoL wait fixes), on `main` `2041c6c4`.
- Recipes [#164](https://github.com/local-inference-lab/hyperflare-recipes/pull/164)
  (DFlash2 draft config validation, M-RoPE alignment),
  [#206](https://github.com/local-inference-lab/hyperflare-recipes/pull/206)
  (fused QSA output gate + inactive-row masking for Qwen3.8/Qwen4),
  [#209](https://github.com/local-inference-lab/hyperflare-recipes/pull/209) and
  [#215](https://github.com/local-inference-lab/hyperflare-recipes/pull/215).
  PR `#166`'s new head merges `main` itself, so `patches/recipes_pr166_merge.patch` is retired.
- Hyperflare [#802](https://github.com/NVIDIA/hyperflare-inference/pull/802),
  [#812](https://github.com/NVIDIA/hyperflare-inference/pull/812),
  [#814](https://github.com/NVIDIA/hyperflare-inference/pull/814),
  [#808](https://github.com/NVIDIA/hyperflare-inference/pull/808) and others on `main` `cb038670`.

## Adopted upstream (2026-12-06)

The build now starts from upstream `main` of all three repos, which carries:

- Recipes [#167](https://github.com/local-inference-lab/hyperflare-recipes/pull/167),
  [#160](https://github.com/local-inference-lab/hyperflare-recipes/pull/160),
  [#170](https://github.com/local-inference-lab/hyperflare-recipes/pull/170)
  (landed as [#203](https://github.com/local-inference-lab/hyperflare-recipes/pull/203)),
  [#182](https://github.com/local-inference-lab/hyperflare-recipes/pull/182)
  (parallel scalar-GDN `q_norm_scratch`), `ae3b3a0` (per-layer staged
  compilation), and `c9e2dba` (Qwen-3.8/Qwen4 ragged `packed_verification=True`
  and unified offload export). Retired `patches/recipes_pr170_kimi3.patch`.
- FlashInfer [#211](https://github.com/local-inference-lab/flashinfer/pull/211)
  (BF16 GEMV split-K floor), [#234](https://github.com/local-inference-lab/flashinfer/pull/234)
  (SM120 NVFP4 M=1 decode fast path), [#236](https://github.com/local-inference-lab/flashinfer/pull/236)
  (`nvfp4_decode_tc` sub-capacity OOB fix, device-constant registry), and
  [#241](https://github.com/local-inference-lab/flashinfer/pull/241) (SM120
  decode MoE PDL + 1-CTA/multi-chunk route planning).
- Hyperflare [#757](https://github.com/NVIDIA/hyperflare-inference/pull/757)
  (cold-admission retry) and [#759](https://github.com/NVIDIA/hyperflare-inference/pull/759)
  (`b12x` device-constant allocator).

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
  "NVIDIA/hyperflare-inference:736" \
  "local-inference-lab/hyperflare-recipes:166" \
  "local-inference-lab/hyperflare-recipes:202"
do
  repo="${spec%%:*}"; pr="${spec##*:}"
  curl -s "https://api.github.com/repos/$repo/pulls/$pr" \
    | python3 -c "import sys,json; p=json.load(sys.stdin); print(f'$repo#{p[\"number\"]:<4} state={p[\"state\"]:<6} merged={str(p[\"merged\"]):<5} mergeable={p.get(\"mergeable\")}  {p[\"title\"]}')"
done
```
