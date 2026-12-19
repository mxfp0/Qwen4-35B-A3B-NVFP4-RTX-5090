# Upstream Watchlist

Tracked upstream PRs and checkpoint improvements relevant to serving Qwen4
35B-A3B on a single 32 GB RTX 5090 (SM120). We pin immutable upstream SHAs in
[Dockerfile](Dockerfile) instead of maintaining long-lived downstream forks;
revisit and rebuild once these merge upstream.

Last checked on **2026-12-13** for Qwen4 on SM120.

## New PRs to adopt once merged

| Repo / PR | Status | Why it matters (RTX 5090 / SM120) | Verify on adoption |
| --- | --- | --- | --- |
| Upstream QSA NVFP4 KV ([flashinfer#339](https://github.com/local-inference-lab/flashinfer/pull/339), [recipes#278](https://github.com/local-inference-lab/hyperflare-recipes/pull/278)) | FlashInfer merged (`dd16f32e`); Qwen4 recipe opt-in still open | FlashInfer now has native block-16 `nvfp4_4o6kv` QSA read/write support with separate K/V scale planes. The recipe PR wires it into `qwen4_35b` but rejects JMNI’s calibrated KV scales. This is not a drop-in replacement for our inline 144-byte cache and does not by itself unblock the `b3c4a205` pin. The earlier generic [flashinfer#143](https://github.com/local-inference-lab/flashinfer/pull/143) rewrite still conflicts with the local writer patch. | Once the recipe merges, test compatible pins and a fresh export with vision and DFlash2. At `C=16`, require `>= 850K` KV tokens, a same-stack precision audit, and 500K/750K needle retrieval before retiring [the local patch](patches/nvfp4_kv_cache.py). |

## Next experiments

| Candidate | What changed | Decision |
| --- | --- | --- |
| Target vocabulary projection | [Recipes #240](https://github.com/local-inference-lab/hyperflare-recipes/pull/240) loads native MXFP8 heads. [#40](https://github.com/local-inference-lab/hyperflare-recipes/pull/40) adds conversion for BF16 heads. | Both checkpoints store BF16 heads. The pinned Qwen recipe scopes online conversion to the draft by default. Test the [head-only backport](https://github.com/mxfp0/Qwen4-35B-A3B-NVFP4-RTX-5090/pull/10) on each profile with a KL/JSD/PPL and hard-task audit. Selecting scope `all` would also change other weights. |
| Packed verification | [Recipes #216](https://github.com/local-inference-lab/hyperflare-recipes/pull/216) changes graph coverage and compacts verification logits. | Separate the effect of the 64-graph budget from compact logits. Check memory, single-stream speed, and 8-stream throughput after a fresh export. |
| MXFP8 prefill | [FlashInfer #342](https://github.com/local-inference-lab/flashinfer/pull/342) adds 128×256 SM120 GEMM candidates. | Check the selected tile for the actual GDN and QSA shapes before attributing any prefill gain to this merge. Revisit with the KV writer upgrade. |
| Tether speculative decoding | [Recipes #357](https://github.com/local-inference-lab/hyperflare-recipes/pull/357) is open. It adds a single-GPU drafter that reads the target’s KV and recurrent state instead of keeping a second KV history. Upstream tested it on GB10 (SM121), not RTX 5090 (SM120); its samples do not establish a single-stream win over DFlash2. | After merge, check the recipe’s locked runtime and FlashInfer dependencies before exporting. A/B against DFlash2 on the same target checkpoint and compatible KV format. Check first-token latency, decode rate, acceptance, and total VRAM at `C=1` and `C=8`. Verify partial-rejection and prefix-restore parity, then test image inputs before recommending it for vision. |

## Other recipes

- [JMNI’s Flare package](https://huggingface.co/JMNI-Labs/Qwen4-35B-A3B-FLARE)
  combines QAD weights, NVFP4 PLE and a shared MXFP8 head. Changing all three
  would make it hard to isolate a speed or quality gain.
- [Swift mixed FP8 experts](https://huggingface.co/AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24)
  trade memory for lower reported divergence. The pinned loader lacks the
  mixed format. Check long-context capacity before considering that trade.
- [NInfer’s 5090 results](https://github.com/Neroued/ninfer/blob/master/docs/performance/qwen4-35b-a3b.md)
  make long-context prefill worth investigating. Its retrieval workload and
  server timing differ from our cold chat TTFT. [Basalt](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4)
  also recommends RAM-backed PLE, already enabled here.

## Pinned PRs already in `Dockerfile` (cleanup once merged)

These PRs are merged into our Docker build via pinned SHAs and local
conflict-resolution patches in [patches/](patches/). Once merged into upstream
`main`, [Dockerfile](Dockerfile) can drop the corresponding merge step and
patch file.

| Repo / PR | Status | Pinned in `Dockerfile` as | Local patch to retire |
| --- | --- | --- | --- |
| [NVIDIA/hyperflare-inference#736](https://github.com/NVIDIA/hyperflare-inference/pull/736) — `fix(helios): zero reclaimed VMM-aliased snapshot KV pages before reuse` | Open | `HYPERFLARE_PR736_REV` | [patches/inference_pr736_merge.patch](patches/inference_pr736_merge.patch) |

## Adopted upstream (2026-12-09)

Pins moved to the set that recipes `main` `204cf3d8` locks in `uv.lock`
(Hyperflare `ef77afa6`), except FlashInfer, held at `b3c4a205` (see the `#143` row above):

- Recipes [#202](https://github.com/local-inference-lab/hyperflare-recipes/pull/202)
  merged Dec 9 (`1616f73c`); all its `allow_pinned=True` sites are on `main`, so the
  merge step and `RECIPES_PR202_REV` are gone. Also qwen38
  [#201](https://github.com/local-inference-lab/hyperflare-recipes/pull/201),
  [#211](https://github.com/local-inference-lab/hyperflare-recipes/pull/211) (SM121 fused PLE)
  and [#249](https://github.com/local-inference-lab/hyperflare-recipes/pull/249).
- FlashInfer `b3c4a205` adds [#253](https://github.com/local-inference-lab/flashinfer/pull/253)
  and [#273](https://github.com/local-inference-lab/flashinfer/pull/273) (QSA selection; the
  NVFP4 KV patch is unaffected), MoE fixes [#271](https://github.com/local-inference-lab/flashinfer/pull/271),
  [#280](https://github.com/local-inference-lab/flashinfer/pull/280),
  [#281](https://github.com/local-inference-lab/flashinfer/pull/281),
  [#285](https://github.com/local-inference-lab/flashinfer/pull/285), and
  [#262](https://github.com/local-inference-lab/flashinfer/pull/262), [#264](https://github.com/local-inference-lab/flashinfer/pull/264).
  Not taken with `#143`: [#309](https://github.com/local-inference-lab/flashinfer/pull/309)
  (loads PLE/engram programs at materialization) and test-only `#311`.
- Hyperflare [#867](https://github.com/NVIDIA/hyperflare-inference/pull/867)
  (host-store restore waits), [#852](https://github.com/NVIDIA/hyperflare-inference/pull/852),
  [#854](https://github.com/NVIDIA/hyperflare-inference/pull/854),
  [#862](https://github.com/NVIDIA/hyperflare-inference/pull/862),
  [#834](https://github.com/NVIDIA/hyperflare-inference/pull/834),
  [#846](https://github.com/NVIDIA/hyperflare-inference/pull/846),
  [#890](https://github.com/NVIDIA/hyperflare-inference/pull/890).
  `patches/inference_pr736_merge.patch` was regenerated twice (`#867` and later
  `phase_tests.rs` changes); the resulting diff still equals `#736`'s own 581+/4-.

## Adopted upstream (2026-12-08)

Pins moved to the set that recipes `main` `e7b4549d` locks in `uv.lock`
(FlashInfer `36048656`, Hyperflare `60f01cb2`):

- Recipes [#166](https://github.com/local-inference-lab/hyperflare-recipes/pull/166)
  merged Dec 7 as `739bbe40`, identical to the head we pinned, so its merge step is gone.
  Also [#223](https://github.com/local-inference-lab/hyperflare-recipes/pull/223)
  (compressed-tensors NVFP4 checkpoints; `radixark_ple_scale.py` now accepts its new
  PLE scale shape check), [#226](https://github.com/local-inference-lab/hyperflare-recipes/pull/226)
  (fused MRoPE KV write; its guard only takes FP8/BF16 caches, so the NVFP4 KV path
  keeps the patched write) and [#239](https://github.com/local-inference-lab/hyperflare-recipes/pull/239).
- FlashInfer [#232](https://github.com/local-inference-lab/flashinfer/pull/232)
  (MXFP8 `tma_a16` narrow-M candidates), plus SM120 decode work in
  [#246](https://github.com/local-inference-lab/flashinfer/pull/246),
  [#255](https://github.com/local-inference-lab/flashinfer/pull/255),
  [#233](https://github.com/local-inference-lab/flashinfer/pull/233) and
  [#272](https://github.com/local-inference-lab/flashinfer/pull/272).
- Hyperflare [#715](https://github.com/NVIDIA/hyperflare-inference/pull/715),
  [#726](https://github.com/NVIDIA/hyperflare-inference/pull/726),
  [#849](https://github.com/NVIDIA/hyperflare-inference/pull/849) and
  [#851](https://github.com/NVIDIA/hyperflare-inference/pull/851). PR `#736` now also
  overlaps `runtime.rs`; `patches/inference_pr736_merge.patch` covers it.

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

## Other kernel opportunities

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
  "local-inference-lab/flashinfer:339" \
  "NVIDIA/hyperflare-inference:736" \
  "local-inference-lab/hyperflare-recipes:278" \
  "local-inference-lab/hyperflare-recipes:357"
do
  repo="${spec%%:*}"; pr="${spec##*:}"
  curl -s "https://api.github.com/repos/$repo/pulls/$pr" \
    | python3 -c "import sys,json; p=json.load(sys.stdin); print(f'$repo#{p[\"number\"]:<4} state={p[\"state\"]:<6} merged={str(p[\"merged\"]):<5} mergeable={p.get(\"mergeable\")}  {p[\"title\"]}')"
done
```
