# Validation, December 11, 2026

BF16 vs. MXFP8 target `lm_head` (`TARGET_HEAD_QUANT=mxfp8`) on the RTX 5090. Same pins as [2026-12-10](../2026-12-10/README.md), `C=8`, NVFP4 KV.

| Side | Core | Image |
| --- | --- | --- |
| Reference (BF16 head) | `gb202-tp1-202612101732` (v8) | `qwen4-hyperflare-rtx5090:main-20261209-nvfp4-kv` |
| Candidate (MXFP8 head) | `gb202-tp1-202612111418` | PR image with `patches/recipes_target_head_mxfp8.patch` |

The two cores come from separate exports, so kernel autotune ran twice (`2,307` vs. `2,302` kernels).

## Memory and speed (`bench/`)

- **Memory:** weights loaded `24.20 -> 23.25 GiB`, KV tokens `997,568 -> 1,157,760` (`+16.1%`), resident VRAM `32,010 -> 32,020 MiB`.
- **Soaked `T=0` step time** (median of 5, reference measured before and after the candidate, `ref-bf16-head` and `ref-bf16-head-aba`): prose `5.72 / 5.69 -> 5.53 ms`, code `6.15 / 6.20 -> 5.90 ms`, math `6.17 / 6.17 -> 5.88 ms` (`-3.0% / -4.4% / -4.6%`).
- **Coding-agent decode, pooled:** `475 / 463 -> 489 tok/s`. Concurrency sits inside the reference's own spread; prefill is unchanged.
- **Candidate serving qualification:** smoke `7/7`, tool/code `10/10`, needle `9/9` plus `3/3` up to `900K`, stress passes with flat VRAM, GSM8K-200 `197/200`.

## Quality (`precision-audit/`, `head-quality/`)

The server is not reproducible at `T=0`: identical cold prompts on two fresh servers gave `0/180` identical top-20 logprob sets, and one core audited against itself shows KL `~0.07` and top-1 agreement `~92%` (`precision-audit/pairwise_matrix.json`). The comparison therefore averages many runs: two alternated server sessions per side, each with 12 teacher-forced and greedy runs, 4 hard-suite runs and one full GSM8K pass. Intervals are 95% bootstraps.

| Metric | BF16 head | MXFP8 head | Difference |
| --- | --- | --- | --- |
| Next-token accuracy vs. ground truth (29 runs x 1,350 positions) | `76.13%` | `76.16%` | `+0.04 pt` (`-0.20` to `+0.27`) |
| Perplexity vs. ground truth | | | `-0.48%` (`-1.01` to `+0.06`) |
| 260-task hard suite, mean of 11 runs | `240.55` | `240.45` | `-0.09 +- 1.56` tasks |
| GSM8K, 1,319 x 2 | `97.42%` | `97.50%` | `+0.08 pt` (`-0.38` to `+0.49`) |

- Two sessions of the same core differ by about `+-0.6%` perplexity, so the perplexity difference is not a gain.
- Shift attributable to the head (cross-side vs. same-side session pairs, `head-quality/pair_*.json`): KL between averaged distributions `0.0025` vs. `0.0008`; systematic top-1 logprob shift `0.060` vs. `0.051` RMS; top-1 token distribution shift `0.21 pt` vs. `0.17 pt`. One run's top-1 logprob noise is `0.22` nats SD.
- The production MXFP8 conversion has `2.66%` relative weight error on this head (`head-quality/head_weight_error_production_gpu.json`); the target head runs with BF16 activations.
- Open points: AIME `2024-I-3` passes `11/11` on BF16 and `7/11` on MXFP8, and the MXFP8 hard-suite spread is wider (SD `4.7` vs. `2.3` tasks) at the same mean.
- Not covered: long agent sessions, non-English text, sampling at `T>0`.

## Files

- `bench/`: raw perf and qualification JSONs for both sides.
- `precision-audit/`: per-run summaries of the first three audits per side and the pairwise drift matrix.
- `head-quality/pooled.json`: all runs pooled. `pair_*.json`: one file per session pair. `gsm8k/`: per-problem pass vectors.
- `head-quality/tools/`: `sess.sh` (one server session), `multirun.py` (analysis), `det_probe.py` (reproducibility probe), `head_weight_error.py` and `prod_check.py` (conversion error), `gguf_head.py` (reads tensor types from a remote GGUF header). `sess.sh` and `multirun.py` need the `llm-precision-audit` scripts.
