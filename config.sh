#!/usr/bin/env bash
MODEL_REPO="JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid"
MODEL_REVISION="423a7ab1f0da3e3d2abbc70b5fa0db4c0c7210e7"
DRAFT_REPO="RadixArk/Qwen4-35B-A3B-Dflash2"
DRAFT_REVISION="cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
MODEL_ID="qwen4-35b-a3b-nvfp4"
MODEL_ROOT="${MODEL_ROOT:-$HOME/models}"
MODEL_DIR="${MODEL_DIR:-$MODEL_ROOT/JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid}"
DRAFT_DIR="${DRAFT_DIR:-$MODEL_ROOT/RadixArk/Qwen4-35B-A3B-Dflash2}"

# Pinned Hyperflare stack (inspected 2026-12-05):
# - NVIDIA/hyperflare-inference v0.6.1 + PRs #732 (FP8 PLE), #736 (VMM snapshot zeroing), #734 (parallel startup)
# - local-inference-lab/hyperflare-recipes PRs #167 (Qwen4-35B), #160 (SM120 fused prefill), #166 (6-way DFlash2 fusion)
# - local-inference-lab/flashinfer 3c5c7b1488 (Qwen4-35B SM120 kernels)
HYPERFLARE_REPO="https://github.com/NVIDIA/hyperflare-inference.git"
HYPERFLARE_REV="f46a99220a4895f1089731ef18807e69d5f4ede2"
HYPERFLARE_PR732_REV="02ba76299910cca20265e4d78562879f877ab239"
HYPERFLARE_PR736_REV="500b7746f7f514adce221d32bf9995a658632973"
HYPERFLARE_PR734_REV="b7bd3fa9032f4ee306f0995495ed6dd463818ada"

RECIPES_REPO="https://github.com/local-inference-lab/hyperflare-recipes.git"
RECIPES_PR167_REV="3b19a3e0f1e3eeaca9f09891a90a267f3245867b"
RECIPES_PR160_REV="08435fcecad3e8ca3d0da571feed043bdf224538"
RECIPES_PR166_REV="aa5e809bad1b9d24e1446a62f04be111e5b74ca2"

FLASHINFER_REV="3c5c7b1488"

IMAGE="${IMAGE:-qwen4-hyperflare-rtx5090:v0.6.1-pr732-pr160-pr166}"
FLARE_CACHE_DIR="${FLARE_CACHE_DIR:-$HOME/.cache/flare-qwen4}"
