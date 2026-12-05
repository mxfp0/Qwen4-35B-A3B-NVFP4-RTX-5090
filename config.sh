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
# - NVIDIA/hyperflare-inference main (v0.6.2 + PRs #732 FP8 PLE, #734 parallel startup, #742, #746, #749 SM120 H2D fix)
#   + PR #736 (VMM snapshot zeroing)
# - local-inference-lab/hyperflare-recipes PRs #167 (Qwen4-35B), #160 (SM120 fused prefill),
#   #166 (6-way DFlash2 fusion + multimodal M-RoPE), #170 (SM120 PDL decode HC + parallel GDN verify)
# - local-inference-lab/flashinfer fe69d2ee71 (SM120 nvfp4_decode_tc MoE, parallel PDL GDN verify, 4-warp FP8 QSA QK^T)
HYPERFLARE_REPO="https://github.com/NVIDIA/hyperflare-inference.git"
HYPERFLARE_REV="7e8da3b6503e103d7f388d4e15e7f0bd6e1fb91d"
HYPERFLARE_PR736_REV="644d34ddf79097401855fbecdf89aaefb94ae4ef"

RECIPES_REPO="https://github.com/local-inference-lab/hyperflare-recipes.git"
RECIPES_PR167_REV="3b19a3e0f1e3eeaca9f09891a90a267f3245867b"
RECIPES_PR160_REV="08435fcecad3e8ca3d0da571feed043bdf224538"
RECIPES_PR166_REV="1ded66db0beb852855ef7ffde49e85be0892e42c"
RECIPES_PR170_REV="a81105a508abf1e14c3bd4227db6e14bc46f0308"

FLASHINFER_REV="fe69d2ee71ad54f5e49baf80dc58481642381a71"

IMAGE="${IMAGE:-qwen4-hyperflare-rtx5090:v0.6.2-pr736-pr160-pr166-pr170}"
FLARE_CACHE_DIR="${FLARE_CACHE_DIR:-$HOME/.cache/flare-qwen4}"
