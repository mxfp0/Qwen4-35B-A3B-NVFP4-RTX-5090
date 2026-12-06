#!/usr/bin/env bash
MODEL_REPO="JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid"
MODEL_REVISION="423a7ab1f0da3e3d2abbc70b5fa0db4c0c7210e7"
DRAFT_REPO="RadixArk/Qwen4-35B-A3B-Dflash2"
DRAFT_REVISION="cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
MODEL_ID="qwen4-35b-a3b-nvfp4"
MODEL_ROOT="${MODEL_ROOT:-$HOME/models}"
MODEL_DIR="${MODEL_DIR:-$MODEL_ROOT/JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid}"
DRAFT_DIR="${DRAFT_DIR:-$MODEL_ROOT/RadixArk/Qwen4-35B-A3B-Dflash2}"

# Pinned Hyperflare stack (inspected 2026-12-06; same Hyperflare/FlashInfer SHAs as recipes main's uv.lock):
# - NVIDIA/hyperflare-inference main 20560244 (incl. merged #757 cold-admission retry, #759 b12x device constants)
#   + PR #736 (VMM snapshot zeroing)
# - local-inference-lab/hyperflare-recipes main ad286977 (incl. merged #167, #160, #170 as #203, #182)
#   + PR #166 (6-way DFlash2 fusion + multimodal M-RoPE)
# - local-inference-lab/flashinfer main ac91d92a (incl. #236 nvfp4_decode_tc OOB fix, #211 BF16 GEMV split-K)
HYPERFLARE_REPO="https://github.com/NVIDIA/hyperflare-inference.git"
HYPERFLARE_REV="20560244975e772ffc41d9a93ca3fcaf6e8276fd"
HYPERFLARE_PR736_REV="bb64202f99fad460208d372478cb7f27ef715170"

RECIPES_REPO="https://github.com/local-inference-lab/hyperflare-recipes.git"
RECIPES_REV="ad286977fa7c2466c56d0861332a8215991173b7"
RECIPES_PR166_REV="0adbc868ec91c4d034205683116e3d521f8fdac1"

FLASHINFER_REV="ac91d92a8a6d4847cbea724bc20deb42953b9791"

IMAGE="${IMAGE:-qwen4-hyperflare-rtx5090:main-20261206-pr736-pr166}"
FLARE_CACHE_DIR="${FLARE_CACHE_DIR:-$HOME/.cache/flare-qwen4}"
