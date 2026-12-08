#!/usr/bin/env bash
MODEL_REPO="JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid"
MODEL_REVISION="423a7ab1f0da3e3d2abbc70b5fa0db4c0c7210e7"
DRAFT_REPO="RadixArk/Qwen4-35B-A3B-Dflash2"
DRAFT_REVISION="cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
MODEL_ID="qwen4-35b-a3b-nvfp4"
MODEL_ROOT="${MODEL_ROOT:-$HOME/models}"
MODEL_DIR="${MODEL_DIR:-$MODEL_ROOT/JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid}"
DRAFT_DIR="${DRAFT_DIR:-$MODEL_ROOT/RadixArk/Qwen4-35B-A3B-Dflash2}"

# Optional GLP v1 post-layer residual steering extra (opt-in via CYBER_GLP=1)
GLP_REPO="msuiche/qwen4-cyber"
GLP_REVISION="836f9dc90e8d3d0fa4fc175c1a631360cec4bdc4"
GLP_FILENAME="qwen4-perlayer-glp.gguf"
GLP_SHA256="601c1809d58cf3c95bf5170c631b389eb659171aaafbb65fd8057bf99ccc7f7e"
GLP_DIR="${GLP_DIR:-$MODEL_ROOT/msuiche/qwen4-cyber}"

# Pinned Hyperflare stack (inspected 2026-12-08, matching recipes main uv.lock):
# - NVIDIA/hyperflare-inference main 60f01cb2 (incl. merged #812, #814, #715, #726, #849, #851)
#   + PR #736 bb64202f (VMM snapshot zeroing, incl. single-GPU Local fix)
# - local-inference-lab/hyperflare-recipes main e7b4549d (incl. merged #166 DFlash2 fusion, #206, #223, #226, #239)
#   + PR #202 edf9e3da (allow_pinned=True on retired transient fixture/bootstrap pools for #759)
# - local-inference-lab/flashinfer main 36048656 (incl. merged #232 MXFP8 tma_a16, #245, #246, #255, #272 SM120 decode)
#   + patches/nvfp4_kv_cache.py (inline 144-byte Qwen4 QAT NVFP4 QSA KV cache on SM120; KV_FORMAT=nvfp4 default)
HYPERFLARE_REPO="https://github.com/NVIDIA/hyperflare-inference.git"
HYPERFLARE_REV="60f01cb276c7ddaba8087793cd1f1c4dd4b84e6a"
HYPERFLARE_PR736_REV="bb64202f99fad460208d372478cb7f27ef715170"

RECIPES_REPO="https://github.com/local-inference-lab/hyperflare-recipes.git"
RECIPES_REV="e7b4549d50f5659943984bfd8c52559b7cdeb907"
RECIPES_PR202_REV="edf9e3dad00b93facc254b92f181cb73a5138bc3"

FLASHINFER_REV="36048656e1ba94e32ddc4fb8c7d52a1a678da2e2"

IMAGE="${IMAGE:-qwen4-hyperflare-rtx5090:main-20261208b-nvfp4-kv}"
FLARE_CACHE_DIR="${FLARE_CACHE_DIR:-$HOME/.cache/flare-qwen4}"
