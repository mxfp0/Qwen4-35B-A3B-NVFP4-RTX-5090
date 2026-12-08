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

# Pinned Hyperflare stack (inspected & verified 2026-12-07, matching recipes main uv.lock):
# - NVIDIA/hyperflare-inference main cb038670 (incl. merged #757, #759, #802, #812, #814, #808)
#   + PR #736 bb64202f (VMM snapshot zeroing, incl. single-GPU Local fix)
# - local-inference-lab/hyperflare-recipes main 25492fac (incl. merged #170 as #203, #182, #164, #206, #209, #215)
#   + PR #166 bd75cd50 (DFlash2 fusion, sparse top-k verify, single-CTA commit, M-RoPE)
#   + PR #202 b111f02f (allow_pinned=True on retired transient fixture/bootstrap pools for #759)
# - local-inference-lab/flashinfer main 2041c6c4 (incl. merged #236, #211, #241, #245 bundle pickling, #249 prep fixes)
#   + patches/nvfp4_kv_cache.py (inline 144-byte Qwen4 QAT NVFP4 QSA KV cache on SM120; KV_FORMAT=nvfp4 default)
HYPERFLARE_REPO="https://github.com/NVIDIA/hyperflare-inference.git"
HYPERFLARE_REV="cb0386701d891ae83058424c77bca632d0fee200"
HYPERFLARE_PR736_REV="bb64202f99fad460208d372478cb7f27ef715170"

RECIPES_REPO="https://github.com/local-inference-lab/hyperflare-recipes.git"
RECIPES_REV="25492fac3a1d117f6a020e5335a6aa1123410da5"
RECIPES_PR166_REV="bd75cd50b8daaf964ccdce830dd995d2c74b8b38"
RECIPES_PR202_REV="b111f02fa6fde14116aa45e14938034dd8f68341"

FLASHINFER_REV="2041c6c49425db9aee9b455a9d70215281b2e4e1"

IMAGE="${IMAGE:-qwen4-hyperflare-rtx5090:main-20261208-nvfp4-kv}"
FLARE_CACHE_DIR="${FLARE_CACHE_DIR:-$HOME/.cache/flare-qwen4}"
