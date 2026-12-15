#!/usr/bin/env bash
case "${QWEN4_PROFILE:-jmni}" in
  jmni)
    MODEL_REPO="JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid"
    MODEL_REVISION="423a7ab1f0da3e3d2abbc70b5fa0db4c0c7210e7"
    MODEL_ID="qwen4-35b-a3b-nvfp4"
    FLARE_CACHE_DIR="${FLARE_CACHE_DIR:-$HOME/.cache/flare-qwen4}"
    PORT="${PORT:-8041}"
    ;;
  nvidia)
    MODEL_REPO="nvidia/Qwen4-35B-NVFP4"
    MODEL_REVISION="8e5a3e908c39c939720386f56dccabdcc4da79d1"
    MODEL_ID="nvidia-qwen4-35b-nvfp4"
    FLARE_CACHE_DIR="${FLARE_CACHE_DIR:-$HOME/.cache/flare-nvidia-qwen4}"
    PORT="${PORT:-8049}"
    ;;
  swift|swift-mxfp8|swift-mxfp8-glp)
    MODEL_REPO="AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6"
    MODEL_REVISION="d2c6c8247b3f24f76fe19ed5aec0163b42a4b06b"
    MODEL_ID="swift-qwen4-35b-a3b-nvfp4"
    if [[ $QWEN4_PROFILE == swift-mxfp8-glp ]]; then
      CYBER_GLP=1
      MODEL_ID+="-mxfp8-glp"
      FLARE_CACHE_DIR="${FLARE_CACHE_DIR:-$HOME/.cache/flare-swift-qwen4-mxfp8-glp}"
      PORT="${PORT:-8048}"
    elif [[ $QWEN4_PROFILE == swift-mxfp8 ]]; then
      MODEL_ID+="-mxfp8"
      FLARE_CACHE_DIR="${FLARE_CACHE_DIR:-$HOME/.cache/flare-swift-qwen4-mxfp8}"
      PORT="${PORT:-8047}"
    else
      FLARE_CACHE_DIR="${FLARE_CACHE_DIR:-$HOME/.cache/flare-swift-qwen4}"
      PORT="${PORT:-8046}"
    fi
    ;;
  *) echo "Unknown QWEN4_PROFILE: $QWEN4_PROFILE" >&2; exit 1 ;;
esac
DRAFT_REPO="RadixArk/Qwen4-35B-A3B-Dflash2"
DRAFT_REVISION="cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
MODEL_ROOT="${MODEL_ROOT:-$HOME/models}"
MODEL_DIR="${MODEL_DIR:-$MODEL_ROOT/$MODEL_REPO}"
DRAFT_DIR="${DRAFT_DIR:-$MODEL_ROOT/$DRAFT_REPO}"

# Optional GLP v1 post-layer residual steering extra (opt-in via CYBER_GLP=1)
GLP_REPO="msuiche/Qwen4-35B-A3B-msuiche-cyber-GLP-L39"
GLP_REVISION="d1a5dea6131c7b7766603cb7d9e406b2227bf9f6"
GLP_FILENAME="qwen4-perlayer-glp.gguf"
GLP_SHA256="601c1809d58cf3c95bf5170c631b389eb659171aaafbb65fd8057bf99ccc7f7e"
GLP_DIR="${GLP_DIR:-$MODEL_ROOT/msuiche/qwen4-cyber}"

# Pinned Hyperflare stack (2026-12-09 recipe pins, 2026-12-13 server backport):
# - NVIDIA/hyperflare-inference main ef77afa6 (incl. merged #715, #726, #849, #851, #852, #854, #862, #867, #834, #846, #890)
#   + PR #736 bb64202f (VMM snapshot zeroing, incl. single-GPU Local fix)
#   + PR #982 ecf60177 (strict Qwen4 function calls, Rust server only)
# - local-inference-lab/hyperflare-recipes main 204cf3d8 (incl. merged #166 DFlash2 fusion, #206, #223, #226, #239, #202, #201, #211, #249)
# - local-inference-lab/flashinfer main b3c4a205 (incl. #253 and #273 QSA, MoE fixes #271/#280/#281/#285; held before #143,
#   whose paged KV writer rewrite breaks patches/nvfp4_kv_cache.py; recipes locks ffd10929)
#   + patches/nvfp4_kv_cache.py (inline 144-byte Qwen4 QAT NVFP4 QSA KV cache on SM120; KV_FORMAT=nvfp4 default)
HYPERFLARE_REPO="https://github.com/NVIDIA/hyperflare-inference.git"
HYPERFLARE_REV="ef77afa6d5269b81b3f82ff317fa18504bedaaaa"
HYPERFLARE_PR736_REV="bb64202f99fad460208d372478cb7f27ef715170"

RECIPES_REPO="https://github.com/local-inference-lab/hyperflare-recipes.git"
RECIPES_REV="204cf3d8f146fe9c42e8b2b49ca74eab42337f1d"

FLASHINFER_REV="b3c4a205554e81952b4d59ef9db49eb1fa9e22be"

IMAGE="${IMAGE:-qwen4-hyperflare-rtx5090:main-20261213-strict-tools}"
