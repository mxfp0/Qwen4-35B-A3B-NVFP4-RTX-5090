#!/usr/bin/env bash
MODEL_REPO="JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid"
MODEL_REVISION="423a7ab1f0da3e3d2abbc70b5fa0db4c0c7210e7"
DRAFT_REPO="RadixArk/Qwen4-35B-A3B-Dflash2"
DRAFT_REVISION="cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
MODEL_ID="qwen4-35b-a3b-nvfp4"
MODEL_ROOT="${MODEL_ROOT:-$HOME/models}"
MODEL_DIR="${MODEL_DIR:-$MODEL_ROOT/JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid}"
DRAFT_DIR="${DRAFT_DIR:-$MODEL_ROOT/RadixArk/Qwen4-35B-A3B-Dflash2}"

# Pinned Hyperflare stack (inspected & verified 2026-12-06):
# - NVIDIA/hyperflare-inference main 20560244 (incl. merged #757 cold-admission retry, #759 b12x device constants)
#   + PR #736 bb64202f (VMM snapshot zeroing, incl. single-GPU Local fix)
# - local-inference-lab/hyperflare-recipes main ad286977 (incl. merged #167, #160, #170 as #203, #182, staged compile, packed verification)
#   + PR #166 0adbc868 (DFlash2 fusion, sparse top-k verify, single-CTA commit, M-RoPE)
#   + PR #202 a78d2b4c (allow_pinned=True on retired transient fixture/bootstrap pools for #759)
# - local-inference-lab/flashinfer main ac91d92a + PR #245 519d04bb (incl. #236 OOB fix, #211 BF16 GEMV split-K, #241 SM120 MoE PDL, #245 bundle pickling)
HYPERFLARE_REPO="https://github.com/NVIDIA/hyperflare-inference.git"
HYPERFLARE_REV="20560244975e772ffc41d9a93ca3fcaf6e8276fd"
HYPERFLARE_PR736_REV="bb64202f99fad460208d372478cb7f27ef715170"

RECIPES_REPO="https://github.com/local-inference-lab/hyperflare-recipes.git"
RECIPES_REV="ad286977fa7c2466c56d0861332a8215991173b7"
RECIPES_PR166_REV="0adbc868ec91c4d034205683116e3d521f8fdac1"
RECIPES_PR202_REV="a78d2b4c50a99d2b17eaf2910779673b6551300e"

FLASHINFER_REV="519d04bb32ce0dd8e866fc7051c8d4a95b7c94dc"

IMAGE="${IMAGE:-qwen4-hyperflare-rtx5090:main-20261206-pr736-pr166-pr202}"
FLARE_CACHE_DIR="${FLARE_CACHE_DIR:-$HOME/.cache/flare-qwen4}"
