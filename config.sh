#!/usr/bin/env bash
MODEL_REPO="RadixArk/Qwen4-35B-A3B-NVFP4"
MODEL_REVISION="7d83fac3c8f038eebf69d6373e332853fb5001a7"
DRAFT_REPO="RadixArk/Qwen4-35B-A3B-Dflash2"
DRAFT_REVISION="cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
MODEL_ID="qwen4-35b-a3b-nvfp4"
MODEL_ROOT="${MODEL_ROOT:-$HOME/models/RadixArk}"
MODEL_DIR="${MODEL_DIR:-$MODEL_ROOT/Qwen4-35B-A3B-NVFP4}"
DRAFT_DIR="${DRAFT_DIR:-$MODEL_ROOT/Qwen4-35B-A3B-Dflash2}"

# Pinned Hyperflare revisions (inspected 2026-12-05):
# - NVIDIA/hyperflare-inference#732 (FP8_E4M3_GLOBAL single-plane PLE)
# - local-inference-lab/hyperflare-recipes#167 (Qwen4-35B-A3B DFlash2 + 32 GiB Blackwell export)
# - local-inference-lab/flashinfer (Qwen4-35B H=2048 HC/MTP + 2:1 GDN head ratio + SM budget fix)
HYPERFLARE_REPO="https://github.com/yatesdr/flare-local-inference.git"
HYPERFLARE_REV="02ba76299910"
RECIPES_REPO="https://github.com/nero-/hyperflare-recipes.git"
RECIPES_REV="3b19a3e0f1e3"
FLASHINFER_REV="6aff33c4a6"

IMAGE="${IMAGE:-qwen4-hyperflare-rtx5090:${HYPERFLARE_REV}-${RECIPES_REV}}"
FLARE_CACHE_DIR="${FLARE_CACHE_DIR:-$HOME/.cache/flare-qwen4}"
