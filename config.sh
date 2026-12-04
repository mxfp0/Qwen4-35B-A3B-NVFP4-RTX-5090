#!/usr/bin/env bash
MODEL_REPO="RadixArk/Qwen4-35B-A3B-NVFP4"
MODEL_REVISION="7d83fac3c8f038eebf69d6373e332853fb5001a7"
DRAFT_REPO="RadixArk/Qwen4-35B-A3B-Dflash2"
DRAFT_REVISION="cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
MODEL_ID="qwen4-35b-a3b-nvfp4"
MODEL_ROOT="${MODEL_ROOT:-$HOME/models/RadixArk}"
MODEL_DIR="${MODEL_DIR:-$MODEL_ROOT/Qwen4-35B-A3B-NVFP4}"
DRAFT_DIR="${DRAFT_DIR:-$MODEL_ROOT/Qwen4-35B-A3B-Dflash2}"
# lmsysorg/sglang:qwen4 amd64 manifest, inspected 2026-12-04.
IMAGE="lmsysorg/sglang@sha256:1a2931d9cb1e2815cc08b05b9c92a83a0e319ccf9519514dc31ccb2affc8165f"
CACHE_VOLUME="${CACHE_VOLUME:-qwen4-35b-a3b-cache}"
