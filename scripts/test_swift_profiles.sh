#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

check_profile() (
  unset PORT MODEL_DIR FLARE_CACHE_DIR
  QWEN4_PROFILE="$1"
  source ./config.sh
  local expected="$2 $3 $4 $5 $HOME/.cache/flare-$1-qwen4"
  local actual="$PORT $MODEL_REPO $SWIFT_MERGE_MODE $MODEL_ID $FLARE_CACHE_DIR"
  if [[ "$actual" != "$expected" ]]; then
    printf '%s expected %s, got %s\n' "$QWEN4_PROFILE" "$expected" "$actual" >&2
    exit 1
  fi
)

nvidia=nvidia/Qwen4-35B-NVFP4
swift=AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6
check_profile nvidia-swift 8050 "$nvidia" attention nvidia-swift-qwen4-35b-nvfp4
check_profile nvidia-swift-mxfp8 8051 "$nvidia" attention nvidia-swift-qwen4-35b-nvfp4-mxfp8
check_profile swift-nvidia-mxfp8 8053 "$swift" reverse swift-nvidia-qwen4-35b-a3b-nvfp4-mxfp8
check_profile nvidia-swift-calibrated-mxfp8 8054 "$nvidia" calibrated nvidia-swift-qwen4-35b-nvfp4-calibrated-mxfp8
check_profile nvidia-swift-calibrated 8055 "$nvidia" calibrated nvidia-swift-qwen4-35b-nvfp4-calibrated

if output=$(QWEN4_PROFILE=nvidia-swift-calibrated-mxfp8 SPEC=mtp bash ./export.sh 2>&1) ||
   [[ "$output" != *'require SPEC=dflash2'* ]]; then
  printf 'Calibrated export should reject MTP before launching Docker. Got %s\n' "$output" >&2
  exit 1
fi
if output=$(QWEN4_PROFILE=nvidia-swift-calibrated-mxfp8 SWIFT_CALIBRATION_DIR=/unused bash ./export.sh 2>&1) ||
   [[ "$output" != *'SWIFT_CALIBRATION_DIR requires the experiment snapshot'* ]]; then
  printf 'Refuse to silently ignore experimental calibration. Got %s\n' "$output" >&2
  exit 1
fi
if output=$(QWEN4_PROFILE=nvidia-swift-calibrated-mxfp8 SWIFT_ATTENTION_WEIGHTS=/unused.safetensors bash ./export.sh 2>&1) ||
   [[ "$output" != *'SWIFT_ATTENTION_WEIGHTS requires an attention-merge profile'* ]]; then
  printf 'Calibrated profile should reject SWIFT_ATTENTION_WEIGHTS. Got %s\n' "$output" >&2
  exit 1
fi
if output=$(QWEN4_PROFILE=nvidia-swift-mxfp8 SWIFT_ATTENTION_WEIGHTS=/nonexistent.safetensors bash ./export.sh 2>&1) ||
   [[ "$output" != *'SWIFT_ATTENTION_WEIGHTS not found'* ]]; then
  printf 'Missing SWIFT_ATTENTION_WEIGHTS file should fail before Docker. Got %s\n' "$output" >&2
  exit 1
fi
printf 'Swift hybrid profile checks passed.\n'
