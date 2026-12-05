#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"

GPU="${GPU_UUID:-${GPU:-0}}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-16}"
PREFILL_CHUNK="${PREFILL_CHUNK:-4096}"
AUTOTUNE_EFFORT="${AUTOTUNE_EFFORT:-default}"
DRAFT_HEAD_QUANT="${DRAFT_HEAD_QUANT:-mxfp8}"
FORCE_MOE_A16="${FORCE_MOE_A16:-0}"
SPEC="${SPEC:-dflash2}"
DEFAULT_WORKERS="$(nproc 2>/dev/null || echo 8)"
(( DEFAULT_WORKERS > 12 )) && DEFAULT_WORKERS=12
COMPILE_WORKERS="${COMPILE_WORKERS:-$DEFAULT_WORKERS}"

die() { echo "[qwen4] $*" >&2; exit 1; }
[[ "$GPU" != *,* ]] || die "Export on exactly one GPU"
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "Image $IMAGE missing; run $SCRIPT_DIR/build.sh"
[[ -f "$MODEL_DIR/config.json" ]] || die "Target weights missing at $MODEL_DIR; run $SCRIPT_DIR/install.sh"
[[ "$SPEC" != dflash2 || -f "$DRAFT_DIR/model.safetensors" ]] || die "Draft weights missing at $DRAFT_DIR; run $SCRIPT_DIR/install.sh"

mkdir -p "$FLARE_CACHE_DIR/cache" "$FLARE_CACHE_DIR/config"

EXTRA_EXPORT_ARGS=()
case "$SPEC" in
  dflash2)
    EXTRA_EXPORT_ARGS=(
      --speculative-method dflash2 --mtp-draft-tokens 7 --mtp-only
      --online-mxfp8 --draft-head-quantization "$DRAFT_HEAD_QUANT"
    )
    [[ "$FORCE_MOE_A16" == 1 ]] && EXTRA_EXPORT_ARGS+=(--force-moe-decode-a16)
    ;;
  mtp)
    EXTRA_EXPORT_ARGS=(
      --speculative-method mtp --mtp-draft-tokens 7 --mtp-only
      --mtp-expert-quantization nvfp4 --force-moe-decode-a16
    )
    ;;
  *) die "SPEC must be dflash2 or mtp" ;;
esac

exec docker run --rm --name "qwen4-35b-a3b-export-$$" \
  --gpus "device=$GPU" --ipc=host --shm-size 16g \
  --security-opt seccomp=unconfined --ulimit memlock=-1:-1 \
  -v "$MODEL_DIR:/models/target:ro" \
  -v "$DRAFT_DIR:/models/draft:ro" \
  -v "$FLARE_CACHE_DIR/cache:/root/.cache" \
  -v "$FLARE_CACHE_DIR/config:/root/.config" \
  -v "$SCRIPT_DIR/patches/radixark_ple_scale.py:/opt/patches/radixark_ple_scale.py:ro" \
  -e HF_HUB_OFFLINE=1 -e HF_HUB_DISABLE_XET=1 \
  "$IMAGE" bash -lc '
    set -Eeuo pipefail
    python3 /opt/patches/radixark_ple_scale.py
    HUB_SNAP="/root/.cache/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-Dflash2"
    mkdir -p "$HUB_SNAP/snapshots" "$HUB_SNAP/refs"
    ln -sfn /models/draft "$HUB_SNAP/snapshots/'"$DRAFT_REVISION"'"
    echo "'"$DRAFT_REVISION"'" > "$HUB_SNAP/refs/main"
    exec ignition export /models/target \
      --max-concurrency "'"$MAX_CONCURRENCY"'" \
      --prefill-chunk-size "'"$PREFILL_CHUNK"'" \
      --autotune-effort "'"$AUTOTUNE_EFFORT"'" \
      --compile-workers "'"$COMPILE_WORKERS"'" \
      --gpus 0 \
      "$@"
  ' _ "${EXTRA_EXPORT_ARGS[@]}"
