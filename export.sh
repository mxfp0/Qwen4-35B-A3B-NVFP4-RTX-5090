#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"

GPU="${GPU_UUID:-${GPU:-0}}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-8}"
PREFILL_CHUNK="${PREFILL_CHUNK:-4096}"
AUTOTUNE_EFFORT="${AUTOTUNE_EFFORT:-default}"
DRAFT_HEAD_QUANT="${DRAFT_HEAD_QUANT:-mxfp8}"
FORCE_MOE_A16="${FORCE_MOE_A16:-0}"
KV_FORMAT="${KV_FORMAT:-nvfp4}"
SPEC="${SPEC:-dflash2}"
CYBER_GLP="${CYBER_GLP:-0}"
STEERING_DEFAULT="${STEERING_DEFAULT:-0.5}"
STEERING_GGUF="${STEERING_GGUF:-}"
STEERING_SIDECAR="${STEERING_SIDECAR:-}"
DEFAULT_WORKERS="$(nproc 2>/dev/null || echo 8)"
(( DEFAULT_WORKERS > 12 )) && DEFAULT_WORKERS=12
COMPILE_WORKERS="${COMPILE_WORKERS:-$DEFAULT_WORKERS}"

die() { echo "[qwen4] $*" >&2; exit 1; }
if [[ -n ${SWIFT_CALIBRATION_DIR:-} ]]; then
  [[ ${QWEN4_PROFILE:-} == nvidia-swift-calibrated-mxfp8 ]] ||
    die "SWIFT_CALIBRATION_DIR requires nvidia-swift-calibrated-mxfp8"
  [[ $FLARE_CACHE_DIR != "$HOME/.cache/flare-$QWEN4_PROFILE-qwen4" && ! -e "$FLARE_CACHE_DIR/cache/flare/cores" ]] ||
    die "Use a fresh FLARE_CACHE_DIR for experimental calibration"
fi
[[ "$GPU" != *,* ]] || die "Export on exactly one GPU"
if [[ ${QWEN4_PROFILE:-} == swift* && ( $SPEC != dflash2 || $FORCE_MOE_A16 != 0 ) ]]; then
  die "Swift already uses W4A16 experts. Use SPEC=dflash2 and FORCE_MOE_A16=0."
fi
if [[ -n "$SWIFT_MERGE_MODE" && "$SPEC" != dflash2 ]]; then
  die "The NVIDIA/Swift profiles require SPEC=dflash2."
fi
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "Image $IMAGE missing; run $SCRIPT_DIR/build.sh"
[[ -f "$MODEL_DIR/config.json" ]] || die "Target weights missing at $MODEL_DIR; run $SCRIPT_DIR/install.sh"
[[ "$SPEC" != dflash2 || -f "$DRAFT_DIR/model.safetensors" ]] || die "Draft weights missing at $DRAFT_DIR; run $SCRIPT_DIR/install.sh"

if [[ -n "$SWIFT_MERGE_MODE" ]]; then
  if [[ "$SWIFT_MERGE_MODE" == reverse ]]; then
    NVIDIA_INPUT="$NVIDIA_DIR"
    SWIFT_INPUT="$MODEL_DIR"
  else
    NVIDIA_INPUT="$MODEL_DIR"
    SWIFT_INPUT="$SWIFT_DIR"
  fi
  check_revision() {
    local marker="$1/.installed-revision"
    [[ -f "$marker" && $(< "$marker") == "$2" ]] ||
      die "Expected revision $2 at $1. Run QWEN4_PROFILE=$QWEN4_PROFILE $SCRIPT_DIR/install.sh."
  }
  check_revision "$NVIDIA_INPUT" "$NVIDIA_REVISION"
  check_revision "$SWIFT_INPUT" "$SWIFT_REVISION"
  check_revision "$DRAFT_DIR" "$DRAFT_REVISION"
fi

mkdir -p "$FLARE_CACHE_DIR/cache" "$FLARE_CACHE_DIR/config"

RESOLVED_SIDECAR=""
if [[ -n "$STEERING_SIDECAR" ]]; then
  [[ -f "$STEERING_SIDECAR" ]] || die "STEERING_SIDECAR not found: $STEERING_SIDECAR"
  RESOLVED_SIDECAR="$(realpath "$STEERING_SIDECAR")"
elif [[ -n "$STEERING_GGUF" ]]; then
  [[ -f "$STEERING_GGUF" ]] || die "STEERING_GGUF not found: $STEERING_GGUF"
  GGUF_ABS="$(realpath "$STEERING_GGUF")"
  mkdir -p "$FLARE_CACHE_DIR/steering"
  OUT_NAME="$(basename "${GGUF_ABS%.gguf}").safetensors"
  RESOLVED_SIDECAR="$FLARE_CACHE_DIR/steering/$OUT_NAME"
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$GGUF_ABS:/in/vector.gguf:ro" \
    -v "$FLARE_CACHE_DIR/steering:/out" \
    -v "$SCRIPT_DIR/scripts/convert_glp_gguf.py:/opt/convert_glp_gguf.py:ro" \
    --entrypoint /opt/hyperflare-recipes/.venv/bin/python "$IMAGE" /opt/convert_glp_gguf.py \
      --gguf /in/vector.gguf --output "/out/$OUT_NAME"
elif [[ "$CYBER_GLP" == 1 ]]; then
  mkdir -p "$GLP_DIR"
  RESOLVED_SIDECAR="$GLP_DIR/qwen4-perlayer-glp.safetensors"
  if [[ ! -f "$RESOLVED_SIDECAR" ]]; then
    docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HUB_DISABLE_XET=1 ${HF_TOKEN:+-e HF_TOKEN} \
      -v "$GLP_DIR:/glp" \
      -v "$SCRIPT_DIR/scripts/convert_glp_gguf.py:/opt/convert_glp_gguf.py:ro" \
      --entrypoint /opt/hyperflare-recipes/.venv/bin/python "$IMAGE" /opt/convert_glp_gguf.py \
        --repo "$GLP_REPO" --revision "$GLP_REVISION" --filename "$GLP_FILENAME" \
        --sha256 "$GLP_SHA256" --download-dir /glp --output /glp/qwen4-perlayer-glp.safetensors
  fi
fi

EXTRA_EXPORT_ARGS=()
case "$SPEC" in
  dflash2)
    EXTRA_EXPORT_ARGS=(
      --speculative-method dflash2 --mtp-draft-tokens 7
      --online-mxfp8 --draft-head-quantization "$DRAFT_HEAD_QUANT"
    )
    [[ "$FORCE_MOE_A16" == 1 ]] && EXTRA_EXPORT_ARGS+=(--force-moe-decode-a16)
    ;;
  mtp)
    EXTRA_EXPORT_ARGS=(
      --speculative-method mtp --mtp-draft-tokens 7
      --mtp-expert-quantization nvfp4 --force-moe-decode-a16
    )
    ;;
  *) die "SPEC must be dflash2 or mtp" ;;
esac

DOCKER_STEERING_ARGS=()
if [[ -n "$RESOLVED_SIDECAR" ]]; then
  DOCKER_STEERING_ARGS=(
    -v "$RESOLVED_SIDECAR:/models/steering.safetensors:ro"
    -v "$SCRIPT_DIR/patches/glp_residual_steering.py:/opt/patches/glp_residual_steering.py:ro"
    -e "STEERING_DEFAULT=$STEERING_DEFAULT"
    -e "ENABLE_GLP_STEERING=1"
  )
  EXTRA_EXPORT_ARGS+=(--steering-sidecar /models/steering.safetensors)
fi

DOCKER_CACHE_ARGS=()
if [[ -n ${FLARE_KERNEL_DIR:-} ]]; then
  mkdir -p "$FLARE_KERNEL_DIR"
  DOCKER_CACHE_ARGS=(-v "$(realpath "$FLARE_KERNEL_DIR"):/root/.cache/flare/kernels")
fi

DOCKER_SWIFT_ARGS=()
DOCKER_RUN=(exec docker run)
if [[ -n "$SWIFT_MERGE_MODE" ]]; then
  DOCKER_RUN=(docker run)
  SWIFT_OVERLAY="$(mktemp -d "${TMPDIR:-/tmp}/qwen4-swift.XXXXXXXX")"
  trap 'rm -rf -- "$SWIFT_OVERLAY"' EXIT
  if [[ -n ${SWIFT_CALIBRATION_DIR:-} ]]; then
    CUDA_VISIBLE_DEVICES="$GPU" "${CALIBRATION_PYTHON:-python3}" "$SCRIPT_DIR/scripts/recalibrate_swift.py" \
      --nvidia "$NVIDIA_INPUT" --swift "$SWIFT_INPUT" --output "$SWIFT_OVERLAY" \
      --samples "$SWIFT_CALIBRATION_DIR"
  else
    python3 "$SCRIPT_DIR/scripts/merge_swift.py" --nvidia "$NVIDIA_INPUT" --swift "$SWIFT_INPUT" \
      --output "$SWIFT_OVERLAY" --mode "$SWIFT_MERGE_MODE"
  fi
  for shard in "$SWIFT_OVERLAY"/*.safetensors; do
    name="${shard##*/}"
    [[ -f "$shard" && -f "$MODEL_DIR/$name" ]] || die "Invalid Swift overlay shard: $name"
    DOCKER_SWIFT_ARGS+=(-v "$shard:/models/target/$name:ro")
  done
fi

"${DOCKER_RUN[@]}" --rm --name "qwen4-35b-a3b-export-$$" \
  --gpus "device=$GPU" --ipc=host --shm-size 16g \
  --security-opt seccomp=unconfined --ulimit memlock=-1:-1 \
  -v "$MODEL_DIR:/models/target:ro" \
  "${DOCKER_SWIFT_ARGS[@]}" \
  -v "$DRAFT_DIR:/models/draft:ro" \
  -v "$FLARE_CACHE_DIR/cache:/root/.cache" \
  -v "$FLARE_CACHE_DIR/config:/root/.config" \
  "${DOCKER_CACHE_ARGS[@]}" \
  -v "$SCRIPT_DIR/patches/radixark_ple_scale.py:/opt/patches/radixark_ple_scale.py:ro" \
  -v "$SCRIPT_DIR/patches/swift_mxfp8.patch:/opt/patches/swift_mxfp8.patch:ro" \
  -e QWEN4_PROFILE="${QWEN4_PROFILE:-jmni}" \
  "${DOCKER_STEERING_ARGS[@]}" \
  -e HF_HUB_OFFLINE=1 -e HF_HUB_DISABLE_XET=1 -e PYTHONFAULTHANDLER=1 -e QWEN4_KV_FORMAT="$KV_FORMAT" \
  "$IMAGE" bash -lc '
    set -Eeuo pipefail
    python3 /opt/patches/radixark_ple_scale.py
    if [[ "$QWEN4_PROFILE" == *-mxfp8 || "$QWEN4_PROFILE" == swift-mxfp8-glp ]]; then
      patch --fuzz=0 -p1 < /opt/patches/swift_mxfp8.patch
    fi
    if [[ "${ENABLE_GLP_STEERING:-0}" == 1 ]]; then
      python3 /opt/patches/glp_residual_steering.py
    fi
    HUB_SNAP="/root/.cache/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-Dflash2"
    mkdir -p "$HUB_SNAP/snapshots" "$HUB_SNAP/refs"
    ln -sfn /models/draft "$HUB_SNAP/snapshots/'"$DRAFT_REVISION"'"
    echo "'"$DRAFT_REVISION"'" > "$HUB_SNAP/refs/main"
    EXPORT_CMD=(
      ignition export /models/target
      --max-concurrency "'"$MAX_CONCURRENCY"'"
      --prefill-chunk-size "'"$PREFILL_CHUNK"'"
      --autotune-effort "'"$AUTOTUNE_EFFORT"'"
      --compile-workers "'"$COMPILE_WORKERS"'"
      --gpus 0
      "$@"
    )
    set +e
    "${EXPORT_CMD[@]}"
    RC=$?
    set -e
    if [[ "$RC" -eq 139 ]]; then
      echo "[qwen4] ignition export exited 139 after cold compile; retrying once from cached forwards..." >&2
      exec "${EXPORT_CMD[@]}"
    fi
    exit "$RC"
  ' _ "${EXTRA_EXPORT_ARGS[@]}"
