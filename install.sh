#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"
command -v docker >/dev/null || { echo "[qwen4] Docker is required" >&2; exit 1; }

if [[ "${REBUILD:-0}" == 1 ]] || ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  "$SCRIPT_DIR/build.sh"
fi

mkdir -p "$MODEL_DIR" "$DRAFT_DIR"
fetch() {
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e "HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-0}" ${HF_TOKEN:+-e HF_TOKEN} \
    -v "$3:/model" -v "$SCRIPT_DIR/scripts/fetch_model.py:/opt/fetch_model.py:ro" \
    --entrypoint /opt/hyperflare-recipes/.venv/bin/python "$IMAGE" /opt/fetch_model.py "$1" "$2" /model
}
fetch "$DRAFT_REPO" "$DRAFT_REVISION" "$DRAFT_DIR"
fetch "$MODEL_REPO" "$MODEL_REVISION" "$MODEL_DIR"
case "$SWIFT_MERGE_MODE" in
  attention|calibrated)
    mkdir -p "$SWIFT_DIR"
    fetch "$SWIFT_REPO" "$SWIFT_REVISION" "$SWIFT_DIR"
    ;;
  reverse)
    mkdir -p "$NVIDIA_DIR"
    fetch "$NVIDIA_REPO" "$NVIDIA_REVISION" "$NVIDIA_DIR"
    ;;
esac

if [[ "${CYBER_GLP:-0}" == 1 && -z "${STEERING_SIDECAR:-}" && -z "${STEERING_GGUF:-}" ]]; then
  mkdir -p "$GLP_DIR"
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e "HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-0}" ${HF_TOKEN:+-e HF_TOKEN} \
    -v "$GLP_DIR:/glp" -v "$SCRIPT_DIR/scripts/convert_glp_gguf.py:/opt/convert_glp_gguf.py:ro" \
    --entrypoint /opt/hyperflare-recipes/.venv/bin/python "$IMAGE" /opt/convert_glp_gguf.py \
      --repo "$GLP_REPO" --revision "$GLP_REVISION" --filename "$GLP_FILENAME" \
      --sha256 "$GLP_SHA256" --download-dir /glp --output /glp/qwen4-perlayer-glp.safetensors
fi

if [[ "${SKIP_EXPORT:-0}" != 1 ]]; then
  EXISTING_CORE="$(find "$FLARE_CACHE_DIR/cache/flare/cores" -name model.safetensors -type f -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -n 1 | cut -d' ' -f2- || true)"
  if [[ -z "$EXISTING_CORE" || ${FORCE_EXPORT:-0} == 1 ||
        -n ${STEERING_GGUF:-} || -n ${STEERING_SIDECAR:-} ||
        ( ${CYBER_GLP:-0} == 1 && ( ${QWEN4_PROFILE:-} != swift-mxfp8-glp || -n ${STEERING_DEFAULT:-} ) ) ]]; then
    "$SCRIPT_DIR/export.sh"
  else
    echo "[qwen4] reusing exported core $EXISTING_CORE (set FORCE_EXPORT=1 to re-export)"
  fi
fi

echo "[qwen4] installed $MODEL_REPO and $DRAFT_REPO; image $IMAGE"
if [[ "$QWEN4_PROFILE" != "$DEFAULT_PROFILE" ]]; then
  echo "[qwen4] Use QWEN4_PROFILE=$QWEN4_PROFILE for start and stop. The default is $DEFAULT_PROFILE."
fi
if [[ "${REQUIRES_XHIGH:-0}" == 1 ]]; then
  echo "[qwen4] Send model=${SERVED_MODEL_ID:-$MODEL_ID} reasoning_effort=xhigh in chat requests"
fi
