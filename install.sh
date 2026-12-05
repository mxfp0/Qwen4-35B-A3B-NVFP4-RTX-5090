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
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HUB_DISABLE_XET=1 ${HF_TOKEN:+-e HF_TOKEN} \
    -v "$3:/model" -v "$SCRIPT_DIR/scripts/fetch_model.py:/opt/fetch_model.py:ro" \
    --entrypoint /opt/hyperflare-recipes/.venv/bin/python "$IMAGE" /opt/fetch_model.py "$1" "$2" /model
}
fetch "$DRAFT_REPO" "$DRAFT_REVISION" "$DRAFT_DIR"
fetch "$MODEL_REPO" "$MODEL_REVISION" "$MODEL_DIR"

if [[ "${SKIP_EXPORT:-0}" != 1 ]]; then
  EXISTING_CORE="$(find "$FLARE_CACHE_DIR/cache/flare/cores" -name model.safetensors -type f 2>/dev/null | sort | tail -n 1 || true)"
  if [[ -z "$EXISTING_CORE" || "${FORCE_EXPORT:-0}" == 1 ]]; then
    "$SCRIPT_DIR/export.sh"
  else
    echo "[qwen4] reusing exported core $EXISTING_CORE (set FORCE_EXPORT=1 to re-export)"
  fi
fi

echo "[qwen4] installed $MODEL_REPO and $DRAFT_REPO; image $IMAGE"
