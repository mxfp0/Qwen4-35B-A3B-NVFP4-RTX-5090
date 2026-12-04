#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"
command -v docker >/dev/null || { echo "[qwen4] Docker is required" >&2; exit 1; }
docker pull "$IMAGE"
docker volume create "$CACHE_VOLUME" >/dev/null
mkdir -p "$MODEL_DIR" "$DRAFT_DIR"
fetch() {
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HUB_DISABLE_XET=1 ${HF_TOKEN:+-e HF_TOKEN} \
    -v "$3:/model" -v "$SCRIPT_DIR/scripts/fetch_model.py:/opt/fetch_model.py:ro" \
    --entrypoint python3 "$IMAGE" -I /opt/fetch_model.py "$1" "$2" /model
}
fetch "$DRAFT_REPO" "$DRAFT_REVISION" "$DRAFT_DIR"
fetch "$MODEL_REPO" "$MODEL_REVISION" "$MODEL_DIR"
echo "[qwen4] installed $MODEL_REPO and $DRAFT_REPO; image $IMAGE"
