#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"
command -v docker >/dev/null || { echo "[qwen4] Docker is required" >&2; exit 1; }

exec docker build \
  --build-arg "HYPERFLARE_REPO=$HYPERFLARE_REPO" \
  --build-arg "HYPERFLARE_REV=$HYPERFLARE_REV" \
  --build-arg "HYPERFLARE_PR732_REV=$HYPERFLARE_PR732_REV" \
  --build-arg "HYPERFLARE_PR736_REV=$HYPERFLARE_PR736_REV" \
  --build-arg "HYPERFLARE_PR734_REV=$HYPERFLARE_PR734_REV" \
  --build-arg "RECIPES_REPO=$RECIPES_REPO" \
  --build-arg "RECIPES_PR167_REV=$RECIPES_PR167_REV" \
  --build-arg "RECIPES_PR160_REV=$RECIPES_PR160_REV" \
  --build-arg "RECIPES_PR166_REV=$RECIPES_PR166_REV" \
  --build-arg "FLASHINFER_REV=$FLASHINFER_REV" \
  -t "$IMAGE" \
  "$SCRIPT_DIR"
