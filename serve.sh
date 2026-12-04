#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"
PORT="${PORT:-8041}"
SERVED_MODEL_ID="${SERVED_MODEL_ID:-$MODEL_ID}"
GPU="${GPU_UUID:-${GPU:-0}}"
BIND_ADDRESS="${BIND_ADDRESS:-127.0.0.1}"
die() { echo "[qwen4] $*" >&2; exit 1; }

[[ "$GPU" != *,* ]] || die "Serve on exactly one GPU"
for DIR_REV in "$MODEL_DIR:$MODEL_REVISION" "$DRAFT_DIR:$DRAFT_REVISION"; do
  [[ "$(cat "${DIR_REV%:*}/.installed-revision" 2>/dev/null)" == "${DIR_REV##*:}" ]] \
    || die "Run $SCRIPT_DIR/install.sh first"
done
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "Image $IMAGE is missing; run $SCRIPT_DIR/install.sh"
# A SIGKILLed docker client leaves its container running and holding the GPU.
while read -r NAME CLIENT_PID; do
  [[ -n "$NAME" ]] || continue
  ps -o args= -p "$CLIENT_PID" 2>/dev/null | grep -qF -- "--name $NAME " || docker rm -f "$NAME" >/dev/null
done < <(docker ps -a --filter "label=qwen4.port=$PORT" --format '{{.Names}} {{.Label "qwen4.client-pid"}}')
if curl -sf --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null; then
  die "Port $PORT is occupied by another server"
fi
for ((ATTEMPT=0; ATTEMPT<=30; ATTEMPT++)); do
  FREE_MIB="$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
  [[ "$FREE_MIB" -ge "${MIN_FREE_MIB:-31000}" ]] && break
  (( ATTEMPT < 30 )) || die "Insufficient free VRAM on GPU $GPU ($FREE_MIB MiB)"
  sleep 1
done

ARGS=(serve --model-path /models/target --served-model-name "$SERVED_MODEL_ID"
  --trust-remote-code --tp 1 --host 0.0.0.0 --port 30000
  --qsa-indexer-dtype fp8_e4m3
  --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer
  --mamba-ssm-dtype bfloat16 --ple-offload-embedding
  --mem-fraction-static "${MEM_FRACTION:-0.91}"
  --max-running-requests "${MAX_RUNNING_REQUESTS:-1}"
  --context-length "${CONTEXT_LENGTH:-262144}"
  --chunked-prefill-size "${PREFILL_CHUNK:-1024}"
  --cuda-graph-backend-prefill disabled
  --kv-cache-dtype "${KV_CACHE_DTYPE:-fp8_e4m3}"
  --mamba-radix-cache-strategy "${MAMBA_STRATEGY:-extra_buffer}"
  --reasoning-parser qwen4 --tool-call-parser qwen4 --enable-metrics --enable-cache-report)
ARGS+=(--max-mamba-cache-size "${MAMBA_CACHE_SIZE:-5}")
ARGS+=(--max-total-tokens "${MAX_TOTAL_TOKENS:-262144}")
# --language-model-only rejects Qwen4, but the model honours the config flag and skips the vision tower.
[[ "${VISION:-0}" == 1 ]] || ARGS+=(--disable-multimodal --json-model-override-args '{"language_model_only": true}')
case "${SPEC:-dflash}" in
  dflash) ARGS+=(--speculative-algorithm DFLASH --speculative-draft-model-path /models/draft
    --speculative-dflash-block-size 8 --speculative-draft-kv-cache-dtype "${DRAFT_KV_CACHE_DTYPE:-fp8_e4m3}"
    --speculative-use-block-verification) ;;
  mtp) ARGS+=(--speculative-algorithm NEXTN --speculative-num-steps 3
    --speculative-eagle-topk 1 --speculative-num-draft-tokens 4) ;;
  none) ;;
  *) die "SPEC must be dflash, mtp or none" ;;
esac

ENTRY=(--entrypoint sglang "$IMAGE")
if [[ "${RESPONSE_METRICS:-0}" == 1 ]]; then
  ENTRY=(-v "$SCRIPT_DIR/scripts/response_metrics.py:/opt/response_metrics.py:ro" --entrypoint bash "$IMAGE"
    -c 'python3 /opt/response_metrics.py && exec sglang "$@"' sglang)
fi

# exec keeps this PID for the docker client, so stop.sh can find qwen4-35b-a3b-$PORT-$PID.
exec docker run --rm --name "qwen4-35b-a3b-$PORT-$$" \
  --label "qwen4.port=$PORT" --label "qwen4.client-pid=$$" \
  --gpus "device=$GPU" --ipc=host --shm-size 16g -p "$BIND_ADDRESS:$PORT:30000" \
  -v "$MODEL_DIR:/models/target:ro" -v "$DRAFT_DIR:/models/draft:ro" -v "$CACHE_VOLUME:/root/.cache" \
  -e HF_HUB_OFFLINE=1 -e SGLANG_DISABLE_REQUEST_LOGGING=1 \
  "${ENTRY[@]}" "${ARGS[@]}"
