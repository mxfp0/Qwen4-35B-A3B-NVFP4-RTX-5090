#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"

SERVED_MODEL_ID="${SERVED_MODEL_ID:-$MODEL_ID}"
GPU="${GPU_UUID:-${GPU:-0}}"
BIND_ADDRESS="${BIND_ADDRESS:-127.0.0.1}"
PLE_STORAGE="${PLE_STORAGE:-ram}"
PREFIX_CACHE_MEM="${PREFIX_CACHE_MEM:-32G}"
KV_COMPRESSION="${KV_COMPRESSION:-cpu}"
SCHEDULER_POLICY="${SCHEDULER_POLICY:-balanced}"
AUTO_TRUST_LOCAL_DEV="${AUTO_TRUST_LOCAL_DEV:-1}"
RESPONSE_METRICS="${RESPONSE_METRICS:-0}"

die() { echo "[qwen4] $*" >&2; exit 1; }
[[ "$GPU" != *,* ]] || die "Serve on exactly one GPU"
INSTALL="QWEN4_PROFILE=${QWEN4_PROFILE:-jmni} $SCRIPT_DIR/install.sh"
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "Image $IMAGE missing. Run $INSTALL"

CORE_REL="${CORE_PATH:-}"
if [[ -z "$CORE_REL" ]]; then
  CORE_HOST="$(find "$FLARE_CACHE_DIR/cache/flare/cores" -name model.safetensors -type f -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -n 1 | cut -d' ' -f2- || true)"
  [[ -n "$CORE_HOST" ]] || die "No exported core under $FLARE_CACHE_DIR/cache/flare/cores. Run $INSTALL"
  CORE_REL="/root/.cache/${CORE_HOST#"$FLARE_CACHE_DIR/cache/"}"
fi

# Clean up orphaned containers from SIGKILLed docker clients on this port.
while read -r NAME CLIENT_PID; do
  [[ -n "$NAME" ]] || continue
  ps -o args= -p "$CLIENT_PID" 2>/dev/null | grep -qF -- "--name $NAME " || docker rm -f "$NAME" >/dev/null
done < <(docker ps -a --filter "label=qwen4.port=$PORT" --format '{{.Names}} {{.Label "qwen4.client-pid"}}')

if curl -sf --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 || curl -sf --max-time 2 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
  die "Port $PORT is occupied by another server"
fi

for ((ATTEMPT=0; ATTEMPT<=30; ATTEMPT++)); do
  FREE_MIB="$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
  [[ "$FREE_MIB" -ge "${MIN_FREE_MIB:-31000}" ]] && break
  (( ATTEMPT < 30 )) || die "Insufficient free VRAM on GPU $GPU ($FREE_MIB MiB)"
  sleep 1
done

ARGS=(run "$CORE_REL"
  --host 0.0.0.0 --port 30000
  --served-model-name "$SERVED_MODEL_ID"
  --gpus 0
  --embedding-table-storage "$PLE_STORAGE"
  --prefix-cache-memory "$PREFIX_CACHE_MEM"
  --lossless-kv-compression "$KV_COMPRESSION"
  --scheduler-policy "$SCHEDULER_POLICY"
  --no-advertise)

[[ -z "${EXTRA_ARGS:-}" ]] || { read -ra EXTRA <<< "$EXTRA_ARGS"; ARGS+=("${EXTRA[@]}"); }

exec docker run --rm --name "qwen4-35b-a3b-$PORT-$$" \
  --label "qwen4.port=$PORT" --label "qwen4.client-pid=$$" \
  --gpus "device=$GPU" --ipc=host --shm-size 16g \
  --security-opt seccomp=unconfined --ulimit memlock=-1:-1 \
  -p "$BIND_ADDRESS:$PORT:30000" \
  -v "$FLARE_CACHE_DIR/cache:/root/.cache" \
  -v "$FLARE_CACHE_DIR/config:/root/.config" \
  -e "AUTO_TRUST_LOCAL_DEV=$AUTO_TRUST_LOCAL_DEV" \
  -e "FLARE_RESPONSE_METRICS=$RESPONSE_METRICS" \
  --entrypoint bash "$IMAGE" -lc '
    set -Eeuo pipefail
    TRUST_ARGS=()
    if [[ "${AUTO_TRUST_LOCAL_DEV:-1}" == 1 && -f /root/.config/flare/development-publisher.json ]]; then
      FP="$(python3 -c "import hashlib, json; d = json.load(open(\"/root/.config/flare/development-publisher.json\")); print(hashlib.sha256(bytes(d[0][\"public_key\"])).hexdigest())")"
      if ! grep -qF "$FP" /root/.config/flare/trust.toml 2>/dev/null; then
        TRUST_ARGS=(--dangerously-approve-key "$FP" --dangerously-accept-publisher local-development)
      fi
    fi
    exec flare "$@" "${TRUST_ARGS[@]}"
  ' _ "${ARGS[@]}"
