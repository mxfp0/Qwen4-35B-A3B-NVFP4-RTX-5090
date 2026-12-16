#!/usr/bin/env bash
# Collect reference activations for a separate, experimental MXFP8 export.
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source ./config.sh
: "${GPU_UUID:?set GPU_UUID to the test device}"
usage="usage: collect_swift.sh tokens.json empty-output-directory [attention-rows]"
: "${1:?${usage}}"
: "${2:?${usage}}"
attention_rows=${3:-8192}
[[ $# -le 3 && "$attention_rows" =~ ^[1-9][0-9]*$ ]] || { echo "$usage" >&2; exit 1; }
tokens=$(realpath -e "$1")
mkdir -p "$2"
samples=$(realpath "$2")
[[ $(nvidia-smi -i "$GPU_UUID" --query-gpu=memory.free --format=csv,noheader,nounits) -ge 31000 ]] ||
  { echo "Free the GPU before collecting activations" >&2; exit 1; }
overlay=$(mktemp -d "${TMPDIR:-/tmp}/qwen4-trace.XXXXXXXX")
trap 'rm -rf -- "$overlay"' EXIT
python3 scripts/merge_swift.py --nvidia "$NVIDIA_DIR" --swift "$SWIFT_DIR" \
  --output "$overlay" --mode calibrated
mounts=()
for shard in "$overlay"/*.safetensors; do
  mounts+=(-v "$shard:/models/target/${shard##*/}:ro")
done
docker run --rm --gpus "device=$GPU_UUID" --ipc=host --shm-size 16g \
  --security-opt seccomp=unconfined --ulimit memlock=-1:-1 \
  -e HF_HUB_OFFLINE=1 -e PYTHONFAULTHANDLER=1 -e OMP_NUM_THREADS=8 \
  -e "OWNER=$(id -u):$(id -g)" -v "$NVIDIA_DIR:/models/target:ro" "${mounts[@]}" \
  -v "$PWD/patches/radixark_ple_scale.py:/opt/patches/radixark_ple_scale.py:ro" \
  -v "$PWD/scripts/collect_swift.py:/collect.py:ro" \
  -v "$tokens:/tokens.json:ro" -v "$samples:/out" "$IMAGE" bash -lc '
    set -eu
    python3 /opt/patches/radixark_ple_scale.py
    .venv/bin/python -u /collect.py --model /models/target --tokens /tokens.json \
      --output /out --attention-rows "$1" --routed-rows 0
    chown "$OWNER" /out/attention.safetensors /out/experts.json
  ' collect-swift "$attention_rows"
