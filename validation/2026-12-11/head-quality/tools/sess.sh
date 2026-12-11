#!/usr/bin/env bash
# sess.sh <arm: ref|cand> <session-id>: one server session of repeated audits for the multi-run comparison
set -Eeuo pipefail
ARM="$1"; SID="$2"
# WORK_DIR must hold audit/data (llm-precision-audit fetch_data.py output); PYTHON needs requests, numpy, sympy.
W="${WORK_DIR:?set WORK_DIR}"
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
PY="${PYTHON:-python3}"
A="${AUDIT_SCRIPTS:-$HOME/.agents/skills/llm-precision-audit/scripts}"
export PORT="${PORT:-8042}"
if [[ "$ARM" == ref ]]; then
  export IMAGE=qwen4-hyperflare-rtx5090:main-20261209-nvfp4-kv CORE_PATH=/root/.cache/flare/cores/models/target/gb202-tp1-202612101732
else
  export IMAGE=qwen4-hyperflare-rtx5090:pr10-target-head-mxfp8 CORE_PATH=/root/.cache/flare/cores/models/target/gb202-tp1-202612111418
fi
OUT="$W/multi/results"; mkdir -p "$OUT" "$W/multi/gsm8k"
audit() { "$PY" "$A/run_audit.py" --tag "$1" --base-url http://127.0.0.1:$PORT --model qwen4-35b-a3b-nvfp4 \
  --data-dir "$W/audit/data" --out-dir "$OUT" --workers 8 --suites "$2" 2>&1 | grep -v "^===" | cut -c1-140; }
cd "$REPO"
./start.sh
grep -E "Plan cache" "server-$PORT.log" | cut -c1-160
for i in $(seq 1 "${NLOGITS:-12}"); do audit "${ARM}_s${SID}_l${i}" logits,greedy; done
for i in $(seq 1 "${NHARD:-4}"); do audit "${ARM}_s${SID}_h${i}" bfcl,cruxeval,math500,aime24; done
python3 "$REPO/scripts/bench.py" gsm8k --base-url http://127.0.0.1:$PORT --model qwen4-35b-a3b-nvfp4 --label "$ARM-s$SID" \
  --count 1319 --parallel 8 --output "$W/multi/gsm8k/${ARM}_s${SID}.json" | tail -1 | cut -c1-120
./stop.sh
sleep 5
echo "=== SESSION DONE $ARM $SID ==="
