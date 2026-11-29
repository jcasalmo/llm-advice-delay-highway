#!/bin/bash
# Start a vLLM server for one model from cluster/models.yaml and wait until it is healthy.
#
#   cluster/serve.sh MODEL_KEY [PORT]
#
# Runs `vllm serve` in the background, logs to $LOG_DIR/vllm_<key>_<jobid>.log, waits for /health
# (up to $SERVE_TIMEOUT s, default 900) and prints SERVER_READY <seconds> <pid>. On failure it
# prints the log tail and exits 1. The server PID is also written to $LOG_DIR/vllm_<key>_<jobid>.pid.
# Meant to be *sourced* or run from a Slurm job; the server keeps running after this script returns.
set -u
KEY=${1:?usage: serve.sh MODEL_KEY [PORT]}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LLMDELAY=${LLMDELAY:-$HOME/llmdelay}
LOG_DIR=${LOG_DIR:-$LLMDELAY/logs}
SERVE_TIMEOUT=${SERVE_TIMEOUT:-900}
JOB=${SLURM_JOB_ID:-local}
mkdir -p "$LOG_DIR"

if ! command -v vllm >/dev/null 2>&1; then
    module load python/3.12.1 2>/dev/null
    source "$LLMDELAY/venv/bin/activate"
fi

# Resolve path + args from models.yaml (one arg per line).
mapfile -t SPEC < <(python - "$HERE/models.yaml" "$KEY" "${2:-}" <<'EOF'
import os, sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
key, port = sys.argv[2], sys.argv[3] or str(cfg.get("port", 8000))
if key not in cfg["models"]:
    sys.exit(f"unknown model key {key!r}; have {list(cfg['models'])}")
m = cfg["models"][key]
path = os.path.expanduser(m["path"].replace("${SCRATCH}", cfg["scratch"]))
print(port); print(path); print(" ".join(m.get("modules", [])))
for a in cfg.get("common_args", []) + m.get("args", []):
    print(a)
EOF
) || exit 1
PORT=${SPEC[0]}; MODEL_PATH=${SPEC[1]}; MODULES=${SPEC[2]}; ARGS=("${SPEC[@]:3}")
[ -f "$MODEL_PATH/config.json" ] || { echo "SERVE_FAIL: no model at $MODEL_PATH"; exit 1; }
if [ -n "$MODULES" ]; then
    module load $MODULES || { echo "SERVE_FAIL: module load $MODULES"; exit 1; }
    echo "serve.sh: loaded modules $MODULES (CUDA_HOME=${CUDA_HOME:-})"
fi

LOG=$LOG_DIR/vllm_${KEY}_${JOB}.log
echo "serve.sh: $KEY from $MODEL_PATH on :$PORT  args: ${ARGS[*]}"
export VLLM_LOGGING_LEVEL=${VLLM_LOGGING_LEVEL:-INFO}
T0=$(date +%s)
vllm serve "$MODEL_PATH" --served-model-name "$KEY" --port "$PORT" "${ARGS[@]}" > "$LOG" 2>&1 &
SERVER_PID=$!
echo $SERVER_PID > "$LOG_DIR/vllm_${KEY}_${JOB}.pid"

while true; do
    if curl -sf "localhost:$PORT/health" >/dev/null 2>&1; then
        echo "SERVER_READY $(( $(date +%s) - T0 )) s pid=$SERVER_PID log=$LOG"
        grep -iE "KV cache|maximum concurrency" "$LOG" | tail -2
        exit 0
    fi
    if ! kill -0 $SERVER_PID 2>/dev/null; then
        echo "SERVER_DIED after $(( $(date +%s) - T0 )) s"; tail -80 "$LOG"; exit 1
    fi
    if (( $(date +%s) - T0 > SERVE_TIMEOUT )); then
        echo "SERVER_TIMEOUT after $SERVE_TIMEOUT s"; tail -80 "$LOG"; kill $SERVER_PID; exit 1
    fi
    sleep 5
done
