#!/bin/bash
# Sync the project between this Mac and Great Lakes.
#
#   cluster/sync.sh up     code + configs + models/dqn_final.zip  ->  greatlakes:~/llmdelay/code/
#   cluster/sync.sh down   greatlakes:~/llmdelay/results/{raw,bench}  ->  results/{raw,bench}
#                          greatlakes:~/llmdelay/llm_cache/           ->  llm_cache/gl/
#
# On the cluster, ~/llmdelay/code/results/raw and ~/llmdelay/code/llm_cache are symlinks to
# ~/llmdelay/results/raw and ~/llmdelay/llm_cache, so jobs write outside the code tree and a
# later `up` never touches results. Never uses --delete. Needs a live `ssh greatlakes` master.
set -euo pipefail
HOST=${GL_HOST:-greatlakes}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"

ssh -O check "$HOST" 2>/dev/null || { echo "NEED GREAT LAKES SIGN-IN: run 'ssh greatlakes' in a terminal first"; exit 2; }

case "${1:-}" in
up)
    rsync -az \
        --exclude '.git/' --exclude '.venv/' --exclude '__pycache__/' --exclude '.pytest_cache/' \
        --exclude 'results/raw/' --exclude 'llm_cache/' --exclude 'incoming/' \
        --exclude 'models/ckpt/' --exclude 'figures/' --exclude 'poster/' --exclude 'report/' \
        --exclude 'third_party/dilu_src/' --exclude '*.mp4' --exclude '.DS_Store' \
        ./ "$HOST:llmdelay/code/"
    ssh "$HOST" 'set -e; L=~/llmdelay; mkdir -p $L/results/raw $L/results/bench $L/llm_cache $L/logs $L/code/results
        [ -L $L/code/results/raw ] || { rmdir $L/code/results/raw 2>/dev/null || true; ln -sfn $L/results/raw $L/code/results/raw; }
        [ -L $L/code/llm_cache ]   || { rmdir $L/code/llm_cache 2>/dev/null || true; ln -sfn $L/llm_cache $L/code/llm_cache; }
        chmod +x $L/code/cluster/*.sh; echo "up: $(du -sh $L/code | cut -f1) in ~/llmdelay/code"'
    ;;
down)
    mkdir -p results/raw results/bench llm_cache/gl
    rsync -az "$HOST:llmdelay/results/raw/"   results/raw/
    rsync -az "$HOST:llmdelay/results/bench/" results/bench/
    rsync -az --exclude '*-wal' --exclude '*-shm' "$HOST:llmdelay/llm_cache/" llm_cache/gl/
    echo "down: results/raw, results/bench, llm_cache/gl updated"
    ;;
*)
    echo "usage: $0 up|down"; exit 1 ;;
esac
