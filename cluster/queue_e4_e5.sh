#!/bin/bash
# Queue E4 (short-answer prompt) and E5 (delay compensation) on Great Lakes as one afterany chain (session C).
# Run on the Mac with a live `ssh greatlakes` master, AFTER A's "E5 code ready" (the code is synced as it is):
#   cluster/queue_e4_e5.sh [FAST_BACKEND] [FAST_SERVED]     defaults: gptoss-20b gptoss-20b
# e.g. after E4, if the short prompt wins:  cluster/queue_e4_e5.sh gptoss-20b-short gptoss-20b
#   E4: one job per model: bench the short prompt, drop if parse < 80%, grid_short at k {0,1,k_nat}
#   E5: grid_e5 (pred / lane hold / both, + plain twins for FAST; brake + dense, k {2,4,8}) for qwen38-27b
#       (1 260 episodes) and FAST_BACKEND (1 800). The no-LLM DQN + hold control already ran on the Mac.
#       run_grid stops before the walltime and resumes: if a job times out, queue it again.
# Set ONLY=e4 or ONLY=e5 to queue one part.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
FAST=${1:-gptoss-20b}; FAST_SERVED=${2:-gptoss-20b}; ONLY=${ONLY:-all}
cluster/sync.sh up
ssh greatlakes "bash -s" <<EOF2
set -e
cd ~/llmdelay/code
DEP=""
if [ "$ONLY" != e5 ]; then
  for spec in qwen38-27b:01:30:00 gptoss-120b:01:00:00 gptoss-20b:01:00:00 qwen36-35b-a3b:01:00:00; do
    m=\${spec%%:*}; t=\${spec#*:}
    J=\$(sbatch --parsable \$DEP --job-name=c-e4-\$m --time=\$t cluster/with_server.sbatch \$m bash cluster/short_job.sh \$m)
    echo "e4 \$m \$J"; DEP="--dependency=afterany:\$J"
  done
fi
if [ "$ONLY" != e4 ]; then
  for spec in qwen38-27b:qwen38-27b:07:55:00 $FAST:$FAST_SERVED:05:00:00; do
    b=\${spec%%:*}; rest=\${spec#*:}; s=\${rest%%:*}; t=\${rest#*:}
    J=\$(sbatch --parsable \$DEP --job-name=c-e5-\$b --time=\$t cluster/with_server.sbatch \$s bash -c \
        "mkdir -p results/raw/grid_e5 && python scripts/run_grid.py --config configs/grid_e5.yaml --llm \$b --out results/raw/grid_e5/\${b}_0of1.jsonl")
    echo "e5 \$b (served \$s) \$J"; DEP="--dependency=afterany:\$J"
  done
fi
squeue -u \$USER -o "%i %j %T %R %l"
EOF2
