#!/bin/bash
# Filter tuning on the cluster (run via cluster/with_server.sbatch qwen38-27b bash cluster/tune_job.sh).
# 1) one DQN episode as a check (image obs + SB3 on the node), 2) A's tune_filter on tuning seeds,
# 3) writes the winner into this copy of configs/filter.yaml.
set -euo pipefail
python - <<'PY'
from llmdelay.policies.factory import build_policy
from llmdelay.runner import run_episode
r = run_episode(build_policy({"method": "dqn"}), "brake", 100)
print("DQN_CHECK collision", r["collision"], "steps", r["steps_survived"], "speed", round(r["avg_speed"], 1))
PY
python scripts/tune_filter.py --base dqn --advisor dilu --set llm=qwen38-27b --k "${TUNE_K:-1,2,4}" \
    --seeds "${TUNE_SEEDS:-100-104}" --processes 16 --threads 8 --tag qwen38 --write-config
grep -E "^(A_max|TTC_min)" configs/filter.yaml
