#!/bin/bash
# Queue the DQN-dependent GPU work as one dependency chain (session C). Run on the Mac once
# models/dqn_final.zip exists:   cluster/queue_hybrids.sh [--no-tune]
#
#   T  filter tuning (qwen38, tuning seeds 100-104, k 1,2,4), first checks the DQN on the node,
#      writes the winning A_max/TTC_min into the CLUSTER copy of configs/filter.yaml
#   H1 E1 hybrids (unfiltered + filtered), qwen38                      afterok:T
#   H2 E2 filtered hybrids, one job per model (qwen38 k_nat, qwen36, gptoss, gemma4)   afterok:T
# BEGIN=<time> holds the first job (release early: scontrol update JobId=<T> StartTime=now).
# Do NOT run `sync.sh up` between T and the hybrid jobs unless configs/filter.yaml locally holds
# the tuned values (it would overwrite the cluster copy).
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
[ -f models/dqn_final.zip ] || { echo "no models/dqn_final.zip yet"; exit 1; }
cluster/sync.sh up
TUNE=1; [ "${1:-}" = "--no-tune" ] && TUNE=0
BEGIN=${BEGIN:-now}   # e.g. BEGIN=2026-11-29T23:05:00 holds the chain until the final DQN is synced
ssh greatlakes "bash -s" <<EOF
set -e
cd ~/llmdelay/code
DEP=""
if [ $TUNE = 1 ]; then
  T=\$(sbatch --parsable --begin=$BEGIN --job-name=c-tune --time=04:00:00 cluster/with_server.sbatch qwen38-27b bash cluster/tune_job.sh)
  DEP="--dependency=afterok:\$T"
  echo "tune \$T"
fi
H1=\$(sbatch --parsable \$DEP --job-name=c-e1-hybrid cluster/run_grid.sbatch grid_main 0/1 qwen38-27b --select e1_hybrid)
echo "e1_hybrid \$H1"
SEL=e2_filtered,e2_filtered_knat,e2_filtered_knat_qwen36,e2_filtered_knat_gemma4
for spec in qwen38-27b:00:45:00 qwen36-35b-a3b:01:30:00 gptoss-120b:01:30:00 gemma4-31b:03:30:00; do
  m=\${spec%%:*}; t=\${spec#*:}
  echo "e2_filtered \$m \$(sbatch --parsable \$DEP --job-name=c-e2f-\$m --time=\$t cluster/run_grid.sbatch grid_models 0/1 \$m --select \$SEL)"
done
squeue -u \$USER -o "%i %j %T %R %l"
EOF
