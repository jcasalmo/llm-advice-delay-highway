#!/bin/bash
# Per-model benchmark with real DiLu prompts (E2 latency table, k_nat).
#   cd ~/llmdelay/code && sbatch --job-name=bench-<key> cluster/bench.sbatch MODEL_KEY [SEQ] [CONC]
# Writes ~/llmdelay/results/bench/<key>.json and logs/bench_samples_<key>_<job>.jsonl.
#SBATCH --job-name=llmdelay-bench
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=gpu-rtx6000
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:45:00
#SBATCH --output=/home/%u/llmdelay/logs/bench_%j.out

set -u
MODEL=${1:?MODEL_KEY}; SEQ=${2:-8}; CONC=${3:-96}
L=$HOME/llmdelay
cd "${CODE:-$L/code}" || exit 1
echo "START $(date -Is) on $(hostname) job=$SLURM_JOB_ID model=$MODEL"
module load python/3.12.1
source "$L/venv/bin/activate"
T0=$(date +%s)
bash cluster/serve.sh "$MODEL" || { echo "BENCH_FAIL: server did not start"; exit 1; }
READY=$(( $(date +%s) - T0 ))
SERVER_PID=$(cat "$L/logs/vllm_${MODEL}_${SLURM_JOB_ID}.pid")
trap 'kill $SERVER_PID 2>/dev/null' EXIT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python cluster/bench_dilu.py --model "$MODEL" --seq "$SEQ" --conc "$CONC" --server-ready-s "$READY" \
    --samples "$L/logs/bench_samples_${MODEL}_${SLURM_JOB_ID}.jsonl"
RC=$?
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
grep -iE "KV cache|maximum concurrency" "$L/logs/vllm_${MODEL}_${SLURM_JOB_ID}.log" | tail -3
echo "END $(date -Is) rc=$RC"
exit $RC
