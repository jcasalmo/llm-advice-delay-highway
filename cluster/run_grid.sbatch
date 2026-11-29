#!/bin/bash
# One grid slice on one RTX Pro 6000: start the vLLM server for MODEL_KEY, then run the
# simulator episodes of slice i/N against it (>= 96 episodes in flight).
#
#   cd ~/llmdelay/code && sbatch cluster/run_grid.sbatch GRID SLICE MODEL_KEY [extra run_grid.py args]
#   e.g. sbatch cluster/run_grid.sbatch grid_main 0/2 qwen38-27b
#        GRID_SCRIPT="-m llmdelay.llm.minigrid" sbatch --time=00:40:00 cluster/run_grid.sbatch cluster/grid_smoke.yaml 0/1 qwen38-27b
#
# GRID       configs/<GRID>.yaml (session C's grid configs), or a path ending in .yaml
# SLICE      i/N (0-based, 0 <= i < N, as llmdelay.runner.parse_slice), passed to --slice
# MODEL_KEY  a key of cluster/models.yaml and configs/llm.yaml
# Results:   ~/llmdelay/results/raw/<GRID>/<MODEL>_<i>of<N>.jsonl (via the code/results/raw symlink; resumable)
# LLM cache: ~/llmdelay/llm_cache/<GRID>_<MODEL>_<i>of<N>.sqlite (one file per job: no lock fights)
# Set GRID_SCRIPT to run another driver script (default scripts/run_grid.py).
#SBATCH --job-name=llmdelay-grid
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=gpu-rtx6000
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=07:55:00
#SBATCH --output=/home/%u/llmdelay/logs/grid_%j.out

set -u
GRID_ARG=${1:?GRID}; SLICE=${2:?SLICE i/N}; MODEL=${3:?MODEL_KEY}; shift 3
TAG=${SLICE/\//of}
if [[ $GRID_ARG == *.yaml ]]; then CONFIG=$GRID_ARG; GRID=$(basename "$GRID_ARG" .yaml)
else CONFIG=configs/$GRID_ARG.yaml; GRID=$GRID_ARG; fi
L=$HOME/llmdelay
CODE=${CODE:-$L/code}
cd "$CODE" || exit 1
echo "START $(date -Is) on $(hostname) job=${SLURM_JOB_ID:-none} grid=$GRID slice=$SLICE model=$MODEL"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

module load python/3.12.1
source "$L/venv/bin/activate"   # vLLM lives here

bash cluster/serve.sh "$MODEL" || { echo "GRID_FAIL: server did not start"; exit 1; }
SERVER_PID=$(cat "$L/logs/vllm_${MODEL}_${SLURM_JOB_ID:-local}.pid")
trap 'kill $SERVER_PID 2>/dev/null' EXIT

# Simulator: same venv unless a separate simvenv exists (dependency conflicts with vLLM).
if [ -d "$L/simvenv" ]; then deactivate; source "$L/simvenv/bin/activate"; fi
export LLM_BASE_URL=http://localhost:8000/v1
export LLM_CACHE_PATH=$L/llm_cache/${GRID}_${MODEL}_${TAG}.sqlite
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1     # bge embeddings come from the local HF cache
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$CODE/src${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "results/raw/$GRID"

T0=$(date +%s)
[ -f "$CONFIG" ] || { echo "GRID_FAIL: no $CONFIG"; exit 1; }
python ${GRID_SCRIPT:-scripts/run_grid.py} --config "$CONFIG" --slice "$SLICE" --llm "$MODEL" \
    --out "results/raw/$GRID/${MODEL}_$TAG.jsonl" "$@"
RC=$?
echo "GRID_EXIT rc=$RC after $(( $(date +%s) - T0 )) s; rows: $(wc -l < results/raw/$GRID/${MODEL}_$TAG.jsonl 2>/dev/null || echo 0)"
grep -E "Avg prompt throughput" "$L/logs/vllm_${MODEL}_${SLURM_JOB_ID:-local}.log" | tail -2
echo "END $(date -Is)"
exit $RC
