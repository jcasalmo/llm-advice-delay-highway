#!/bin/bash
# Run any command next to a vLLM server for MODEL_KEY on one RTX Pro 6000.
#   cd ~/llmdelay/code && sbatch --time=02:00:00 --job-name=c-tune cluster/with_server.sbatch qwen38-27b \
#        python scripts/tune_filter.py --base dqn --advisor dilu --set llm=qwen38-27b --k 1,2,4,8 --tag qwen38
# The LLM cache for the job is ~/llmdelay/llm_cache/<job-name>_<MODEL>.sqlite.
#SBATCH --job-name=llmdelay-cmd
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=gpu-rtx6000
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/llmdelay/logs/cmd_%j.out

set -u
MODEL=${1:?MODEL_KEY}; shift
L=$HOME/llmdelay
cd "${CODE:-$L/code}" || exit 1
echo "START $(date -Is) on $(hostname) job=$SLURM_JOB_ID model=$MODEL cmd: $*"
module load python/3.12.1
source "$L/venv/bin/activate"
bash cluster/serve.sh "$MODEL" || { echo "CMD_FAIL: server did not start"; exit 1; }
SERVER_PID=$(cat "$L/logs/vllm_${MODEL}_${SLURM_JOB_ID}.pid")
trap 'kill $SERVER_PID 2>/dev/null' EXIT
export LLM_BASE_URL=http://localhost:8000/v1
export LLM_CACHE_PATH=$L/llm_cache/${SLURM_JOB_NAME}_${MODEL}.sqlite
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$PWD/src${PYTHONPATH:+:$PYTHONPATH}
python -c "from llmdelay.llm.cache import LLMCache; LLMCache().close()"
T0=$(date +%s)
"$@"
RC=$?
python -c "from llmdelay.llm.cache import LLMCache; c=LLMCache(); c.checkpoint()"
echo "CMD_EXIT rc=$RC after $(( $(date +%s) - T0 )) s"
echo "END $(date -Is)"
exit $RC
