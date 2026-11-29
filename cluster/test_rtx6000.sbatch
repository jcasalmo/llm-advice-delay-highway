#!/bin/bash
# 15-minute smoke test: serve Qwen3.8-27B-FP8 with vLLM on one RTX Pro 6000 and benchmark DiLu-style prompts.
#SBATCH --job-name=llmdelay-test
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=gpu-rtx6000
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --output=/home/%u/llmdelay/logs/test_%j.out

set -u
echo "START $(date -Is) on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
module load python/3.12.1
source ~/llmdelay/venv/bin/activate
python -c "import vllm,torch;print('vllm',vllm.__version__,'torch',torch.__version__,'cuda',torch.version.cuda,'gpu',torch.cuda.get_device_name(0))"

MODEL=~/models/Qwen3.8-27B-FP8
PORT=8000
export VLLM_LOGGING_LEVEL=INFO
T0=$(date +%s)
vllm serve "$MODEL" --served-model-name qwen38 --port $PORT \
    --max-model-len 16384 --gpu-memory-utilization 0.90 \
    > ~/llmdelay/logs/vllm_${SLURM_JOB_ID}.log 2>&1 &
SERVER=$!

for i in $(seq 1 120); do
    if curl -sf localhost:$PORT/health >/dev/null; then break; fi
    if ! kill -0 $SERVER 2>/dev/null; then echo "SERVER_DIED"; tail -60 ~/llmdelay/logs/vllm_${SLURM_JOB_ID}.log; exit 1; fi
    sleep 5
done
echo "SERVER_READY after $(( $(date +%s) - T0 )) s"
curl -sf localhost:$PORT/health >/dev/null || { echo "SERVER_NOT_READY"; tail -60 ~/llmdelay/logs/vllm_${SLURM_JOB_ID}.log; exit 1; }

python ~/llmdelay/bench_llm.py --model qwen38 --no-think --seq 4 --conc 96 --samples ~/llmdelay/logs/samples_${SLURM_JOB_ID}.jsonl
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
grep -iE "KV cache|maximum concurrency|Available" ~/llmdelay/logs/vllm_${SLURM_JOB_ID}.log | tail -5
kill $SERVER
echo "END $(date -Is)"
