#!/bin/bash
# E3 per-model job (run via cluster/with_server.sbatch MODEL bash cluster/fast_job.sh MODEL):
# 1) benchmark with real DiLu prompts -> ~/llmdelay/results/bench/MODEL.json (k_nat)
# 2) drop the model if > 20% of replies fail to parse before the check prompt
# 3) grid_fast cells for MODEL (k in {0,1,2,k_nat}) -> results/raw/grid_fast/MODEL_0of1.jsonl
set -uo pipefail
M=${1:?MODEL_KEY}
L=$HOME/llmdelay
python cluster/bench_dilu.py --model "$M" --seq "${BENCH_SEQ:-16}" --conc 96 --server-ready-s 0 \
    --samples "$L/logs/bench_samples_${M}_${SLURM_JOB_ID:-local}.jsonl" || { echo "E3_FAIL: bench"; exit 1; }
read -r PARSE KNAT LAT < <(python -c "
import json; d=json.load(open('$L/results/bench/$M.json'))
n=d['seq']['n']+d['conc']['n']; ok=(d['seq']['parse_ok_rate']*d['seq']['n']+d['conc']['parse_ok_rate']*d['conc']['n'])/n
print(round(ok,3), d['k_nat'], round(d['seq']['latency_mean'],2))")
echo "E3_BENCH $M parse_ok=$PARSE latency_mean=${LAT}s k_nat=$KNAT"
if python -c "import sys; sys.exit(0 if float('$PARSE') >= 0.8 else 1)"; then :; else
    echo "E3_DROP $M: parse_ok $PARSE < 0.80 before the check prompt"; exit 0; fi
mkdir -p results/raw/grid_fast
python scripts/run_grid.py --config configs/grid_fast.yaml --llm "$M" --out "results/raw/grid_fast/${M}_0of1.jsonl"
