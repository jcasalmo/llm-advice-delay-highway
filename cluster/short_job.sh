#!/bin/bash
# E4 per-model job (run via cluster/with_server.sbatch MODEL bash cluster/short_job.sh MODEL): the server
# serves MODEL; the backend MODEL-short asks it for the decision only (configs/llm.yaml, prompt: short).
# 1) benchmark the short prompt -> ~/llmdelay/results/bench/MODEL-short.json (k_nat)
# 2) drop if > 20% of replies fail to parse before the check prompt
# 3) grid_short cells for MODEL-short -> results/raw/grid_short/MODEL-short_0of1.jsonl
set -uo pipefail
M=${1:?MODEL_KEY}; B=$M-short
L=$HOME/llmdelay
python cluster/bench_dilu.py --model "$B" --seq "${BENCH_SEQ:-16}" --conc 96 --server-ready-s 0 \
    --samples "$L/logs/bench_samples_${B}_${SLURM_JOB_ID:-local}.jsonl" || { echo "E4_FAIL: bench"; exit 1; }
read -r PARSE KNAT LAT TOK < <(python -c "
import json; d=json.load(open('$L/results/bench/$B.json'))
n=d['seq']['n']+d['conc']['n']; ok=(d['seq']['parse_ok_rate']*d['seq']['n']+d['conc']['parse_ok_rate']*d['conc']['n'])/n
print(round(ok,3), d['k_nat'], round(d['seq']['latency_mean'],2), round(d['seq']['tokens_out_mean'],1))")
echo "E4_BENCH $B parse_ok=$PARSE latency_mean=${LAT}s tokens_out=$TOK k_nat=$KNAT"
if python -c "import sys; sys.exit(0 if float('$PARSE') >= 0.8 else 1)"; then :; else
    echo "E4_DROP $B: parse_ok $PARSE < 0.80 before the check prompt"; exit 0; fi
mkdir -p results/raw/grid_short
python scripts/run_grid.py --config configs/grid_short.yaml --llm "$B" --out "results/raw/grid_short/${B}_0of1.jsonl"
