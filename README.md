# When Should a Self-Driving Car Ask an LLM?

ROB 535 / NAVARCH 565 (University of Michigan, Fall 2026) final project, Team 4: Julio Casal, Vijay Ravi, Hansheng Liu.

LLM drivers can reason about traffic in words, but they are slow. We study what happens when a large language model's driving advice arrives late. In [highway-env](https://github.com/Farama-Foundation/HighwayEnv), a CNN-DQN drives at every step (1 Hz), and a [DiLu](https://github.com/PJLab-ADG/DiLu)-style LLM driver gives advice that arrives *k* decision steps after the scene it was computed from. We compare four drivers (DQN only, unfiltered hybrid, filtered hybrid, LLM only) over k ∈ {0, 1, 2, 4, 8, 16}, in three traffic scenarios with 30 paired seeds. The filter rejects advice that is too old, was made for a scene that has changed, or fails a time-to-collision check. A second experiment runs four open LLMs, served with vLLM on one RTX Pro 6000, at their measured latency.

**Results** (2 430 episodes, `results/summary/FINDINGS.md`):

- Fresh advice cuts collisions sharply: dense traffic goes from .83 to .10 (p < 0.001).
- The benefit is gone by a delay of about 2 s.
- The filter keeps the hybrid from ever being worse than the DQN alone, but it cannot rescue stale advice.
- The open models answer in 2–22 s, and at their real speed none helps significantly. The fastest, gpt-oss-120b (1.9 s), comes closest.
- Takeaway: ask the LLM only if it can answer within about a second.

| | |
|---|---|
| Report | [`report/submission/Team4_final_report.pdf`](report/submission/Team4_final_report.pdf) |
| Poster | [`poster/poster_final.pdf`](poster/poster_final.pdf) (48×36 in) |
| Failure-case videos | [unfiltered](figures/video/hybrid_unfiltered_brake_k4_s14.gif) and [filtered](figures/video/hybrid_filtered_brake_k4_s14.gif) hybrid, braking, k = 4, seed 14 |

## Layout

- `src/llmdelay/`: the simulator setup (`env.py`, `scenarios.py`), the episode runner, the delay layer and staleness filter (`delay.py`, `filter.py`), the drivers (`policies/`) and the DiLu-style LLM driver (`llm/`).
- `scripts/`: DQN training and evaluation, the experiment grid, filter tuning, analysis, figures and tables.
- `configs/`: scenarios, LLM backends, filter thresholds (frozen: A_max 2, TTC_min 3 s) and the experiment grids.
- `cluster/`: vLLM serving and Slurm jobs for U-M Great Lakes.
- `models/dqn_final.zip`: the trained CNN-DQN (180 k steps, sha256 `8d22d0f8…`).
- `results/summary/`: every table, built from the raw episode rows in `results/raw/grid_{main,models}/`.
- `data/llm_cache.sqlite.xz`: every LLM reply and retrieval embedding of the experiments (44 MB compressed, 140 MB unpacked).
- `figures/`: F1–F7 (poster size), `figures/col/` (report column width), scenario thumbnails, the failure-case videos.
- `poster/`, `report/`: LaTeX sources, with numbers generated from the CSVs by `scripts/table_to_tex.py`.
- `third_party/dilu/`: DiLu's 20 released driving memories.

## Setup

Python 3.12 (tested on macOS arm64 and on Great Lakes Linux x86_64):

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # highway-env 1.8.2, gymnasium 0.29.1, SB3, torch, ... (installs this package with -e .)
```

Headless rendering uses SDL's `offscreen` driver, which `llmdelay.env` sets for you. Don't set `SDL_VIDEODRIVER=dummy`: with it, image observations come out blank.

**LLM backend.** Any OpenAI-compatible endpoint works. Set `LLM_BASE_URL` (default `http://localhost:8000/v1`) and pick a backend from `configs/llm.yaml` with `--llm`. We served open models with vLLM 0.34 on one NVIDIA RTX Pro 6000 (96 GB):

```bash
cluster/serve.sh qwen38-27b        # weights, quantization and vLLM args per model: cluster/models.yaml
```

On Great Lakes, `cluster/run_grid.sbatch` starts the server and the grid in one job. API backends read `OPENAI_API_KEY` from the environment. Never commit it.

## Reproduce the tables and figures (no GPU, no LLM)

Everything below runs from the committed results in a few minutes on a laptop:

```bash
python scripts/analyze.py          # results/raw/grid_{main,models}/*.jsonl -> results/summary/{main_table,model_table,paired_tests,cells_run}.csv
python scripts/natural_k.py        # results/bench/*.json -> results/summary/latency_table.csv (k_nat per model)
python scripts/make_figures.py     # -> figures/F1-F7.{pdf,png} and figures/col/F*.pdf
python scripts/make_figures.py --scenarios   # scenario thumbnails
python scripts/table_to_tex.py     # -> report/tables/{numbers,main,models}.tex (every number in the poster and report)
make -C poster                     # -> poster/poster.pdf + poster_final.pdf
make -C report                     # -> report/report.pdf
```

## Replay any episode from the LLM cache (no GPU)

The simulator is deterministic, and every LLM reply is cached by a hash of the model and prompt. So any episode of the experiments can be re-run offline and gives the identical row:

```bash
mkdir -p llm_cache && xz -dk -c data/llm_cache.sqlite.xz > llm_cache/cache.sqlite
# one E2 cell (gpt-oss-120b, filtered hybrid, braking, its natural delay k = 2), replayed from the cache:
python scripts/run_grid.py --config configs/grid_models.yaml --llm gptoss-120b --select e2_filtered \
    --ks 2 --seeds 0-29 --cache-only --out results/raw/replay/gptoss.jsonl
# videos of the F6 failure case:
python scripts/record_video.py --f6
```

`--cache-only` (or `LLM_CACHE_ONLY=1`) raises an error rather than calling a server when a prompt is not in the cache. `LLM_CACHE_PATH` points to another cache file.

## Re-run the experiments (GPU)

```bash
python scripts/train_dqn.py --run cnn_v1 --steps 100000                     # DQN (then --resume for cnn_v1b, 180 k steps in all)
python scripts/eval_dqn.py --model models/dqn_final.zip --seeds 0-29 --csv results/summary/dqn_eval.csv
python scripts/tune_filter.py --base dqn --advisor dilu --set llm=qwen38-27b --k 1,2,4 --seeds 100-104 --tag qwen38
python scripts/run_grid.py --config configs/grid_main.yaml   --llm qwen38-27b --out results/raw/grid_main/qwen38-27b_0of1.jsonl
python scripts/run_grid.py --config configs/grid_main.yaml   --llm none       --out results/raw/grid_main/dqn_mac.jsonl
python scripts/run_grid.py --config configs/grid_models.yaml --llm <model>    --out results/raw/grid_models/<model>_0of1.jsonl
```

Seeds: evaluation 0–29, filter tuning 100–104, DQN training ≥ 10 000. The full grid took about 8.5 GPU-hours on one RTX Pro 6000, with about 128 episodes in flight to use vLLM's batching. The runs are resumable and sliceable (`--slice i/N`), and `cluster/` has the Slurm scripts.

## Licenses

- **This code:** MIT (`LICENSE`).
- **DiLu:** the prompts and the 20 memories in `third_party/dilu/` come from [DiLu](https://github.com/PJLab-ADG/DiLu) (Apache-2.0; see `third_party/dilu/LICENSE`).
- **highway-env:** MIT.
- **Stable-Baselines3:** MIT.
- **Models:** they are not redistributed here. The cache holds their outputs only. Their licenses:
  - [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) and [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8): Apache-2.0.
  - [Gemma 4 31B](https://huggingface.co/RedHatAI/gemma-4-31B-it-FP8-block): Apache-2.0, per its model card.
  - [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b): Apache-2.0, plus OpenAI's usage policy.
- **Early checks:** a few gpt-4.1-mini calls were used for checks and are cached too. They fall under OpenAI's terms.

If you use this, please cite DiLu (Wen et al., ICLR 2024) and highway-env (Leurent, 2018); the full references are in `report/refs.bib`.
