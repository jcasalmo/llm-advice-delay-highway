# When Should a Self-Driving Car Ask an LLM?

ROB 535 / NAVARCH 565 (University of Michigan, Fall 2026) final project, Team 4: Julio Casal, Vijay Ravi, Hansheng Liu.

## The crash from the poster

A car ahead brakes suddenly (our car is green). The LLM's advice arrives 4 seconds late.

**Advice always used:** the old "keep going" advice overrides the DQN's "slow down", and the car crashes.

<img src="figures/video/hybrid_unfiltered_brake_k4_s14.gif" width="100%" alt="Always-used advice: the car crashes">

**Fresh advice only:** the old advice is thrown out, the DQN slows down, and the car gets through.

<img src="figures/video/hybrid_filtered_brake_k4_s14.gif" width="100%" alt="Fresh-only advice: the car gets through">

(MP4 versions: [always used](figures/video/hybrid_unfiltered_brake_k4_s14.mp4), [fresh only](figures/video/hybrid_filtered_brake_k4_s14.mp4).)

## Summary

LLM drivers can reason about traffic in words, but they are slow. We study what happens when a large language model's driving advice arrives late. In [highway-env](https://github.com/Farama-Foundation/HighwayEnv), a CNN-DQN drives at every step (1 Hz), and a [DiLu](https://github.com/PJLab-ADG/DiLu)-style LLM driver gives advice that arrives *k* decision steps after the scene it was computed from. We compare four drivers (DQN only, unfiltered hybrid, filtered hybrid, LLM only) over k ∈ {0, 1, 2, 4, 8, 16}, in three traffic scenarios with 30 paired seeds. The filter rejects advice that is too old, was made for a scene that has changed, or fails a time-to-collision check, and an ablation tests its rules one at a time. Two more experiments run eight LLMs at their measured latency: four open models in E2 and four faster ones in E3 (gpt-oss-20b, Qwen3.5-4B, Gemma-4-E4B, and gpt-4o-mini through the API). The open models were served with vLLM on one RTX Pro 6000. E4 asks for the answer only, without DiLu's step-by-step reasoning (so far with gpt-4o-mini; the open models are pending).

**Results** (3 840 episodes; findings 1–18 in `results/summary/FINDINGS.md`):

- Fresh advice cuts collisions sharply: dense traffic goes from .83 to .10 (p < 0.001).
- The benefit is gone by a delay of about 2 s: at k = 2 no hybrid differs significantly from the DQN (only the LLM alone in dense traffic still does, .53 vs .83).
- Beyond its age limit (k ≥ 4 here) the filter falls back to the DQN, so stale advice cannot hurt; within the limit it can (k = 2, braking: 447 vs 609 m, p = 0.013). It never rescues stale advice (H2 is not supported).
- The ablation shows the age rule is what makes the filter safe. Without it, the scene and TTC checks still pass 37% of stale advice at k = 4 (.70 collisions vs the DQN's .63). The scene rule discards stale but cautious advice, which is why the full filter collides more often than no filter at k = 2 (.60 vs .47, n.s.).
- No model beats the DQN at its own speed. The open models answer in 1.6–21.9 s. The closest is gpt-oss-120b (1.9 s): .50 vs .63, p = 0.34.
- Smaller is not faster. The 4B dense models take 5–9 s, because they write 575–901 tokens at only 98–120 tokens/s. Only the sparse gpt-oss models get near 2 s. Output length and decode speed, not total parameter count, set the latency.
- With a short-answer prompt (E4), gpt-4o-mini drops from 6.4 s to 0.78 s (k_nat = 1), and at its own speed it beats the DQN: braking .10 vs .63 (filtered hybrid and LLM only), dense .37 vs .83 (filtered hybrid), all p < 0.001. The cost is in dense traffic, where the LLM alone at k = 0 collides in .30 (Qwen3.8 with reasoning: .10); the filtered hybrid stays at .07. Caveat: this is an API model, with latency measured over the network from one Mac, and the open models' E4 runs are pending.
- Takeaway: fresh advice helps only within about a second; output length and decode speed (active parameters, weight format), not total parameter count, set the latency; in our tests, with a short-answer prompt a cheap API model beat the DQN at its real speed.

| | |
|---|---|
| Report | [`report/submission/Team4_final_report.pdf`](report/submission/Team4_final_report.pdf) |
| Poster | [`poster/poster_final.pdf`](poster/poster_final.pdf) (48×36 in) |
| Failure-case videos (shown above) | [unfiltered](figures/video/hybrid_unfiltered_brake_k4_s14.gif) and [filtered](figures/video/hybrid_filtered_brake_k4_s14.gif) hybrid, braking, k = 4, seed 14 |

## Layout

- `src/llmdelay/`: the simulator setup (`env.py`, `scenarios.py`), the episode runner, the delay layer and staleness filter (`delay.py`, `filter.py`), the drivers (`policies/`) and the DiLu-style LLM driver (`llm/`).
- `scripts/`: DQN training and evaluation, the experiment grid, filter tuning, analysis, figures and tables.
- `configs/`: scenarios, LLM backends, filter thresholds (frozen: A_max 2, TTC_min 3 s) and the experiment grids.
- `cluster/`: vLLM serving and Slurm jobs for U-M Great Lakes.
- `models/dqn_final.zip`: the trained CNN-DQN (180 k steps, sha256 `8d22d0f8…`).
- `results/summary/`: every table, built from the raw episode rows in `results/raw/grid_{main,models,fast,ablation}/`. Latency benchmarks are in `results/bench/`.
- `data/llm_cache.sqlite.xz`: every LLM reply and retrieval embedding of the experiments (E1–E3, ablation, filter tuning; 38 696 calls; 62 MB compressed, 200 MB unpacked).
- `figures/`: F1–F8 (poster size; F7 is all models, `F7_e2` the first four, F8 the ablation), `figures/col/` (report column width), scenario thumbnails, the failure-case videos.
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
python scripts/analyze.py          # results/raw/grid_*/*.jsonl -> results/summary/{main_table,model_table,fast_model_table,ablation_table,paired_tests,cells_run}.csv
python scripts/natural_k.py        # results/bench/*.json -> results/summary/latency_table.csv (k_nat per model)
python scripts/make_figures.py     # -> figures/F1-F8.{pdf,png} and figures/col/F*.pdf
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
python scripts/run_grid.py --config configs/grid_ablation.yaml --llm qwen38-27b --out results/raw/grid_ablation/qwen38-27b_0of1.jsonl
bash cluster/fast_job.sh <model>   # E3: benchmark, drop if < 80% parse, then configs/grid_fast.yaml
```

Seeds: evaluation 0–29, filter tuning 100–104, DQN training ≥ 10 000. All runs together took about 9.6 GPU-hours on one RTX Pro 6000, plus $3.4 of API calls, with about 128 episodes in flight to use vLLM's batching. The runs are resumable and sliceable (`--slice i/N`), and `cluster/` has the Slurm scripts.

## Licenses

- **This code:** MIT (`LICENSE`).
- **DiLu:** the prompts and the 20 memories in `third_party/dilu/` come from [DiLu](https://github.com/PJLab-ADG/DiLu) (Apache-2.0; see `third_party/dilu/LICENSE`).
- **highway-env:** MIT.
- **Stable-Baselines3:** MIT.
- **Models:** they are not redistributed here. The cache holds their outputs only. Their licenses:
  - [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) and [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8): Apache-2.0.
  - [Gemma 4 31B](https://huggingface.co/RedHatAI/gemma-4-31B-it-FP8-block): Apache-2.0, per its model card.
  - [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b) and [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b): Apache-2.0, plus OpenAI's usage policy.
  - [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) and [Gemma-4-E4B](https://huggingface.co/google/gemma-4-E4B-it): see their model cards.
- **API models:** gpt-4o-mini (E3), and a few gpt-4.1-mini calls used for early checks, are cached too. They fall under OpenAI's terms.

If you use this, please cite DiLu (Wen et al., ICLR 2024) and highway-env (Leurent, 2018); the full references are in `report/refs.bib`.
