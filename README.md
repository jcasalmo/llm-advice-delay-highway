# When Should a Self-Driving Car Ask an LLM?

ROB 535 / NAVARCH 565 (University of Michigan, Fall 2026) final project, Team 4: Julio Casal, Vijay Ravi, Hansheng Liu.

We study what happens when a large language model's driving advice arrives late. In [highway-env](https://github.com/Farama-Foundation/HighwayEnv), a CNN-DQN drives every step, and a [DiLu](https://github.com/PJLab-ADG/DiLu)-style LLM driver gives advice that arrives *k* decision steps after the scene it was computed from. We compare four drivers (DQN only, unfiltered hybrid, filtered hybrid, LLM only) across delays and traffic scenarios. The filter rejects advice that is too old, was made for a scene that has changed, or fails a time-to-collision check. A second experiment compares four open LLMs at their measured real latency, served with vLLM.

**Status:** work in progress (experiments running). Full instructions to reproduce every table and figure, including replay from the shipped LLM cache without a GPU, will be added with the final report (Dec 11, 2026).

## Layout
- `src/llmdelay/`: simulator setup, scenarios, delay layer, staleness filter, drivers (`policies/`), DiLu-style LLM driver (`llm/`)
- `scripts/`: DQN training/evaluation, experiment grid, analysis and figures
- `cluster/`: vLLM serving and Slurm job scripts (U-M Great Lakes)
- `configs/`: scenarios, LLM backends, filter thresholds, experiment grids
- `poster/`, `report/`: LaTeX sources

## License
MIT (see `LICENSE`). DiLu's released memories in `third_party/dilu/` are Apache-2.0.
