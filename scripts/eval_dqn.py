"""Evaluate a DQN checkpoint (greedy) through the standard runner.

  python scripts/eval_dqn.py --model models/ckpt/cnn_v1/ckpt_50000_steps.zip --seeds 100-109   # tuning seeds
  python scripts/eval_dqn.py --model models/dqn_final.zip --seeds 0-29 --csv results/summary/dqn_eval.csv
  python scripts/eval_dqn.py --sweep models/ckpt/cnn_v1 --seeds 100-109   # every checkpoint in a run

Rows go to results/raw/eval_dqn/<model-tag>.jsonl (resumable); --compare-idm adds the IDM
driver on the same seeds.
"""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _seeds(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def evaluate(model: Path, seeds, scenarios, processes, threads, compare_idm=False, tag=None):
    from llmdelay.policies.factory import build_policy
    from llmdelay.runner import load_rows, run_many

    model = Path(model).resolve()
    tag = tag or f"{model.parent.name}__{model.stem}"
    out = ROOT / "results" / "raw" / "eval_dqn" / f"{tag}.jsonl"
    rel = str(model.relative_to(ROOT)) if model.is_relative_to(ROOT) else str(model)
    cells = [{"method": "dqn", "scenario": sc, "seed": s, "k": -1, "dqn_model": rel}
             for sc in scenarios for s in seeds]
    if compare_idm:
        cells += [{"method": "idm", "scenario": sc, "seed": s, "k": -1} for sc in scenarios for s in seeds]
    run_many(build_policy, cells, out, processes=processes, threads_per_process=threads, progress=False)
    df = load_rows(out)
    df = df[df["seed"].isin(seeds) & df["scenario"].isin(scenarios)]
    return df


def summarize(df):
    return (df.groupby(["method", "scenario"])
            .agg(collision=("collision", "mean"), distance=("distance", "mean"),
                 avg_speed=("avg_speed", "mean"), steps=("steps_survived", "mean"), n=("seed", "size"))
            .round(3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "dqn_final.zip"))
    ap.add_argument("--sweep", default=None, help="evaluate every ckpt_*.zip (+ final.zip) in this dir")
    ap.add_argument("--seeds", default="100-109")
    ap.add_argument("--scenarios", default="dense,brake,aggressive")
    ap.add_argument("--processes", type=int, default=6)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--compare-idm", action="store_true")
    ap.add_argument("--csv", default=None, help="write the (dqn) rows to this CSV")
    a = ap.parse_args()
    seeds, scenarios = _seeds(a.seeds), a.scenarios.split(",")
    if a.csv and set(seeds) != set(range(30)):
        print("note: --csv with non-eval seeds")
    if a.sweep:
        import pandas as pd
        d = Path(a.sweep)
        models = sorted(d.glob("ckpt_*_steps.zip"), key=lambda p: int(p.stem.split("_")[1]))
        if (d / "final.zip").exists():
            models.append(d / "final.zip")
        rows = []
        for m in models:
            df = evaluate(m, seeds, scenarios, a.processes, a.threads)
            df = df[df["method"] == "dqn"]
            g = df.groupby("scenario")[["collision", "distance"]].mean()
            rows.append({"model": m.name, **{f"coll_{s}": g.loc[s, "collision"] for s in g.index},
                         "coll_mean": df["collision"].mean(), "dist_mean": df["distance"].mean(),
                         "speed_mean": df["avg_speed"].mean()})
            print(rows[-1], flush=True)
        out = pd.DataFrame(rows)
        dest = ROOT / "results" / "summary" / f"dqn_sweep_{d.name}.csv"
        out.to_csv(dest, index=False)
        print(out.round(3).to_string(index=False))
        return
    df = evaluate(Path(a.model), seeds, scenarios, a.processes, a.threads, a.compare_idm)
    print(summarize(df).to_string())
    if a.csv:
        cols_first = ["method", "scenario", "seed", "k", "collision", "steps_survived", "distance",
                      "avg_speed", "min_ttc", "brake_t"]
        d = df[df["method"] == "dqn"].sort_values(["scenario", "seed"])
        d = d[cols_first + [c for c in d.columns if c not in cols_first]]
        Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
        d.to_csv(a.csv, index=False)
        print(f"wrote {a.csv} ({len(d)} rows)")


if __name__ == "__main__":
    main()
