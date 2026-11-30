"""E5 mock sanity check: does scene prediction help a (mock) advisor at k = 2-8?

The mock advisors are IDM on the snapshot they are given, so with prediction they act on the
scene predicted for the arrival step. Tuning seeds only (100-109 by default), DQN base.

  python scripts/e5_mock_sanity.py                    # runs (resumable) and summarizes
  python scripts/e5_mock_sanity.py --summary-only

Writes results/raw/e5_mock_sanity.jsonl and results/summary/e5_mock_sanity.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from llmdelay.runner import load_rows, run_many
from llmdelay.scenarios import REPO_ROOT

HYBRIDS = ("hybrid_unfiltered", "hybrid_unfiltered_pred", "hybrid_filtered", "hybrid_filtered_pred")


def factory(cell: dict):
    """build_policy, plus llm_only with a mock advisor (B's llm_only builder only takes DiLu)."""
    from llmdelay.policies.factory import build_advisor, build_policy

    if cell["method"] == "llm_only":
        from llmdelay.policies.llm_only import LLMOnlyPolicy
        return LLMOnlyPolicy(build_advisor(cell), k=int(cell["k"]))
    return build_policy(cell)


def cells(seeds, ks, scenarios):
    out = []
    for sc in scenarios:
        for seed in seeds:
            for k in ks:
                for adv in ("mock", "noisymock"):
                    for m in HYBRIDS:
                        c = {"method": m, "scenario": sc, "seed": seed, "k": k, "base": "dqn", "advisor": adv}
                        if adv == "noisymock":
                            c["p_bad"] = 0.3
                        out.append(c)
                for m in ("llm_only", "llm_only_pred"):
                    out.append({"method": m, "scenario": sc, "seed": seed, "k": k, "advisor": "mock"})
    return out


def summarize(raw: Path, out_csv: Path) -> pd.DataFrame:
    df = pd.DataFrame(load_rows(raw))
    df["advisor"] = df["advisor"].fillna("mock")
    g = (df.groupby(["advisor", "method", "k"])
           .agg(collision=("collision", "mean"), distance=("distance", "mean"), n=("collision", "size"),
                applied=("advice_applied", "mean"))
           .reset_index())
    for r in ("age", "scene", "ttc"):
        col = f"advice_rejected_{r}"
        if col in df:
            g = g.merge(df.groupby(["advisor", "method", "k"])[col].mean().rename(f"rej_{r}").reset_index(),
                        on=["advisor", "method", "k"], how="left")
    g = g.round(3)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    g.to_csv(out_csv, index=False)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="100-109")
    ap.add_argument("--k", default="2,4,8")
    ap.add_argument("--scenarios", default="dense,brake,aggressive")
    ap.add_argument("--processes", type=int, default=6)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    seeds = list(range(lo, hi + 1))
    if any(s < 100 for s in seeds):
        raise SystemExit("tuning seeds only (>= 100); eval seeds 0-29 are reserved")
    raw = REPO_ROOT / "results/raw/e5_mock_sanity.jsonl"
    if not a.summary_only:
        cs = cells(seeds, [int(k) for k in a.k.split(",")], a.scenarios.split(","))
        run_many(factory, cs, raw, processes=a.processes, threads_per_process=a.threads)
    g = summarize(raw, REPO_ROOT / "results/summary/e5_mock_sanity.csv")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(g)


if __name__ == "__main__":
    main()
