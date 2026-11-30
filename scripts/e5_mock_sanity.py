"""E5 mock sanity check: does scene prediction help a (mock) advisor at k = 2-8?

The mock advisors are IDM on the snapshot they are given, so with prediction they act on the
scene predicted for the arrival step. Tuning seeds only (100-109 by default), DQN base.
Each hybrid runs with lane_hold false/true (the base may not change lanes while a query is
pending; blocked lane changes become SLOWER, or the DQN's best lane-keeping Q-value action for
lane_hold_action=q), giving the 2x2 prediction x lane-hold design; controls: DQN alone and DQN +
lane hold (no LLM) in the three substitute modes.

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
                        for hold in (None, "slower", "q"):
                            c = {"method": m, "scenario": sc, "seed": seed, "k": k, "base": "dqn", "advisor": adv}
                            if adv == "noisymock":
                                c["p_bad"] = 0.3
                            if hold:  # cells without the fields keep their original keys (resume)
                                c["lane_hold"] = True
                                if hold != "slower":  # slower is the default
                                    c["lane_hold_action"] = hold
                            out.append(c)
                for m in ("llm_only", "llm_only_pred"):
                    out.append({"method": m, "scenario": sc, "seed": seed, "k": k, "advisor": "mock"})
            out.append({"method": "dqn", "scenario": sc, "seed": seed, "k": -1})
            out.append({"method": "dqn", "scenario": sc, "seed": seed, "k": -1, "lane_hold": True})
            for mode in ("q", "idle"):
                out.append({"method": "dqn", "scenario": sc, "seed": seed, "k": -1, "lane_hold": True,
                            "lane_hold_action": mode})
    return out


def summarize(raw: Path, out_csv: Path) -> pd.DataFrame:
    df = pd.DataFrame(load_rows(raw))
    df["advisor"] = df["advisor"].fillna("none").where(df["method"] == "dqn", df["advisor"].fillna("mock"))
    df["lane_hold"] = df["lane_hold"].fillna(False).astype(bool) if "lane_hold" in df else False
    df["hold"] = "none"
    if "lane_hold_action" in df:
        df.loc[df.lane_hold, "hold"] = df.loc[df.lane_hold, "lane_hold_action"].replace("", None).fillna("slower")
    keys = ["advisor", "method", "hold", "k"]
    g = (df.groupby(keys)
           .agg(collision=("collision", "mean"), distance=("distance", "mean"), n=("collision", "size"),
                lane_changes=("n_left", "mean"), applied=("advice_applied", "mean"))
           .reset_index())
    g["lane_changes"] = (df.groupby(keys)[["n_left", "n_right"]].sum().sum(axis=1)
                         / df.groupby(keys).size()).values
    if "advice_same_lane" in df:
        s = df.groupby(keys)[["advice_same_lane", "advice_arrived"]].sum()
        g = g.merge((s.advice_same_lane / s.advice_arrived).rename("same_lane_rate").reset_index(), on=keys, how="left")
    for r in ("age", "scene", "ttc"):
        col = f"advice_rejected_{r}"
        if col in df:
            g = g.merge(df.groupby(keys)[col].mean().rename(f"rej_{r}").reset_index(), on=keys, how="left")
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
