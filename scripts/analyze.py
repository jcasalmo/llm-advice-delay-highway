"""Aggregate grid rows into the result tables (master plan §3.7).

Reads every results/raw/grid_main/*.jsonl and results/raw/grid_models/*.jsonl (plus any --extra
files), keeps the last row per cell_key, and writes results/summary/:
  main_table.csv    E1: method x scenario x k (LLM qwen38-27b) + the DQN-only rows
  model_table.csv   E2: model x method x k on brake (k_nat marked), with latency and k_nat
  paired_tests.csv  filtered vs unfiltered (and vs DQN) on the same seeds: McNemar + Wilcoxon
  fast_model_table.csv  E3 fast models (results/raw/grid_fast) on brake, paired McNemar vs the DQN
  short_prompt_table.csv  E4 short-answer prompt (results/raw/grid_short), vs the DQN and vs the CoT prompt
  ablation_table.csv  filter rule sets on brake (results/raw/grid_ablation), paired vs DQN and unfiltered
  cells_run.csv     n per cell (what actually ran)
Per cell: n, collision rate + Wilson 95% CI, distance / avg speed / steps + bootstrap 95% CI
(2 000 resamples), LLM calls per episode, parse-fail and check-prompt rates, advice applied,
rejections by reason (share of arrived advice), override rate.

  python scripts/analyze.py [--extra results/raw/foo.jsonl ...] [--main-llm qwen38-27b]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from llmdelay.metrics import bootstrap_ci, mcnemar, wilson_ci  # noqa: E402

SUMMARY = ROOT / "results" / "summary"
METHODS = ["dqn", "hybrid_unfiltered", "hybrid_filtered", "llm_only"]
SCENARIOS = ["dense", "brake", "aggressive"]
DROP_COLS = {"trace"}


def load_rows(paths) -> pd.DataFrame:
    rows = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        for line in open(p):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # torn last line of a killed job
            for c in DROP_COLS:
                r.pop(c, None)
            r["_file"] = p.name
            rows.append(r)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df = df.drop_duplicates("cell_key", keep="last")
    if "llm" not in df:
        df["llm"] = np.nan
    df["llm"] = df["llm"].fillna("none")
    return df


def default_paths(extra=()):
    raw = ROOT / "results" / "raw"
    return sorted(raw.glob("grid_main/*.jsonl")) + sorted(raw.glob("grid_models/*.jsonl")) + [Path(p) for p in extra]


def _mean(df, col):
    return float(df[col].mean()) if col in df and len(df) else np.nan


def summarize_cell(g: pd.DataFrame) -> dict:
    n = len(g)
    coll = g["collision"].astype(bool)
    p, lo, hi = wilson_ci(int(coll.sum()), n)
    out = {"n": n, "collision_rate": p, "collision_lo": lo, "collision_hi": hi}
    for col in ("distance", "avg_speed", "steps_survived"):
        m, l, h = bootstrap_ci(g[col].values)
        out.update({f"{col}_mean": m, f"{col}_lo": l, f"{col}_hi": h})
    out["min_ttc_median"] = float(g["min_ttc"].median()) if "min_ttc" in g else np.nan
    if "llm_calls" in g and g["llm_calls"].notna().any():
        q = g["llm_queries"].sum() if "llm_queries" in g else np.nan
        out.update({
            "llm_calls_per_ep": _mean(g, "llm_calls"),
            "llm_tokens_in_per_call": g["llm_tokens_in"].sum() / max(1, g["llm_calls"].sum()),
            "llm_tokens_out_per_call": g["llm_tokens_out"].sum() / max(1, g["llm_calls"].sum()),
            "llm_latency_mean_s": _mean(g, "llm_latency_mean"),
            "parse_fail_rate": g["parse_fails"].sum() / q if q else np.nan,
            "check_prompt_rate": (g["check_prompts"].sum() / q) if "check_prompts" in g and q else np.nan,
            "advice_applied_per_ep": _mean(g, "advice_applied"),
            "llm_cost_usd": float(g["llm_cost"].sum()) if "llm_cost" in g else 0.0,
        })
    if "advice_arrived" in g and g["advice_arrived"].notna().any():
        arr = g["advice_arrived"].sum()
        out["advice_arrived_per_ep"] = _mean(g, "advice_arrived")
        out["applied_share"] = g["advice_applied"].sum() / arr if arr else np.nan
        out["overrode_dqn_share"] = g["advice_overrode_dqn"].sum() / arr if arr else np.nan
        for r in ("age", "scene", "ttc"):
            c = f"advice_rejected_{r}"
            out[f"rejected_{r}_share"] = g[c].sum() / arr if c in g and arr else np.nan
            w = f"would_fail_{r}"
            out[f"would_fail_{r}_share"] = g[w].sum() / arr if w in g and arr else np.nan
    return out


def table(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    out = []
    for key, g in df.groupby(keys, dropna=False):
        out.append({**dict(zip(keys, key if isinstance(key, tuple) else (key,))), **summarize_cell(g)})
    t = pd.DataFrame(out)
    sort = []
    if "scenario" in t:
        t["_s"] = t["scenario"].map({s: i for i, s in enumerate(SCENARIOS)}).fillna(9)
        sort.append("_s")
    if "method" in t:
        t["_m"] = t["method"].map({m: i for i, m in enumerate(METHODS)}).fillna(9)
        sort.append("_m")
    t = t.sort_values(sort + [k for k in keys if k not in ("method", "scenario")]).drop(columns=sort)
    return t.reset_index(drop=True)


def paired_tests(A: pd.DataFrame, B: pd.DataFrame, name_a: str, name_b: str, match_k: bool = True) -> pd.DataFrame:
    """Pair rows of A and B on (scenario, seed) [and k]; per (scenario, k) of A: exact McNemar on
    collisions and Wilcoxon signed-rank on distance."""
    from scipy.stats import wilcoxon
    out = []
    on = ["scenario", "seed"] + (["k"] if match_k else [])
    m_all = A.merge(B, on=on, suffixes=("_a", "_b"))
    kcol = "k" if match_k else "k_a"
    for (scen, k), m in m_all.groupby(["scenario", kcol]):
        ca, cb = m["collision_a"].astype(bool), m["collision_b"].astype(bool)
        mc = mcnemar(ca, cb)
        d = m["distance_a"].astype(float) - m["distance_b"].astype(float)
        try:
            w = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        except ValueError:
            w = np.nan
        out.append({"scenario": scen, "k": int(k), "a": name_a, "b": name_b, "n_pairs": len(m),
                    "coll_a": ca.mean(), "coll_b": cb.mean(), "a_only_crash": mc["n10"], "b_only_crash": mc["n01"],
                    "mcnemar_p": mc["p"], "dist_diff_mean": float(d.mean()), "wilcoxon_p": w})
    return pd.DataFrame(out)


ABL_RULES = ["none", "age_only", "scene_only", "ttc_only", "scene_ttc", "full"]
ABL_LABEL = {"none": "no filter", "age_only": "age only", "scene_only": "scene only", "ttc_only": "TTC only",
             "scene_ttc": "scene + TTC", "full": "all (age+scene+TTC)"}


def ablation_table(df: pd.DataFrame, abl: pd.DataFrame, main_llm: str) -> pd.DataFrame:
    """Filter ablation (brake, k in the ablation grid): every rule set, plus the E1 unfiltered ("none")
    and all-rules ("full") hybrids, each paired by seed with the DQN and with the unfiltered hybrid."""
    ks = sorted(abl["k"].astype(int).unique())
    E = df[(df.llm == main_llm) & (df.scenario == "brake") & df.k.isin(ks)]
    unf = E[E.method == "hybrid_unfiltered"].assign(filter="none")
    full = E[(E.method == "hybrid_filtered") & (E["filter"].fillna("full") == "full")]
    rows = pd.concat([unf, full, abl.assign(k=abl["k"].astype(int))], ignore_index=True)
    dqn = df[(df.method == "dqn") & (df.scenario == "brake")]
    out = []
    for (rule, k), g in rows.groupby(["filter", "k"]):
        r = {"rules": rule, "label": ABL_LABEL.get(rule, rule), "k": int(k), **summarize_cell(g)}
        for name, B, match in (("dqn", dqn, False), ("unf", unf[unf.k == k], True)):
            if rule == "none" and name == "unf":
                continue
            t = paired_tests(g, B, rule, name, match_k=match)
            if len(t):
                t = t.iloc[0]
                r.update({f"vs_{name}_coll": t["coll_b"], f"vs_{name}_only_a_crash": t["a_only_crash"],
                          f"vs_{name}_only_b_crash": t["b_only_crash"], f"vs_{name}_mcnemar_p": t["mcnemar_p"],
                          f"vs_{name}_dist_diff": t["dist_diff_mean"], f"vs_{name}_wilcoxon_p": t["wilcoxon_p"]})
        out.append(r)
    t = pd.DataFrame(out)
    t["_r"] = t["rules"].map({x: i for i, x in enumerate(ABL_RULES)}).fillna(9)
    return t.sort_values(["k", "_r"]).drop(columns="_r").reset_index(drop=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--main-llm", default="qwen38-27b")
    ap.add_argument("--out", default=str(SUMMARY))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load_rows(default_paths(a.extra))
    if df.empty:
        print("analyze: no rows found")
        return
    df["k"] = df["k"].astype(int)
    df["llm"] = np.where(df["method"] == "dqn", "none", df["llm"])

    cells = df.groupby(["method", "scenario", "k", "llm"]).size().rename("n").reset_index()
    cells.to_csv(out / "cells_run.csv", index=False)

    main_df = df[(df["llm"] == a.main_llm) | (df["method"] == "dqn")]
    main_df = main_df[main_df["block"].fillna("").str.startswith("e1") | (main_df["method"] == "dqn")
                      | main_df["block"].isna()] if "block" in main_df else main_df
    main = table(main_df, ["method", "scenario", "k"])
    main.to_csv(out / "main_table.csv", index=False)

    # E2: brake, any model; qwen38 cells at k in {0,2,8} come from E1 (same cells)
    from natural_k import load as load_lat
    lat = load_lat().set_index("model")
    e2 = df[(df["scenario"] == "brake") & (df["llm"] != "none") & df["method"].isin(["llm_only", "hybrid_filtered"])]
    knat = lat["k_nat"].to_dict()
    e2 = e2[e2.apply(lambda r: r["k"] in (0, 2, 8) or r["k"] == knat.get(r["llm"], -99), axis=1)]
    mt = table(e2, ["llm", "method", "k"]) if len(e2) else pd.DataFrame()
    if len(mt):
        mt["is_k_nat"] = mt.apply(lambda r: r["k"] == knat.get(r["llm"]), axis=1)
        for c in ("label", "latency_mean_s", "latency_p90_s", "latency_token_est_s", "k_nat", "k_nat_token_est",
                  "calls_per_s_at_96"):
            mt[c] = mt["llm"].map(lat[c])
        mt = mt.rename(columns={"llm": "model"})
    mt.to_csv(out / "model_table.csv", index=False)

    # E3: fast models (results/raw/grid_fast), brake, k in {0,1,2,k_nat}; paired with the DQN on seeds
    fast = load_rows(sorted((ROOT / "results" / "raw").glob("grid_fast/*.jsonl")))
    if len(fast):
        fast["k"] = fast["k"].astype(int)
        ft = table(fast, ["llm", "method", "k"])
        ft["is_k_nat"] = ft.apply(lambda r: r["k"] == knat.get(r["llm"]), axis=1)
        for c in ("label", "params", "quant", "latency_mean_s", "latency_p90_s", "tokens_out_mean_all", "decode_tok_s",
                  "k_nat", "calls_per_s_at_96", "parse_ok_rate"):
            ft[c] = ft["llm"].map(lat[c]) if c in lat else np.nan
        dqn_b = df[(df.method == "dqn") & (df.scenario == "brake")]
        pt3 = []
        for (llm, m), g in fast.groupby(["llm", "method"]):
            t = paired_tests(g, dqn_b, m, "dqn", match_k=False)
            if len(t):
                pt3.append(t.assign(llm=llm, method=m)[["llm", "method", "k", "coll_b", "a_only_crash", "b_only_crash",
                                                        "mcnemar_p", "dist_diff_mean", "wilcoxon_p"]])
        if pt3:
            pt3 = pd.concat(pt3).rename(columns={"coll_b": "dqn_collision", "a_only_crash": "only_model_crash",
                                                 "b_only_crash": "only_dqn_crash", "mcnemar_p": "vs_dqn_mcnemar_p",
                                                 "dist_diff_mean": "vs_dqn_dist_diff", "wilcoxon_p": "vs_dqn_wilcoxon_p"})
            ft = ft.merge(pt3, on=["llm", "method", "k"], how="left")
        ft = ft.rename(columns={"llm": "model"})
        ft.to_csv(out / "fast_model_table.csv", index=False)
        with pd.option_context("display.width", 220, "display.max_rows", 60):
            print(ft[["model", "method", "k", "is_k_nat", "n", "collision_rate", "collision_lo", "collision_hi",
                      "distance_mean", "latency_mean_s", "vs_dqn_mcnemar_p"]].round(3).to_string(index=False))

    # E4: short-answer prompt (results/raw/grid_short), k in {0,1,k_nat}; paired on seeds with the DQN, the DQN +
    # lane-hold control (results/raw/grid_e5/dqn_hold_*, if present) and the same model's DiLu (CoT) rows at the same k
    short = load_rows(sorted((ROOT / "results" / "raw").glob("grid_short/*.jsonl")))
    if len(short):
        short["k"] = short["k"].astype(int)
        keys = ["llm", "scenario", "method", "k"]
        st = table(short, keys)
        st["base_model"] = st["llm"].str.replace("-short", "", regex=False)
        st["is_k_nat"] = st.apply(lambda r: r["k"] == knat.get(r["llm"]), axis=1)
        for c in ("latency_mean_s", "latency_p90_s", "tokens_out_mean_all", "decode_tok_s", "k_nat", "parse_ok_rate"):
            st[c] = st["llm"].map(lat[c]) if c in lat else np.nan
            st[f"cot_{c}"] = st["base_model"].map(lat[c]) if c in lat else np.nan
        dqn_all = df[df.method == "dqn"]
        hold = load_rows(sorted((ROOT / "results" / "raw").glob("grid_e5/dqn_hold_*.jsonl")))
        cot_all = pd.concat([df, fast], ignore_index=True) if len(fast) else df
        cot_all = cot_all[cot_all.method.isin(["llm_only", "hybrid_filtered", "hybrid_unfiltered"])]
        if "filter" in cot_all:
            cot_all = cot_all[(cot_all.method != "hybrid_filtered") | (cot_all["filter"].fillna("full") == "full")]

        def vs(g, B, name, match_k):
            out = []
            t = paired_tests(g, B, "short", name, match_k=match_k)
            for _, r in t.iterrows():
                out.append({"scenario": r["scenario"], "k": int(r["k"]), f"{name}_collision": r["coll_b"],
                            f"vs_{name}_only_model_crash": r["a_only_crash"], f"vs_{name}_only_{name}_crash": r["b_only_crash"],
                            f"vs_{name}_mcnemar_p": r["mcnemar_p"], f"vs_{name}_dist_diff": r["dist_diff_mean"],
                            f"vs_{name}_wilcoxon_p": r["wilcoxon_p"]})
            return out

        extra = []
        for (llm, m), g in short.groupby(["llm", "method"]):
            base = llm.replace("-short", "")
            rows = vs(g, dqn_all, "dqn", False)
            if len(hold):
                rows += vs(g, hold, "dqn_hold", False)
            c = cot_all[(cot_all.llm == base) & (cot_all.method == m)]
            if len(c):
                rows += vs(g, c, "cot", True)
            kc = knat.get(base)
            for sc in g.scenario.unique():
                ck = c[(c.k == kc) & (c.scenario == sc)] if kc is not None else c.iloc[0:0]
                if len(ck):
                    rows.append({"scenario": sc, "k": int(g[g.scenario == sc].k.min()), "cot_k_nat": kc,
                                 "cot_collision_at_cot_k_nat": float(ck.collision.astype(bool).mean())})
            extra += [{"llm": llm, "method": m, **r} for r in rows]
        if extra:
            ex = pd.DataFrame(extra).groupby(keys, as_index=False).first()
            st = st.merge(ex, on=keys, how="left")
        st = st.rename(columns={"llm": "model"})
        st.to_csv(out / "short_prompt_table.csv", index=False)
        with pd.option_context("display.width", 260, "display.max_rows", 80):
            cols = [c for c in ("model", "scenario", "method", "k", "is_k_nat", "n", "collision_rate", "distance_mean",
                                "latency_mean_s", "dqn_collision", "vs_dqn_mcnemar_p", "vs_dqn_wilcoxon_p",
                                "dqn_hold_collision", "vs_dqn_hold_mcnemar_p", "cot_collision", "vs_cot_mcnemar_p",
                                "cot_collision_at_cot_k_nat") if c in st]
            print(st[cols].round(3).to_string(index=False))

    E = df[df.llm == a.main_llm]
    sub = lambda m: E[E.method == m]
    tests = [paired_tests(sub("hybrid_filtered"), sub("hybrid_unfiltered"), "hybrid_filtered", "hybrid_unfiltered"),
             paired_tests(sub("hybrid_filtered"), sub("llm_only"), "hybrid_filtered", "llm_only")]
    dqn_rows = df[df.method == "dqn"]
    if len(dqn_rows):
        for m in ("hybrid_filtered", "hybrid_unfiltered", "llm_only"):
            tests.append(paired_tests(sub(m), dqn_rows, m, "dqn", match_k=False))
    pt = pd.concat([t for t in tests if len(t)], ignore_index=True) if any(len(t) for t in tests) else pd.DataFrame()
    pt.to_csv(out / "paired_tests.csv", index=False)

    abl = load_rows(sorted((ROOT / "results" / "raw").glob("grid_ablation/*.jsonl")))
    if len(abl):
        abl["k"] = abl["k"].astype(int)
        at = ablation_table(df, abl, a.main_llm)
        at.to_csv(out / "ablation_table.csv", index=False)
        with pd.option_context("display.width", 220, "display.max_rows", 50):
            print(at[["k", "label", "n", "collision_rate", "collision_lo", "collision_hi", "distance_mean",
                      "applied_share", "vs_dqn_mcnemar_p", "vs_dqn_wilcoxon_p", "vs_unf_mcnemar_p",
                      "vs_unf_wilcoxon_p"]].round(3).to_string(index=False))

    print(f"analyze: {len(df)} rows -> {out}/main_table.csv ({len(main)} cells), model_table.csv ({len(mt)}), "
          f"paired_tests.csv ({len(pt)}), cells_run.csv")
    show = main[["method", "scenario", "k", "n", "collision_rate", "collision_lo", "collision_hi", "distance_mean",
                 "avg_speed_mean"]].copy()
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(show.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
