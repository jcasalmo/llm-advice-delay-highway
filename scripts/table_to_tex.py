"""Write the report/poster numbers and tables from the result CSVs, so no number is typed by hand.

Reads results/summary/{main_table,model_table,paired_tests,cells_run}.csv and writes
  report/tables/numbers.tex   \\nm{key} macros (collision rates, CIs, distances, p-values, ...)
  report/tables/main.tex      Table: E1 collision rate per scenario x method x k
  report/tables/models.tex    Table: E2 per model: latency, k_nat, collision at k = 0 and k = k_nat
  report/tables/e2_tests.csv  E2 McNemar tests vs DQN at each model's k_nat

The E2 tests need the raw episode rows (results/raw/grid_models/*.jsonl + the DQN rows in
results/raw/grid_main/), which are not in the repo; when they are missing, the committed
report/tables/e2_tests.csv is reused.

  python scripts/table_to_tex.py
"""
from __future__ import annotations

import json
import sys
from math import comb
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUM = ROOT / "results" / "summary"
RAW = ROOT / "results" / "raw"
OUT = ROOT / "report" / "tables"

SCEN = ["dense", "brake", "aggressive"]
SCEN_LABEL = {"dense": "Dense", "brake": "Brake", "aggressive": "Aggr."}
KS = [0, 1, 2, 4, 8, 16]
M_SHORT = {"dqn": "dqn", "hybrid_unfiltered": "hu", "hybrid_filtered": "hf", "llm_only": "llm"}
M_LABEL = {"hybrid_unfiltered": "Unfiltered", "hybrid_filtered": "Filtered", "llm_only": "LLM only"}
MODELS = ["qwen38-27b", "qwen36-35b-a3b", "gemma4-31b", "gptoss-120b"]
M_KEY = {"qwen38-27b": "qwen38", "qwen36-35b-a3b": "qwen36", "gemma4-31b": "gemma4", "gptoss-120b": "gptoss"}


def rate(x: float) -> str:
    """0.8333 -> '.83', 1.0 -> '1.00' (the style used in FINDINGS.md)."""
    s = f"{x:.2f}"
    return s[1:] if s.startswith("0") else s


def pval(p: float) -> str:
    if p < 0.001:
        return "<0.001"
    if p < 0.1:
        return f"{p:.3f}"
    return f"{p:.2f}"


def pmath(p: float) -> str:
    """'$p<0.001$' or '$p=0.004$' for running text."""
    v = pval(p)
    return f"$p{v}$" if v.startswith("<") else f"$p={v}$"


def pct(x: float) -> str:
    return f"{100 * x:.0f}"


def mcnemar_p(a, b) -> float:
    n01 = sum((not x) and y for x, y in zip(a, b))
    n10 = sum(x and (not y) for x, y in zip(a, b))
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def load_rows(paths) -> pd.DataFrame:
    rows = {}
    for p in paths:
        for line in open(p):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            r.pop("trace", None)
            rows[r.get("cell_key", id(r))] = r  # last row per cell wins, as in analyze.py
    return pd.DataFrame(list(rows.values()))


def e2_tests(mt: pd.DataFrame) -> pd.DataFrame:
    cache = OUT / "e2_tests.csv"
    models = sorted((RAW / "grid_models").glob("*.jsonl")) if (RAW / "grid_models").exists() else []
    dqn_files = sorted((RAW / "grid_main").glob("dqn*.jsonl")) if (RAW / "grid_main").exists() else []
    if not models or not dqn_files:
        print(f"raw E2 rows not found; reusing {cache.relative_to(ROOT)}")
        return pd.read_csv(cache)
    raw = load_rows(models)
    main_raw = load_rows(sorted((RAW / "grid_main").glob("*.jsonl")))
    dqn = load_rows(dqn_files)
    dqn = dqn[dqn["method"] == "dqn"].set_index(["scenario", "seed"])["collision"]
    out = []
    for model in MODELS:
        knat = int(mt.loc[mt.model == model, "k_nat"].iloc[0])
        for method in ["llm_only", "hybrid_filtered"]:
            for k in sorted({0, 2, 8, knat}):
                src = raw
                g = src[(src.get("llm") == model) & (src.method == method) & (src.k == k) & (src.scenario == "brake")]
                if g.empty:  # qwen38 k in {0,2,8} are the E1 cells
                    g = main_raw[(main_raw.get("llm") == model) & (main_raw.method == method)
                                 & (main_raw.k == k) & (main_raw.scenario == "brake")]
                if g.empty:
                    continue
                g = g.set_index(["scenario", "seed"])
                idx = g.index.intersection(dqn.index)
                a = g.loc[idx, "collision"].astype(bool).tolist()
                b = dqn.loc[idx].astype(bool).tolist()
                out.append({"model": model, "method": method, "k": k, "is_k_nat": k == knat, "n_pairs": len(idx),
                            "coll": sum(a) / len(a), "coll_dqn": sum(b) / len(b), "mcnemar_p": mcnemar_p(a, b)})
    df = pd.DataFrame(out)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def main() -> None:
    main_t = pd.read_csv(SUM / "main_table.csv")
    model_t = pd.read_csv(SUM / "model_table.csv")
    tests = pd.read_csv(SUM / "paired_tests.csv")
    cells = pd.read_csv(SUM / "cells_run.csv")
    e2 = e2_tests(model_t)

    nm: dict[str, str] = {}

    # ---- E1 per cell ----
    for _, r in main_t.iterrows():
        m = M_SHORT[r.method]
        k = "x" if r.method == "dqn" else str(int(r.k))
        key = f"{m}:{r.scenario}:{k}"
        nm[f"cr:{key}"] = rate(r.collision_rate)
        nm[f"crlo:{key}"] = rate(r.collision_lo)
        nm[f"crhi:{key}"] = rate(r.collision_hi)
        nm[f"dist:{key}"] = f"{r.distance_mean:.0f}"
        nm[f"spd:{key}"] = f"{r.avg_speed_mean:.1f}"
        if r.method == "hybrid_filtered":
            nm[f"applied:{r.scenario}:{k}"] = pct(r.applied_share)
            for rule in ["age", "scene", "ttc"]:
                nm[f"rej{rule}:{r.scenario}:{k}"] = pct(r[f"rejected_{rule}_share"])
        if r.method in ("hybrid_unfiltered", "hybrid_filtered") and pd.notna(r.overrode_dqn_share):
            nm[f"override:{m}:{r.scenario}:{k}"] = pct(r.overrode_dqn_share)

    # pooled filter shares over the three scenarios (weighted by arrived advice)
    hf = main_t[main_t.method == "hybrid_filtered"].copy()
    hf["arr"] = hf.advice_arrived_per_ep * hf.n
    for k, g in hf.groupby("k"):
        w = g.arr.sum()
        nm[f"applied:all:{int(k)}"] = pct((g.applied_share * g.arr).sum() / w)
        for rule in ["age", "scene", "ttc"]:
            nm[f"rej{rule}:all:{int(k)}"] = pct((g[f"rejected_{rule}_share"] * g.arr).sum() / w)
        nm[f"rejall:all:{int(k)}"] = pct(1 - (g.applied_share * g.arr).sum() / w)
    k2 = hf[hf.k == 2]
    for col, name in [("rejected_scene_share", "rejscene"), ("rejected_ttc_share", "rejttc")]:
        nm[f"{name}:min:2"] = pct(k2[col].min())
        nm[f"{name}:max:2"] = pct(k2[col].max())
    nm["rejall:min:2"] = pct(1 - k2.applied_share.max())
    nm["rejall:max:2"] = pct(1 - k2.applied_share.min())
    hu0 = main_t[(main_t.method == "hybrid_unfiltered") & (main_t.k == 0)]
    hu0w = hu0.advice_arrived_per_ep * hu0.n
    nm["override:hu:all:0"] = pct((hu0.overrode_dqn_share * hu0w).sum() / hu0w.sum())

    # speed ranges at k = 0 for the LLM methods vs DQN
    llm0 = main_t[(main_t.method != "dqn") & (main_t.k == 0)]
    nm["spd:llm0:min"] = f"{llm0.avg_speed_mean.min():.0f}"
    nm["spd:llm0:max"] = f"{llm0.avg_speed_mean.max():.0f}"
    dq = main_t[main_t.method == "dqn"]
    nm["spd:dqn:min"] = f"{dq.avg_speed_mean.min():.0f}"
    nm["spd:dqn:max"] = f"{dq.avg_speed_mean.max():.0f}"

    # ---- paired tests ----
    for _, r in tests.iterrows():
        key = f"{M_SHORT[r.a]}-{M_SHORT[r.b]}:{r.scenario}:{int(r.k)}"
        nm[f"p:{key}"] = pval(r.mcnemar_p)
        nm[f"P:{key}"] = pmath(r.mcnemar_p)
        nm[f"w:{key}"] = pval(r.wilcoxon_p) if pd.notna(r.wilcoxon_p) else "--"
        nm[f"W:{key}"] = pmath(r.wilcoxon_p) if pd.notna(r.wilcoxon_p) else "--"
        nm[f"dd:{key}"] = f"{r.dist_diff_mean:+.0f}"
        nm[f"aonly:{key}"] = str(int(r.a_only_crash))
        nm[f"bonly:{key}"] = str(int(r.b_only_crash))

    # ---- E2 ----
    for _, r in model_t.iterrows():
        mk = M_KEY[r.model]
        m = M_SHORT[r.method]
        ks = [str(int(r.k))] + (["nat"] if bool(r.is_k_nat) else [])
        for k in ks:
            nm[f"e2cr:{mk}:{m}:{k}"] = rate(r.collision_rate)
            nm[f"e2crlo:{mk}:{m}:{k}"] = rate(r.collision_lo)
            nm[f"e2crhi:{mk}:{m}:{k}"] = rate(r.collision_hi)
            nm[f"e2dist:{mk}:{m}:{k}"] = f"{r.distance_mean:.0f}"
        nm[f"lat:{mk}"] = f"{r.latency_mean_s:.1f}"
        nm[f"knat:{mk}"] = str(int(r.k_nat))
        nm[f"label:{mk}"] = r.label
    for _, r in e2.iterrows():
        mk = M_KEY[r.model]
        m = M_SHORT[r.method]
        for k in [str(int(r.k))] + (["nat"] if bool(r.is_k_nat) else []):
            nm[f"e2p:{mk}:{m}:{k}"] = pval(r.mcnemar_p)
            nm[f"E2P:{mk}:{m}:{k}"] = pmath(r.mcnemar_p)
    lat = model_t.drop_duplicates("model")
    nm["lat:min"] = f"{lat.latency_mean_s.min():.0f}"
    nm["lat:max"] = f"{lat.latency_mean_s.max():.0f}"

    # ---- engineering ----
    llm_rows = pd.concat([main_t[main_t.method != "dqn"], model_t])
    nm["parsefail:max"] = pct(llm_rows.parse_fail_rate.max())
    chk = llm_rows[llm_rows.check_prompt_rate > 0].check_prompt_rate
    nm["check:min"] = pct(chk.min())
    nm["check:max"] = pct(chk.max())
    nm["episodes"] = f"{int(cells.n.sum()):,}".replace(",", "\\,")
    nm["cells"] = str(len(cells))
    nm["e1cells"] = str(len(main_t))
    nm["n"] = str(int(cells.n.min())) if cells.n.min() == cells.n.max() else f"{cells.n.min()}--{cells.n.max()}"

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "numbers.tex", "w") as f:
        f.write("% Generated by scripts/table_to_tex.py from results/summary/*.csv. Do not edit.\n")
        f.write("\\makeatletter\n\\providecommand{\\nm}[1]{\\@ifundefined{nm@#1}"
                "{\\textbf{??#1??}\\GenericWarning{}{Undefined number #1}}{\\csname nm@#1\\endcsname}}\n")
        for k, v in nm.items():
            if not v.startswith("$"):
                v = v.replace("<", "$<$")
            f.write(f"\\@namedef{{nm@{k}}}{{{v}}}\n")
        f.write("\\makeatother\n")

    # ---- Table: E1 ----
    sig = {}
    for _, r in tests[tests.b == "dqn"].iterrows():
        sig[(r.a, r.scenario, int(r.k))] = (r.mcnemar_p < 0.05, r.coll_a < r.coll_b)
    L = ["% Generated by scripts/table_to_tex.py from results/summary/main_table.csv + paired_tests.csv.",
         "\\begin{tabular}{@{}ll" + "c" * len(KS) + "@{}}", "\\toprule",
         " & & \\multicolumn{%d}{c}{advice delay $k$ (steps $=$ s)}\\\\" % len(KS),
         "\\cmidrule(l){3-%d}" % (2 + len(KS)),
         "Scen. & Driver & " + " & ".join(str(k) for k in KS) + "\\\\", "\\midrule"]
    for s in SCEN:
        d = main_t[(main_t.method == "dqn") & (main_t.scenario == s)].iloc[0]
        L.append(f"\\multirow{{4}}{{*}}{{{SCEN_LABEL[s]}}} & DQN only & \\multicolumn{{{len(KS)}}}{{c}}{{{rate(d.collision_rate)}"
                 f" [{rate(d.collision_lo)}, {rate(d.collision_hi)}]}}\\\\")
        for meth in ["hybrid_unfiltered", "hybrid_filtered", "llm_only"]:
            cells_ = []
            for k in KS:
                r = main_t[(main_t.method == meth) & (main_t.scenario == s) & (main_t.k == k)].iloc[0]
                v = rate(r.collision_rate)
                is_sig, lower = sig.get((meth, s, k), (False, False))
                if is_sig and lower:
                    v = f"\\textbf{{{v}}}"
                elif is_sig:
                    v = f"{v}$^\\dagger$"
                cells_.append(v)
            L.append(f" & {M_LABEL[meth]} & " + " & ".join(cells_) + "\\\\")
        if s != SCEN[-1]:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "main.tex").write_text("\n".join(L) + "\n")

    # ---- Table: E2 ----
    L = ["% Generated by scripts/table_to_tex.py from results/summary/model_table.csv + report/tables/e2_tests.csv.",
         "\\begin{tabular}{@{}lccccc@{}}", "\\toprule",
         " & & & \\multicolumn{3}{c}{collision rate (brake)}\\\\", "\\cmidrule(l){4-6}",
         "Model & lat. (s) & $k_{\\mathrm{nat}}$ & $k{=}0$ & LLM only & Filtered\\\\",
         " & & & LLM only & $k{=}k_{\\mathrm{nat}}$ & $k{=}k_{\\mathrm{nat}}$\\\\", "\\midrule"]
    order = model_t.drop_duplicates("model").sort_values("latency_mean_s")
    for _, r in order.iterrows():
        mk = M_KEY[r.model]
        v0 = nm[f"e2cr:{mk}:llm:0"]
        vl = nm[f"e2cr:{mk}:llm:nat"]
        vf = nm[f"e2cr:{mk}:hf:nat"]

        def mark(v, m, k):
            row = e2[(e2.model == r.model) & (e2.method == m) & (e2.k == k)]
            if row.empty or row.mcnemar_p.iloc[0] >= 0.05:
                return v
            return f"\\textbf{{{v}}}" if row.coll.iloc[0] < row.coll_dqn.iloc[0] else f"{v}$^\\dagger$"
        kn = int(r.k_nat)
        L.append(f"{r.label} & {r.latency_mean_s:.1f} & {kn} & {mark(v0, 'llm_only', 0)} & "
                 f"{mark(vl, 'llm_only', kn)} & {mark(vf, 'hybrid_filtered', kn)}\\\\")
    d = main_t[(main_t.method == "dqn") & (main_t.scenario == "brake")].iloc[0]
    L += ["\\midrule", f"DQN only & -- & -- & \\multicolumn{{3}}{{c}}{{{rate(d.collision_rate)}}}\\\\",
          "\\bottomrule", "\\end{tabular}"]
    (OUT / "models.tex").write_text("\n".join(L) + "\n")
    print(f"wrote {len(nm)} numbers, main.tex, models.tex to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
