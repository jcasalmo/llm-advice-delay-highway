"""Write the report/poster numbers and tables from the result CSVs, so no number is typed by hand.

Reads results/summary/{main_table,model_table,paired_tests,cells_run,ablation_table,
fast_model_table,latency_table,short_prompt_table}.csv and writes
  report/tables/numbers.tex   \\nm{key} macros (collision rates, CIs, distances, p-values, ...)
  report/tables/main.tex      Table: E1 collision rate per scenario x method x k
  report/tables/models.tex    Table: E2 + E3, all nine models: latency, tokens, k_nat, collision at k = 0 and k_nat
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
M_KEY = {"qwen38-27b": "qwen38", "qwen36-35b-a3b": "qwen36", "gemma4-31b": "gemma4", "gptoss-120b": "gptoss",
         # E3 (fast models)
         "gptoss-20b": "gptoss20", "qwen35-4b": "qwen354b", "gemma4-e4b": "gemma4e4b", "gpt4o-mini": "gpt4omini",
         "qwen35-9b": "qwen359b"}
AB_KEY = {"none": "none", "age_only": "age", "scene_only": "scene", "ttc_only": "ttc", "scene_ttc": "scttc",
          "full": "full"}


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
    half = ((main_t.collision_hi - main_t.collision_lo) / 2).max()
    nm["cihalf:max"] = f"{half:.2f}"[1:]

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

    # ---- latency of all nine models (E2 + E3) ----
    lat_t = pd.read_csv(SUM / "latency_table.csv")
    lat_t = lat_t[~lat_t.model.str.endswith("-short")]  # E4 short-answer backends are handled below
    for _, r in lat_t.iterrows():
        mk = M_KEY[r.model]
        nm[f"lat:{mk}"] = f"{r.latency_mean_s:.1f}"
        nm[f"knat:{mk}"] = str(int(r.k_nat))
        nm[f"tok:{mk}"] = f"{r.tokens_out_mean_all:.0f}"
        nm[f"tps:{mk}"] = f"{r.decode_tok_s:.0f}"
        nm[f"capped:{mk}"] = pct(r.hit_max_tokens_rate)
    import math
    for _, r in lat_t.iterrows():
        nm[f"knatp90:{M_KEY[r.model]}"] = str(math.ceil(r.latency_p90_s))
    nm["ntimed:min"] = str(int(lat_t.n_timed.min()))
    nm["ntimed:max"] = str(int(lat_t.n_timed.max()))
    open_ = lat_t[~lat_t.model.str.startswith("gpt4o")]
    nm["lat:min"] = f"{open_.latency_mean_s.min():.1f}"
    nm["lat:max"] = f"{open_.latency_mean_s.max():.1f}"
    nm["nmodels"] = str(len(lat_t))
    small = lat_t[lat_t.model.isin(["qwen35-4b", "gemma4-e4b"])]
    nm["tps:small:min"] = f"{small.decode_tok_s.min():.0f}"
    nm["tps:small:max"] = f"{small.decode_tok_s.max():.0f}"
    nm["tok:small:min"] = f"{small.tokens_out_mean_all.min():.0f}"
    nm["tok:small:max"] = f"{small.tokens_out_mean_all.max():.0f}"
    nm["lat:small:min"] = f"{small.latency_mean_s.min():.0f}"
    nm["lat:small:max"] = f"{small.latency_mean_s.max():.0f}"

    # ---- E3: fast models (brake, paired McNemar vs the DQN in the CSV) ----
    fast_t = pd.read_csv(SUM / "fast_model_table.csv")
    for _, r in fast_t.iterrows():
        mk = M_KEY[r.model]
        m = M_SHORT[r.method]
        for k in [str(int(r.k))] + (["nat"] if bool(r.is_k_nat) else []):
            nm[f"e3cr:{mk}:{m}:{k}"] = rate(r.collision_rate)
            nm[f"e3dist:{mk}:{m}:{k}"] = f"{r.distance_mean:.0f}"
            nm[f"e3p:{mk}:{m}:{k}"] = pval(r.vs_dqn_mcnemar_p)
            nm[f"E3P:{mk}:{m}:{k}"] = pmath(r.vs_dqn_mcnemar_p)
    nm["episodes:e3"] = str(int(fast_t.n.sum()))
    ran = set(model_t.model) | set(fast_t.model)
    nm["nmodels:run"] = str(len(ran))

    # ---- E4: short-answer prompt (gpt-4o-mini, API), paired vs the DQN in the CSV ----
    sp_path = SUM / "short_prompt_table.csv"
    short_t = pd.read_csv(sp_path) if sp_path.exists() else pd.DataFrame()
    for _, r in short_t.iterrows():
        m = M_SHORT[r.method]
        for k in [str(int(r.k))] + (["nat"] if int(r.k) == int(r.k_nat) else []):
            key = f"{r.scenario}:{m}:{k}"
            nm[f"e4cr:{key}"] = rate(r.collision_rate)
            nm[f"e4dist:{key}"] = f"{r.distance_mean:.0f}"
            nm[f"e4spd:{key}"] = f"{r.avg_speed_mean:.1f}"
            nm[f"E4P:{key}"] = pmath(r.vs_dqn_mcnemar_p)
            nm[f"E4Phold:{key}"] = pmath(r.vs_dqn_hold_mcnemar_p)
            if pd.notna(r.cot_collision):
                nm[f"e4cot:{key}"] = rate(r.cot_collision)
                nm[f"E4Pcot:{key}"] = pmath(r.vs_cot_mcnemar_p)
    if not short_t.empty:
        r0 = short_t.iloc[0]
        nm["e4lat"] = f"{r0.latency_mean_s:.2f}"
        nm["e4latp90"] = f"{r0.latency_p90_s:.2f}"
        nm["e4latcot"] = f"{r0.cot_latency_mean_s:.1f}"
        nm["e4tok"] = f"{r0.tokens_out_mean_all:.0f}"
        nm["e4tokcot"] = f"{r0.cot_tokens_out_mean_all:.0f}"
        nm["e4knat"] = str(int(r0.k_nat))
        nm["e4latrun:min"] = f"{short_t.llm_latency_mean_s.min():.1f}"
        nm["e4latrun:max"] = f"{short_t.llm_latency_mean_s.max():.1f}"
        kn = short_t[short_t.k == short_t.k_nat]
        nm["e4spd:nat:min"] = f"{kn.avg_speed_mean.min():.0f}"
        nm["e4spd:nat:max"] = f"{kn.avg_speed_mean.max():.0f}"
        nm["e4pmax:nat"] = pval(kn.vs_dqn_mcnemar_p.max())
        nm["episodes:e4"] = str(int(short_t.n.sum()))

    # ---- filter ablation (brake, Qwen3.8-27B; 'none' and 'full' are the E1 cells) ----
    ab_t = pd.read_csv(SUM / "ablation_table.csv")
    for _, r in ab_t.iterrows():
        key = f"{AB_KEY[r.rules]}:{int(r.k)}"
        nm[f"abcr:{key}"] = rate(r.collision_rate)
        nm[f"abdist:{key}"] = f"{r.distance_mean:.0f}"
        nm[f"abapp:{key}"] = pct(r.applied_share)
        nm[f"abrejscene:{key}"] = pct(r.rejected_scene_share)
        nm[f"abp:dqn:{key}"] = pval(r.vs_dqn_mcnemar_p)
        nm[f"abP:dqn:{key}"] = pmath(r.vs_dqn_mcnemar_p)
        nm[f"abW:dqn:{key}"] = pmath(r.vs_dqn_wilcoxon_p)
        if pd.notna(r.vs_unf_mcnemar_p):
            nm[f"abP:unf:{key}"] = pmath(r.vs_unf_mcnemar_p)
            nm[f"abW:unf:{key}"] = pmath(r.vs_unf_wilcoxon_p)
    new_ab = ab_t[~ab_t.rules.isin(["none", "full"])]
    nm["episodes:abl"] = str(int(new_ab.n.sum()))
    nm["abpmin:dqn"] = pval(ab_t[ab_t.rules != "none"].vs_dqn_mcnemar_p.min())

    # ---- engineering ----
    llm_rows = pd.concat([main_t[main_t.method != "dqn"], model_t])
    nm["parsefail:max"] = pct(llm_rows.parse_fail_rate.max())
    chk = llm_rows[llm_rows.check_prompt_rate > 0].check_prompt_rate
    nm["check:min"] = pct(chk.min())
    nm["check:max"] = pct(chk.max())
    nm["episodes"] = f"{int(cells.n.sum()):,}".replace(",", "\\,")
    nm["cells"] = str(len(cells))
    tot = int(cells.n.sum()) + int(new_ab.n.sum()) + int(fast_t.n.sum()) + (int(short_t.n.sum()) if not short_t.empty else 0)
    nm["episodes:all"] = f"{tot:,}".replace(",", "\\,")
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

    # ---- Table: E2 + E3, every model at k = 0 and at its own k_nat (brake) ----
    e2sig = {(r.model, r.method, int(r.k)): (r.mcnemar_p, r.coll, r.coll_dqn) for _, r in e2.iterrows()}
    for _, r in fast_t.iterrows():
        e2sig[(r.model, r.method, int(r.k))] = (r.vs_dqn_mcnemar_p, r.collision_rate, r.dqn_collision)

    def mark(model, method, k):
        p, c, cd = e2sig[(model, method, k)]
        v = rate(c)
        if p >= 0.05:
            return v
        return f"\\textbf{{{v}}}" if c < cd else f"{v}$^\\dagger$"

    short = {"Qwen3.6-35B-A3B": "Qwen3.6-35B-A3B", "gpt-4o-mini (API)": "gpt-4o-mini (API)"}
    L = ["% Generated by scripts/table_to_tex.py from results/summary/{latency_table,model_table,fast_model_table}.csv"
         " + report/tables/e2_tests.csv.",
         "\\begin{tabular}{@{}lrrrccc@{}}", "\\toprule",
         " & & & & & \\multicolumn{2}{c}{collision, $k{=}0\\to k_{\\mathrm{nat}}$}\\\\", "\\cmidrule(l){6-7}",
         "Model & lat. & tok. & tok/s & $k_{\\mathrm{nat}}$ & LLM only & Filtered\\\\", "\\midrule"]
    for _, r in lat_t.sort_values("latency_mean_s").iterrows():
        kn = int(r.k_nat)
        if (r.model, "llm_only", 0) in e2sig and (r.model, "llm_only", kn) in e2sig:
            cl = f"{mark(r.model, 'llm_only', 0)}$\\to${mark(r.model, 'llm_only', kn)}"
            cf = f"{mark(r.model, 'hybrid_filtered', 0)}$\\to${mark(r.model, 'hybrid_filtered', kn)}"
        else:
            cl, cf = "\\multicolumn{2}{c}{not run: fails parsing}", None
        row = f"{short.get(r.label, r.label)} & {r.latency_mean_s:.1f} & {r.tokens_out_mean_all:.0f} & {r.decode_tok_s:.0f} & {kn} & {cl}"
        L.append(row + (f" & {cf}" if cf else "") + "\\\\")
    sb = short_t[short_t.scenario == "brake"] if not short_t.empty else short_t
    if not sb.empty:
        def e4(method, k):
            r = sb[(sb.method == method) & (sb.k == k)].iloc[0]
            v = rate(r.collision_rate)
            if r.vs_dqn_mcnemar_p < 0.05:
                v = f"\\textbf{{{v}}}" if r.collision_rate < r.dqn_collision else f"{v}$^\\dagger$"
            return v
        r0 = sb.iloc[0]
        kn = int(r0.k_nat)
        L += ["\\midrule", f"gpt-4o-mini, short & {r0.latency_mean_s:.1f} & {r0.tokens_out_mean_all:.0f} & -- & {kn} & "
              f"{e4('llm_only', 0)}$\\to${e4('llm_only', kn)} & {e4('hybrid_filtered', 0)}$\\to${e4('hybrid_filtered', kn)}\\\\"]
    d = main_t[(main_t.method == "dqn") & (main_t.scenario == "brake")].iloc[0]
    L += ["\\midrule", f"DQN only & & & & & \\multicolumn{{2}}{{c}}{{{rate(d.collision_rate)}}}\\\\",
          "\\bottomrule", "\\end{tabular}"]
    (OUT / "models.tex").write_text("\n".join(L) + "\n")
    print(f"wrote {len(nm)} numbers, main.tex, models.tex to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
