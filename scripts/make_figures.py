"""Figures F1-F7 + scenario thumbnails (session C), from results/summary/*.csv and raw traces.

  python scripts/make_figures.py                    # all figures that have data
  python scripts/make_figures.py --only F1,F7       # some
  python scripts/make_figures.py --scenarios        # figures/scenario_{dense,brake,aggressive}.png

Poster versions (sizes from STATUS.md S5) go to figures/F*.pdf (+ .png, 300 dpi); report
versions at IEEE column width (3.5 in) to figures/col/F*.pdf. A figure whose data does not exist
yet is skipped with a message (never a placeholder). Colours (Okabe-Ito, colour-blind safe) are
fixed per method and per model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.lines

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

KS = [0, 1, 2, 4, 8, 16]
SCENARIOS = ["dense", "brake", "aggressive"]
SCEN_LABEL = {"dense": "Dense traffic", "brake": "Sudden braking", "aggressive": "Aggressive traffic"}
METHOD = {  # label, colour, marker
    "dqn": ("DQN only", "#0072B2", None),
    "hybrid_unfiltered": ("Unfiltered hybrid", "#E69F00", "s"),
    "hybrid_filtered": ("Filtered hybrid", "#009E73", "o"),
    "llm_only": ("LLM only", "#D55E00", "^"),
}
MODEL = {  # label, colour
    "qwen38-27b": ("Qwen3.8-27B", "#D55E00"),
    "qwen36-35b-a3b": ("Qwen3.6-35B-A3B", "#CC79A7"),
    "gemma4-31b": ("Gemma-4-31B", "#56B4E9"),
    "gptoss-120b": ("gpt-oss-120b", "#E69F00"),
    # E3 fast models (square markers)
    "gptoss-20b": ("gpt-oss-20b", "#8C510A"),
    "qwen35-9b": ("Qwen3.5-9B", "#009E73"),
    "qwen35-4b": ("Qwen3.5-4B", "#88CCAA"),
    "gemma4-e4b": ("Gemma-4-E4B", "#332288"),
    "gpt4o-mini": ("gpt-4o-mini (API)", "#777777"),
}
E3_MODELS = ("gptoss-20b", "qwen35-9b", "qwen35-4b", "gemma4-e4b", "gpt4o-mini")
REJECT = {"age": ("Too old (age)", "#CC79A7"), "scene": ("Scene changed", "#56B4E9"), "ttc": ("Unsafe (TTC/gap)", "#D55E00")}
POSTER = {"F1": (10, 7), "F2": (5, 3.6), "F3": (5, 3.6), "F4": (5, 4.4), "F5": (5, 4.4), "F6": (8, 3.8), "F7": (8, 4.6)}
COL_W = 3.5


def style(scale: float = 1.0):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 11 * scale, "axes.titlesize": 11.5 * scale, "axes.labelsize": 11 * scale,
        "xtick.labelsize": 10 * scale, "ytick.labelsize": 10 * scale, "legend.fontsize": 10 * scale,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "grid.linewidth": 0.6, "lines.linewidth": 2.0 * max(scale, 0.6), "lines.markersize": 6 * max(scale, 0.6),
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    })


def save(fig, name: str, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"  wrote {out / name}.pdf/.png")


def kpos(k):
    return KS.index(k) if k in KS else np.nan


def k_axis(ax, label=True):
    ax.set_xticks(range(len(KS)))
    ax.set_xticklabels([str(k) for k in KS])
    if label:
        ax.set_xlabel("Advice delay k (steps = s)")


def n_note(t: pd.DataFrame) -> str:
    n = t["n"].astype(int)
    return f"n = {n.min()}" if n.min() == n.max() else f"n = {n.min()}–{n.max()} per point"


# ---------------- F1-F3: metric vs k, one panel per scenario ----------------
def metric_vs_k(main: pd.DataFrame, metric: str, ylabel: str, size, prop: bool, ncol_leg=4, title=True):
    fig, axes = plt.subplots(1, 3, figsize=size, sharey=True)
    for ax, scen in zip(axes, SCENARIOS):
        t = main[main.scenario == scen]
        for m in ("hybrid_unfiltered", "hybrid_filtered", "llm_only"):
            g = t[t.method == m].sort_values("k")
            g = g[g.k.isin(KS)]
            if g.empty:
                continue
            lab, col, mk = METHOD[m]
            x = g.k.map(kpos)
            y, lo, hi = (g[f"{metric}_rate"], g[f"{metric}_lo"], g[f"{metric}_hi"]) if prop else \
                (g[f"{metric}_mean"], g[f"{metric}_lo"], g[f"{metric}_hi"])
            ax.plot(x, y, color=col, marker=mk, label=lab)
            ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
        d = t[t.method == "dqn"]
        if len(d):
            lab, col, _ = METHOD["dqn"]
            y, lo, hi = (d[f"{metric}_rate"], d[f"{metric}_lo"], d[f"{metric}_hi"]) if prop else \
                (d[f"{metric}_mean"], d[f"{metric}_lo"], d[f"{metric}_hi"])
            ax.axhline(float(y.iloc[0]), color=col, ls="--", label=lab)
            ax.axhspan(float(lo.iloc[0]), float(hi.iloc[0]), color=col, alpha=0.08, lw=0)
        k_axis(ax, label=ax is axes[1])  # one shared x label (three overlap at small widths)
        if title:
            ax.set_title(SCEN_LABEL[scen])
        if prop:
            ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel(ylabel)
    h, l = axes[0].get_legend_handles_labels()
    for ax in axes[1:]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    order = [METHOD[m][0] for m in ("dqn", "hybrid_unfiltered", "hybrid_filtered", "llm_only")]
    hl = sorted(zip(h, l), key=lambda p: order.index(p[1]) if p[1] in order else 9)
    fig.legend([p[0] for p in hl], [p[1] for p in hl], loc="upper center", ncol=ncol_leg, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95 if size[1] > 5 else 0.88))
    fig.text(0.995, 0.005, n_note(main) + ", 95% CI", ha="right", va="bottom", fontsize=plt.rcParams["font.size"] * 0.75,
             color="0.4")
    return fig


def fig_F1(main, out, col=False):
    size = (COL_W, 2.4) if col else POSTER["F1"]
    fig = metric_vs_k(main, "collision", "Collision rate", size, True, ncol_leg=2 if col else 4)
    save(fig, "F1", out)


def fig_F2(main, out, col=False):
    size = (COL_W, 2.0) if col else POSTER["F2"]
    fig = metric_vs_k(main, "distance", "Distance (m)", size, False, ncol_leg=2)
    save(fig, "F2", out)


def fig_F3(main, out, col=False):
    size = (COL_W, 2.0) if col else POSTER["F3"]
    fig = metric_vs_k(main, "avg_speed", "Mean speed (m/s)", size, False, ncol_leg=2)
    save(fig, "F3", out)


# ---------------- F4: rejections by reason ----------------
def fig_F4(main, out, col=False, raw: pd.DataFrame | None = None):
    f = main[(main.method == "hybrid_filtered") & main.k.isin(KS)]
    if f.empty or "rejected_age_share" not in f:
        print("  F4: no filtered-hybrid rows yet, skipped")
        return
    # pool scenarios, weighting by arrived advice
    w = f["advice_arrived_per_ep"] * f["n"]
    agg = {}
    for k, g in f.groupby("k"):
        ww = w.loc[g.index]
        agg[k] = {r: float((g[f"rejected_{r}_share"] * ww).sum() / ww.sum()) for r in REJECT}
        agg[k]["applied"] = float((g["applied_share"] * ww).sum() / ww.sum())
    fig, ax = plt.subplots(figsize=(COL_W, 2.6) if col else POSTER["F4"])
    x = np.arange(len(KS))
    bottom = np.zeros(len(KS))
    for r, (lab, colr) in REJECT.items():
        v = np.array([agg.get(k, {}).get(r, np.nan) for k in KS]) * 100
        ax.bar(x, np.nan_to_num(v), bottom=bottom, color=colr, label=lab, width=0.7)
        bottom += np.nan_to_num(v)
    ap = np.array([agg.get(k, {}).get("applied", np.nan) for k in KS]) * 100
    ax.plot(x, ap, color=METHOD["hybrid_filtered"][1], marker="o", label="Applied", lw=2)
    k_axis(ax)
    ax.set_ylabel("% of arrived advice")
    ax.set_ylim(0, 105)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, ncol=2,
              fontsize=plt.rcParams["legend.fontsize"] * 0.9)
    ax.set_title("Filtered hybrid: why advice was rejected")
    save(fig, "F4", out)


# ---------------- F5: delta collision heatmap ----------------
def fig_F5(main, out, col=False):
    f = main[(main.method == "hybrid_filtered") & main.k.isin(KS)]
    d = main[main.method == "dqn"]
    if f.empty or d.empty:
        print("  F5: needs filtered-hybrid and DQN rows, skipped")
        return
    M = np.full((3, len(KS)), np.nan)
    for i, s in enumerate(SCENARIOS):
        base = d[d.scenario == s]["collision_rate"]
        if base.empty:
            continue
        for j, k in enumerate(KS):
            v = f[(f.scenario == s) & (f.k == k)]["collision_rate"]
            if len(v):
                M[i, j] = float(v.iloc[0]) - float(base.iloc[0])
    fig, ax = plt.subplots(figsize=(COL_W, 1.9) if col else POSTER["F5"])
    lim = max(0.05, np.nanmax(np.abs(M)))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(3):
        for j in range(len(KS)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center",
                        color="white" if abs(M[i, j]) > 0.6 * lim else "black",
                        fontsize=plt.rcParams["font.size"] * 0.85)
    ax.set_xticks(range(len(KS)))
    ax.set_xticklabels(KS)
    ax.set_yticks(range(3))
    ax.set_yticklabels([SCEN_LABEL[s] for s in SCENARIOS])
    ax.set_xlabel("Advice delay k (steps = s)")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("Δ collision rate\n(filtered − DQN)")
    ax.set_title("When does the LLM help? (blue = fewer crashes)")
    save(fig, "F5", out)


# ---------------- F6: failure-case timeline ----------------
def load_traces(paths, methods=("hybrid_unfiltered", "hybrid_filtered")):
    rows = {}
    for p in paths:
        if not Path(p).exists():
            continue
        for line in open(p):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("method") in methods and "trace" in r:
                rows[(r["method"], r["scenario"], r["k"], r["seed"], r.get("llm"))] = r
    return rows


def pick_failure_case(traces, prefer_k=(4, 2, 8, 1, 16)):
    best = None
    for (m, s, k, seed, llm), r in traces.items():
        if m != "hybrid_unfiltered" or not r["collision"]:
            continue
        f = traces.get(("hybrid_filtered", s, k, seed, llm))
        if f is None or f["collision"]:
            continue
        # best: the crash step itself applied stale LLM advice that overrode the DQN (and wasn't a
        # SLOWER, which reads as caution); then an override one step before; then any recent advice
        tr = r["trace"]
        crash_t = tr[-1]["t"]
        over = lambda st: st.get("source") == "llm" and st.get("advice") != st.get("base_action")
        direct = over(tr[-1])
        near = any(over(st) for st in tr[-2:])
        recent_llm = any(st.get("source") == "llm" and crash_t - st["t"] <= 3 for st in tr)
        score = (direct, near, recent_llm, s == "brake", direct and tr[-1].get("advice") != 4,
                 -prefer_k.index(k) if k in prefer_k else -9, -seed)
        if best is None or score > best[0]:
            best = (score, r, f)
    return None if best is None else (best[1], best[2])


ACT = {0: "LEFT", 1: "IDLE", 2: "RIGHT", 3: "FASTER", 4: "SLOWER"}


def fig_F6(paths, out, col=False, case=None):
    traces = load_traces(paths)
    pair = case or pick_failure_case(traces)
    if pair is None:
        print("  F6: no unfiltered-crash / filtered-survives pair yet, skipped")
        return None
    u, f = pair
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 2.8) if col else POSTER["F6"], sharex=True,
                             gridspec_kw={"height_ratios": [2, 1.2]})
    for r, m in ((u, "hybrid_unfiltered"), (f, "hybrid_filtered")):
        lab, colr, mk = METHOD[m]
        tr = r["trace"]
        t = [s["t"] + 1 for s in tr]
        axes[0].plot(t, [s["speed"] for s in tr], color=colr, label=lab)
        if r["collision"]:
            axes[0].plot(t[-1], tr[-1]["speed"], marker="X", color="k", ms=11, zorder=5)
            axes[0].annotate("crash", (t[-1], tr[-1]["speed"]), xytext=(6, 6), textcoords="offset points")
        y = 1 if m == "hybrid_unfiltered" else 0
        for s in tr:
            src, rej = s.get("source"), s.get("reject")
            if src == "llm":
                axes[1].scatter(s["t"], y, marker="o", color=METHOD["llm_only"][1], s=40, zorder=3)
                a = ACT.get(s["action"], "")
                axes[1].annotate(a[:4] if col else a, (s["t"], y), xytext=(0, 7), textcoords="offset points",
                                 ha="center", fontsize=plt.rcParams["font.size"] * (0.5 if col else 0.6))
            elif rej:
                axes[1].scatter(s["t"], y, marker="x", color=REJECT.get(rej, ("", "k"))[1], s=45, zorder=3)
    axes[0].set_ylabel("Ego speed (m/s)")
    axes[0].legend(frameon=False, loc="center right" if col else "lower left")
    axes[1].set_yticks([0, 1])
    axes[1].set_yticklabels(["Filtered", "Unfiltered"])
    axes[1].set_ylim(-0.6, 2.1)
    axes[1].set_xlabel("Decision step t (s)")
    axes[1].scatter([], [], marker="o", color=METHOD["llm_only"][1], label="LLM advice applied")
    axes[1].scatter([], [], marker="x", color="0.3", label="advice rejected")
    axes[1].legend(frameon=False, loc="upper right", ncol=2, fontsize=plt.rcParams["legend.fontsize"] * 0.8)
    axes[1].grid(False)
    last = u["trace"][-1]
    direct = last.get("source") == "llm" and last.get("advice") != last.get("base_action")
    what = "stale LLM advice overrides the DQN and crashes" if direct else "stale advice, then a crash"
    axes[0].set_title(f"{SCEN_LABEL[u['scenario']]}, k = {u['k']}, seed {u['seed']}" + ("" if col else f": {what}"))
    save(fig, "F6", out)
    return {"scenario": u["scenario"], "k": u["k"], "seed": u["seed"], "llm": u.get("llm")}


# ---------------- F7: model comparison ----------------
def fig_F7(model_table: pd.DataFrame, main: pd.DataFrame, out, col=False, name="F7"):
    if model_table.empty:
        print("  F7: no E2 rows yet, skipped")
        return
    methods = [m for m in ("llm_only", "hybrid_filtered") if m in set(model_table.method)]
    n_models = model_table["model"].nunique()
    size = ((COL_W, 3.7) if n_models > 4 else (COL_W, 2.3)) if col else ((8, 5.2) if n_models > 4 else POSTER["F7"])
    fig, axes = plt.subplots(1, len(methods), figsize=size, sharey=True,
                             squeeze=False)
    dqn = main[(main.method == "dqn") & (main.scenario == "brake")]
    many = model_table["model"].nunique() > 4  # E2 + E3: smaller markers, legend in model order
    ms = (4.5 if col else 8) if many else 9
    for ax, m in zip(axes[0], methods):
        t = model_table[model_table.method == m]
        for model, g in t.groupby("model"):
            lab, colr = MODEL.get(model, (model, "0.3"))
            mk = "s" if model in E3_MODELS else "o"
            lat = float(g["latency_mean_s"].iloc[0])
            k0 = g[g.k == 0]
            kn = g[g.is_k_nat.astype(bool)]
            if len(k0):
                y0 = float(k0["collision_rate"].iloc[0])
                ax.errorbar(lat, y0, yerr=[[y0 - k0["collision_lo"].iloc[0]], [k0["collision_hi"].iloc[0] - y0]],
                            fmt=mk, mfc="white", mec=colr, ecolor=colr, ms=ms, mew=2 if not (many and col) else 1.5, capsize=2, zorder=3)
            if len(kn):
                y1 = float(kn["collision_rate"].iloc[0])
                ax.errorbar(lat, y1, yerr=[[y1 - kn["collision_lo"].iloc[0]], [kn["collision_hi"].iloc[0] - y1]],
                            fmt=mk, color=colr, ms=ms, capsize=2, zorder=4, label=f"{lab} (k_nat = {int(kn.k.iloc[0])})")
                if len(k0):
                    ax.annotate("", xy=(lat, y1), xytext=(lat, y0),
                                arrowprops=dict(arrowstyle="->", color=colr, lw=1.6, shrinkA=6, shrinkB=6))
            else:
                ax.plot([], [], "o", color=colr, label=lab)
        if len(dqn):
            ax.axhline(float(dqn["collision_rate"].iloc[0]), color=METHOD["dqn"][1], ls="--", label="DQN only")
        ax.set_xscale("log")
        lo = float(model_table["latency_mean_s"].min())
        if lo >= 1.2:  # E2 only: the original axis
            ax.set_xlim(1.2, 35)
            ax.set_xticks([1.5, 2, 5, 10, 20, 30])
            ax.set_xticklabels(["", "2", "5", "10", "20", ""])
        else:
            ax.set_xlim(lo / 1.4, 35)
            ticks = [t for t in (0.5, 1, 2, 5, 10, 20) if t > lo / 1.4]
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("LLM latency (s)" if col else "Measured LLM latency (s, log)")
        ax.set_title(METHOD[m][0])
        ax.set_ylim(-0.02, 1.02)
    axes[0][0].set_ylabel("Collision rate (sudden braking)")
    h, l = axes[0][0].get_legend_handles_labels()
    if many:  # DQN first, then E2 models, then E3 (MODEL order)
        order = {lab: i for i, lab in enumerate(["DQN only"] + [v[0] for v in MODEL.values()])}
        hl = sorted(zip(h, l), key=lambda x: order.get(x[1].split(" (k_nat")[0], 99))
        h, l = [x[0] for x in hl], [x[1] for x in hl]
    if many and col:  # legend under the panels
        fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0),
                   fontsize=plt.rcParams["legend.fontsize"] * 0.75, handletextpad=0.3, columnspacing=0.8, markerscale=0.8)
        fig.tight_layout(rect=(0, 0.26, 1, 1))
        fig.text(0.5, 0.255, "hollow = instant (k = 0), filled = at its real speed (k = k_nat)",
                 ha="center", va="top", fontsize=plt.rcParams["font.size"] * 0.7, color="0.4")
        save(fig, name, out)
        return
    fig.legend(h, l, loc="upper center", ncol=3 if not col else 2, frameon=False, bbox_to_anchor=(0.5, 1.0),
               fontsize=plt.rcParams["legend.fontsize"] * (0.75 if col else 0.9))
    fig.tight_layout(rect=(0, 0.03, 1, (0.88 if many else 0.93) if not col else 0.82))
    fig.text(0.995, 0.005, "hollow = instant (k = 0), filled = at its real speed (k = k_nat)",
             ha="right", va="bottom", fontsize=plt.rcParams["font.size"] * 0.75, color="0.4")
    save(fig, name, out)


# ---------------- F7, report column version (v2): every text >= 7 pt at 3.5 in, + gpt-4o-mini short answer ----------------
SHORT_LAB = {  # compact legend labels (the caption carries k_nat)
    "qwen38-27b": "Qwen3.8-27B", "qwen36-35b-a3b": "Qwen3.6-35B", "gemma4-31b": "Gemma-4-31B",
    "gptoss-120b": "gpt-oss-120b", "gptoss-20b": "gpt-oss-20b", "qwen35-4b": "Qwen3.5-4B",
    "gemma4-e4b": "Gemma-4-E4B", "gpt4o-mini": "gpt-4o-mini", "gpt4o-mini-short": "gpt-4o-mini, short answer",
}
STAR = "#C2185B"   # gpt-4o-mini short answer: the one significant win at real speed


def fig_F7_col(model_table: pd.DataFrame, short: pd.DataFrame, main: pd.DataFrame, out, name="F7"):
    PT = 7.0  # minimum text size (pt) at 3.5 in
    t = model_table.copy()
    if len(short):
        s = short[(short.get("scenario", "brake") == "brake") & (short.model == "gpt4o-mini-short")]
        s = s[s.method.isin(["llm_only", "hybrid_filtered"]) & ((s.k == 0) | s.is_k_nat.astype(bool))]
        t = pd.concat([t, s], ignore_index=True)
    methods = ("llm_only", "hybrid_filtered")
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 3.3), sharey=True)
    dqn = main[(main.method == "dqn") & (main.scenario == "brake")]
    order = list(SHORT_LAB)
    for ax, m in zip(axes, methods):
        for model in [x for x in order if x in set(t.model)]:
            g = t[(t.model == model) & (t.method == m)]
            if not len(g):
                continue
            star = model == "gpt4o-mini-short"
            colr = STAR if star else MODEL.get(model, (model, "0.3"))[1]
            mk = "*" if star else ("s" if model in E3_MODELS else "o")
            ms = 8.5 if star else 4.5
            lat = float(g["latency_mean_s"].iloc[0])
            k0, kn = g[g.k == 0], g[g.is_k_nat.astype(bool)]
            for kk, hollow in ((k0, True), (kn, False)):
                if not len(kk):
                    continue
                y = float(kk["collision_rate"].iloc[0])
                ax.errorbar(lat, y, yerr=[[y - kk["collision_lo"].iloc[0]], [kk["collision_hi"].iloc[0] - y]],
                            fmt=mk, ms=ms, mew=1.1, capsize=0, elinewidth=0.8, zorder=5 if star else 3,
                            mfc="white" if hollow else colr, mec=colr, ecolor=colr,
                            label=None if hollow else SHORT_LAB[model])
            if len(k0) and len(kn):
                ax.annotate("", xy=(lat, float(kn.collision_rate.iloc[0])), xytext=(lat, float(k0.collision_rate.iloc[0])),
                            arrowprops=dict(arrowstyle="->", color=colr, lw=0.9, shrinkA=4, shrinkB=4))
        if len(dqn):
            ax.axhline(float(dqn["collision_rate"].iloc[0]), color=METHOD["dqn"][1], ls="--", lw=1.0, label="DQN only")
        ax.set_xscale("log")
        ax.set_xlim(0.5, 35)
        ax.set_xticks([0.5, 1, 2, 5, 10, 20])
        ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.tick_params(labelsize=PT)
        ax.set_xlabel("LLM latency (s)", fontsize=PT + 0.5)
        ax.set_title(METHOD[m][0], fontsize=PT + 1)
        ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel("Collision rate (brake)", fontsize=PT + 0.5)
    h, l = axes[0].get_legend_handles_labels()
    # marker-meaning entries replace the old grey footnote
    h += [matplotlib.lines.Line2D([], [], marker="o", ls="", mfc="white", mec="0.35", ms=4.5),
          matplotlib.lines.Line2D([], [], marker="o", ls="", color="0.35", ms=4.5)]
    l += ["hollow: instant (k = 0)", "filled: own speed (k = k_nat)"]
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=PT,
               handletextpad=0.2, columnspacing=0.6, labelspacing=0.25, borderaxespad=0.1)
    fig.tight_layout(rect=(0, 0.255, 1, 1), w_pad=0.6)
    save(fig, name, out)


# ---------------- F8: filter ablation (brake) ----------------
ABL = {  # rules -> label, colour, marker
    "none": ("No filter", METHOD["hybrid_unfiltered"][1], "s"),
    "age_only": ("Age only", "#CC79A7", "v"),
    "scene_only": ("Scene only", "#56B4E9", "D"),
    "ttc_only": ("TTC only", "#D55E00", "^"),
    "scene_ttc": ("Scene + TTC (no age)", "#000000", "P"),
    "full": ("All rules", METHOD["hybrid_filtered"][1], "o"),
}


def fig_F8(abl: pd.DataFrame, main: pd.DataFrame, out, col=False):
    if abl.empty:
        print("  F8: no ablation_table.csv, skipped")
        return
    ks = sorted(abl.k.unique())
    dqn = main[(main.method == "dqn") & (main.scenario == "brake")]
    fig, axes = plt.subplots(2 if col else 1, 1 if col else 2, figsize=(COL_W, 4.4) if col else (8, 3.6))
    axes = np.atleast_1d(axes).ravel()
    rules = [r for r in ABL if r in set(abl.rules)]
    w = 0.8 / len(rules)
    panels = (("collision_rate", "collision_lo", "collision_hi", "Collision rate"),
              ("distance_mean", "distance_lo", "distance_hi", "Distance (m)"))
    for ax, (m, lo, hi, ylab) in zip(axes, panels):
        for i, r in enumerate(rules):
            t = abl[abl.rules == r].set_index("k").reindex(ks)
            x = np.arange(len(ks)) + (i - (len(rules) - 1) / 2) * w
            lab, c, mk = ABL[r]
            ax.errorbar(x, t[m], yerr=[t[m] - t[lo], t[hi] - t[m]], fmt=mk, color=c, label=lab,
                        ms=plt.rcParams["lines.markersize"] * (1.1 if r == "scene_ttc" else 0.9),
                        elinewidth=1, capsize=0, lw=0)
        if len(dqn):
            ax.axhline(float(dqn[m].iloc[0]), color=METHOD["dqn"][1], ls="--", lw=1.2, label="DQN only")
        ax.set_ylabel(ylab)
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels([str(k) for k in ks])
        ax.grid(axis="x", visible=False)
        if not col or ax is axes[-1]:
            ax.set_xlabel("Advice delay k (steps = s)")
    axes[0].set_ylim(0, 1)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4 if not col else 2, frameon=False, bbox_to_anchor=(0.5, 1.0),
               fontsize=plt.rcParams["legend.fontsize"] * (0.85 if col else 0.95))
    fig.tight_layout(rect=(0, 0, 1, 0.87 if not col else 0.89))
    save(fig, "F8_ablation", out)


# ---------------- F9: CoT vs short-answer prompt at each model's own speed (E4) ----------------
def fig_F9(cot: pd.DataFrame, short: pd.DataFrame, main: pd.DataFrame, out, col=False):
    if short.empty:
        print("  F9: no short_prompt_table.csv, skipped")
        return
    if "scenario" in short:
        short = short[short.scenario == "brake"]
    methods = [m for m in ("llm_only", "hybrid_filtered") if m in set(short.method)]
    fig, axes = plt.subplots(1, len(methods), figsize=(COL_W, 3.3) if col else (8, 4.4), sharey=True, squeeze=False)
    dqn = main[(main.method == "dqn") & (main.scenario == "brake")]
    ms = 5 if col else 8
    for ax, m in zip(axes[0], methods):
        ax.axvspan(0.1, 1.0, color="0.92", zorder=0)
        for model, g in short[short.method == m].groupby("model"):
            base = model.replace("-short", "")
            lab, colr = MODEL.get(base, (base, "0.3"))
            s = g[g.is_k_nat.astype(bool)]
            c = cot[(cot.model == base) & (cot.method == m) & cot.is_k_nat.astype(bool)]
            if not len(s):
                continue
            xs, ys = float(s.latency_mean_s.iloc[0]), float(s.collision_rate.iloc[0])
            ax.errorbar(xs, ys, yerr=[[ys - s.collision_lo.iloc[0]], [s.collision_hi.iloc[0] - ys]], fmt="D",
                        color=colr, ms=ms, capsize=2, zorder=4, label=f"{lab}")
            if len(c):
                xc, yc = float(c.latency_mean_s.iloc[0]), float(c.collision_rate.iloc[0])
                ax.plot(xc, yc, "o", mfc="white", mec=colr, ms=ms, mew=1.5, zorder=3)
                ax.annotate("", xy=(xs, ys), xytext=(xc, yc),
                            arrowprops=dict(arrowstyle="->", color=colr, lw=1.2, alpha=0.7, shrinkA=5, shrinkB=5))
        if len(dqn):
            ax.axhline(float(dqn["collision_rate"].iloc[0]), color=METHOD["dqn"][1], ls="--", lw=1.2, label="DQN only")
        ax.set_xscale("log")
        ax.set_xlim(0.15, 35)
        ax.set_xticks([0.2, 0.5, 1, 2, 5, 10, 20])
        ax.set_xticklabels(["0.2", "0.5", "1", "2", "5", "10", "20"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("LLM latency (s, log)")
        ax.set_title(METHOD[m][0])
        ax.set_ylim(-0.02, 1.02)
    axes[0][0].set_ylabel("Collision rate at own k_nat (brake)")
    h, l = axes[0][0].get_legend_handles_labels()
    h += [matplotlib.lines.Line2D([], [], marker="o", ls="", mfc="white", mec="0.3", ms=ms),
          matplotlib.lines.Line2D([], [], marker="D", ls="", color="0.3", ms=ms)]
    l += ["DiLu chain of thought", "Short answer"]
    fig.legend(h, l, loc="upper center", ncol=4 if not col else 2, frameon=False, bbox_to_anchor=(0.5, 1.0),
               fontsize=plt.rcParams["legend.fontsize"] * (0.72 if col else 0.9))
    fig.tight_layout(rect=(0, 0.02, 1, 0.9 if not col else 0.86))
    fig.text(0.995, 0.003, "shaded: answers within 1 s (k_nat = 1)", ha="right", va="bottom",
             fontsize=plt.rcParams["font.size"] * 0.7, color="0.4")
    save(fig, "F9_short", out)


# ---------------- scenario thumbnails ----------------
def scenario_pngs(out: Path, seed: int = 0, step: int = 5):
    from llmdelay.env import make_env
    from llmdelay.policies.idm import IDMPolicy
    for scen in SCENARIOS:
        env = make_env(scen, seed, obs="kinematics", render=True)
        env.unwrapped.configure({"screen_width": 1400, "screen_height": 300, "scaling": 8,
                                 "show_trajectories": False})
        o, _ = env.reset()
        pol = IDMPolicy()
        pol.reset(env, seed)
        for t in range(step):
            o, *_ = env.step(pol.act(env, o, t))
        img = env.render()
        env.close()
        white = np.where((img[:, :, :3] > 240).all(axis=2).any(axis=1))[0]  # rows with lane markings
        if len(white):
            img = img[max(0, white.min() - 26): white.max() + 27]
        p = out / f"scenario_{scen}.png"
        plt.imsave(p, img)
        print(f"  wrote {p}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=str(ROOT / "results" / "summary"))
    ap.add_argument("--out", default=str(ROOT / "figures"))
    ap.add_argument("--raw", nargs="*", default=None, help="row files with traces (F6); default: grid_main/*.jsonl")
    ap.add_argument("--only", default=None)
    ap.add_argument("--scenarios", action="store_true")
    ap.add_argument("--col-only", action="store_true", help="only the report-column versions (figures/col/)")
    a = ap.parse_args(argv)
    out, summ = Path(a.out), Path(a.summary)
    only = set(a.only.split(",")) if a.only else None
    want = lambda n: only is None or n in only  # noqa: E731
    if a.scenarios:
        scenario_pngs(out)
        if only is None:
            return
    main_t = pd.read_csv(summ / "main_table.csv") if (summ / "main_table.csv").exists() else pd.DataFrame()
    model_t = pd.read_csv(summ / "model_table.csv") if (summ / "model_table.csv").exists() and \
        (summ / "model_table.csv").stat().st_size > 1 else pd.DataFrame()
    raw = a.raw if a.raw is not None else sorted(str(p) for p in (ROOT / "results" / "raw").glob("grid_main/*.jsonl"))
    variants = ((False, out, 1.0), (True, out / "col", 0.72))
    for col, o, scale in (variants[1:] if a.col_only else variants):
        style(scale)
        print(f"{'column' if col else 'poster'} versions -> {o}")
        if not main_t.empty:
            want("F1") and fig_F1(main_t, o, col)
            want("F2") and fig_F2(main_t, o, col)
            want("F3") and fig_F3(main_t, o, col)
            want("F4") and fig_F4(main_t, o, col)
            want("F5") and fig_F5(main_t, o, col)
        else:
            print("  no main_table.csv: F1-F5 skipped")
        if want("F6"):
            case = fig_F6(raw, o, col)
            if case and not col:
                (summ / "f6_case.json").write_text(json.dumps(case))
        main_or_empty = main_t if not main_t.empty else pd.DataFrame(columns=["method", "scenario"])
        if want("F7"):
            # F7_e2 = the four E2 models (as on the poster); F7 = E2 + E3 fast models when E3 rows exist
            fig_F7(model_t, main_or_empty, o, col, name="F7_e2")
            fast_t = pd.read_csv(summ / "fast_model_table.csv") if (summ / "fast_model_table.csv").exists() else pd.DataFrame()
            if len(fast_t):
                fast_t = fast_t[(fast_t.k == 0) | fast_t.is_k_nat.astype(bool)]
                if col:  # report column (v2): >= 7 pt text, compact legend, + gpt-4o-mini short answer (E4)
                    sp = summ / "short_prompt_table.csv"
                    fig_F7_col(pd.concat([model_t, fast_t], ignore_index=True),
                               pd.read_csv(sp) if sp.exists() else pd.DataFrame(), main_or_empty, o)
                else:
                    fig_F7(pd.concat([model_t, fast_t], ignore_index=True), main_or_empty, o, col, name="F7")
            else:
                fig_F7(model_t, main_or_empty, o, col, name="F7")
        if want("F9"):
            short_t = pd.read_csv(summ / "short_prompt_table.csv") if (summ / "short_prompt_table.csv").exists() else pd.DataFrame()
            fast_all = pd.read_csv(summ / "fast_model_table.csv") if (summ / "fast_model_table.csv").exists() else pd.DataFrame()
            fig_F9(pd.concat([model_t, fast_all], ignore_index=True), short_t, main_or_empty, o, col)
        abl_t = pd.read_csv(summ / "ablation_table.csv") if (summ / "ablation_table.csv").exists() else pd.DataFrame()
        want("F8") and fig_F8(abl_t, main_t, o, col)


if __name__ == "__main__":
    main()
