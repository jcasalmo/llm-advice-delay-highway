"""Poster v3 figures: F1 and F6 with plain legend names and larger text.

Reuses scripts/make_figures.py (the report's figures are left unchanged).
Run from final_project/:  .venv/bin/python poster/figs_src/make_v3_figs.py
Writes poster/figs_v3/F1.pdf and poster/figs_v3/F6.pdf.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import make_figures as mf  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

OUT = ROOT / "poster" / "figs_v3"
mf.METHOD.update({
    "dqn": ("DQN alone", "#0072B2", None),
    "hybrid_unfiltered": ("DQN + advice (always used)", "#E69F00", "s"),
    "hybrid_filtered": ("DQN + advice (fresh only)", "#009E73", "o"),
    "llm_only": ("LLM alone", "#D55E00", "^"),
})
NICE = {0: "left", 1: "keep going", 2: "right", 3: "faster", 4: "slow down"}


def f1(main):
    mf.style(1.6)
    fig = mf.metric_vs_k(main, "collision", "Crash rate", (13, 6.2), True, ncol_leg=4)
    for ax in fig.axes:
        ax.set_xlabel("")
    fig.axes[1].set_xlabel("Advice delay (seconds)")
    fig.texts[-1].set_visible(False)  # the "n = 30, 95% CI" note
    mf.save(fig, "F1", OUT)


def f6(main_raw):
    mf.style(1.6)
    u, f = mf.pick_failure_case(mf.load_traces(main_raw))
    assert (u["scenario"], u["k"], u["seed"]) == ("brake", 4, 14), (u["scenario"], u["k"], u["seed"])
    fig, axes = plt.subplots(2, 1, figsize=(11, 4.4), sharex=True, gridspec_kw={"height_ratios": [2, 1.1]})
    for r, m in ((u, "hybrid_unfiltered"), (f, "hybrid_filtered")):
        lab, colr, _ = mf.METHOD[m]
        tr = r["trace"]
        t = [s["t"] + 1 for s in tr]
        axes[0].plot(t, [s["speed"] for s in tr], color=colr, label=lab)
        if r["collision"]:
            axes[0].plot(t[-1], tr[-1]["speed"], marker="X", color="k", ms=16, zorder=5)
            axes[0].annotate("crash", (t[-1], tr[-1]["speed"]), xytext=(8, 6), textcoords="offset points")
        y = 1 if m == "hybrid_unfiltered" else 0
        n_used = 0
        for s in tr:
            if s.get("source") == "llm":
                n_used += 1
                axes[1].scatter(s["t"], y, marker="o", color="#D55E00", s=90, zorder=3)
                axes[1].annotate(NICE.get(s["action"], ""), (s["t"], y), xytext=(0, 10 if n_used % 2 else 30),
                                 textcoords="offset points", ha="center",
                                 fontsize=plt.rcParams["font.size"] * 0.75)
            elif s.get("reject"):
                axes[1].scatter(s["t"], y, marker="x", color="0.35", s=90, zorder=3)
    axes[0].set_ylabel("Speed (m/s)")
    axes[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    axes[1].set_yticks([0, 1])
    axes[1].set_yticklabels(["fresh only", "always used"])
    axes[1].set_ylim(-0.6, 2.8)
    axes[1].set_xlabel("Time (s)")
    axes[1].scatter([], [], marker="o", color="#D55E00", label="advice used")
    axes[1].scatter([], [], marker="x", color="0.35", label="advice thrown out")
    axes[1].legend(frameon=False, loc="upper right", ncol=2, fontsize=plt.rcParams["legend.fontsize"] * 0.85)
    axes[1].grid(False)
    mf.save(fig, "F6", OUT)


if __name__ == "__main__":
    main = pd.read_csv(ROOT / "results" / "summary" / "main_table.csv")
    f1(main)
    f6(sorted(str(p) for p in (ROOT / "results" / "raw").glob("grid_main/*.jsonl")))
