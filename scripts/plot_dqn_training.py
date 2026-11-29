"""Training curves for the DQN runs (SB3 Monitor CSVs in results/raw/dqn/<run>/).

  python scripts/plot_dqn_training.py --runs cnn_v1+cnn_v1b cnn_v2 --out figures/dqn_training.png

`a+b` chains a resumed run after its parent on one curve.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load_run(run: str) -> pd.DataFrame:
    frames = []
    for f in sorted((ROOT / "results" / "raw" / "dqn" / run).glob("rank*.monitor.csv")):
        d = pd.read_csv(f, skiprows=1)
        frames.append(d)
    d = pd.concat(frames).sort_values("t").reset_index(drop=True)
    d["steps"] = d["l"].cumsum()
    return d


def load_chain(spec: str) -> pd.DataFrame:
    out, offset = [], 0
    for run in spec.split("+"):
        d = load_run(run)
        d["steps"] += offset
        offset = int(d["steps"].iloc[-1])
        out.append(d)
    return pd.concat(out).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["cnn_v1"])
    ap.add_argument("--window", type=int, default=300, help="rolling window (episodes)")
    ap.add_argument("--out", default=str(ROOT / "figures" / "dqn_training.png"))
    a = ap.parse_args()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for spec in a.runs:
        d = load_chain(spec)
        roll = d[["r", "l", "crashed"]].astype(float).rolling(a.window, min_periods=a.window // 4).mean()
        axes[0].plot(d["steps"], roll["r"], label=spec)
        axes[1].plot(d["steps"], roll["l"], label=spec)
        axes[2].plot(d["steps"], roll["crashed"], label=spec)
    for ax, title in zip(axes, ["episode return", "episode length (steps, max 40)", "collision rate"]):
        ax.set_title(title)
        ax.set_xlabel("environment steps")
        ax.grid(alpha=0.3)
    axes[2].set_ylim(0, 1)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"CNN-DQN training (rolling mean over {a.window} episodes; exploration on)", fontsize=10)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
