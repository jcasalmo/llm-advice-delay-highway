"""E5 diagnostic: how often does the predicted scene match the scene that actually arrives?

Drives the DQN alone on tuning seeds (100-109 by default) and, for every step t and k in
{2,4,8}, compares the scene at t+k with three references: the stale scene at t, the
constant-velocity prediction (llmdelay.predict), and the prediction with the ego's true future
state (others predicted, ego known). "lane_ok" = same ego lane, "lead_ok" = same lead vehicle
id, "both" = what the filter's scene rule needs (it also checks target-lane neighbours).

  python scripts/e5_prediction_accuracy.py  ->  results/summary/e5_prediction_accuracy.csv
"""
from __future__ import annotations

import argparse
from dataclasses import replace

import pandas as pd

from llmdelay.env import make_env
from llmdelay.policies.dqn import DQNPolicy
from llmdelay.predict import predict_snapshot
from llmdelay.scenarios import REPO_ROOT
from llmdelay.snapshot import lead_vehicle, take_snapshot


def _vid(v):
    return None if v is None else v.vid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="100-109")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    if lo < 100:
        raise SystemExit("tuning seeds only (>= 100)")
    pol, rows = DQNPolicy(), []
    for sc in ("dense", "brake", "aggressive"):
        for seed in range(lo, hi + 1):
            env = make_env(sc, seed, obs=pol.obs_type)
            obs, _ = env.reset()
            pol.reset(env, seed)
            snaps = []
            for t in range(40):
                snaps.append(take_snapshot(env, t))
                obs, _, term, trunc, _ = env.step(pol.act(env, obs, t))
                if term or trunc:
                    break
            for k in (2, 4, 8):
                for t in range(len(snaps) - k):
                    s, c = snaps[t], snaps[t + k]
                    p = predict_snapshot(s, k)
                    for kind, q in (("stale", s), ("pred", p), ("pred_true_ego", replace(p, ego=c.ego))):
                        lane_ok = q.ego.lane == c.ego.lane
                        lead_ok = _vid(lead_vehicle(q, q.ego.lane)) == _vid(lead_vehicle(c, c.ego.lane))
                        rows.append(dict(scenario=sc, seed=seed, k=k, kind=kind, lane_ok=lane_ok,
                                         lead_ok=lead_ok, both=lane_ok and lead_ok))
    d = pd.DataFrame(rows)
    g = d.groupby(["k", "kind"])[["lane_ok", "lead_ok", "both"]].mean().round(3).reset_index()
    g["n"] = d.groupby(["k", "kind"]).size().values
    out = REPO_ROOT / "results/summary/e5_prediction_accuracy.csv"
    g.to_csv(out, index=False)
    print(g.to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
