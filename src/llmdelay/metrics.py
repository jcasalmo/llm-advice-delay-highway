"""Per-episode metrics and aggregation helpers (master plan §3.7)."""
from __future__ import annotations

import math

import numpy as np

from llmdelay.snapshot import lead_vehicle, take_snapshot, ttc

TTC_CAP = 99.0  # finite stand-in for "no closing lead" (keeps JSON/CSV clean)


class EpisodeMetrics:
    def __init__(self, env):
        v = env.unwrapped.vehicle
        self.x0 = float(v.position[0])
        self.speeds: list[float] = []
        self.min_ttc = TTC_CAP
        self.steps = 0
        self.actions = [0] * 5

    def step(self, env, action: int, t: int) -> None:
        self.steps += 1
        self.actions[int(action)] += 1
        s = take_snapshot(env, t)
        self.speeds.append(s.ego.speed)
        self.min_ttc = min(self.min_ttc, ttc(s, lead_vehicle(s, s.ego.lane)))

    def finish(self, env) -> dict:
        v = env.unwrapped.vehicle
        return {
            "collision": bool(v.crashed),
            "steps_survived": self.steps,
            "distance": float(v.position[0]) - self.x0,
            "avg_speed": float(np.mean(self.speeds)) if self.speeds else 0.0,
            "min_ttc": float(min(self.min_ttc, TTC_CAP)),
            **{f"n_{a}": n for a, n in zip(("left", "idle", "right", "faster", "slower"), self.actions)},
        }


def wilson_ci(successes: int, n: int, z: float = 1.959964) -> tuple[float, float, float]:
    """Proportion with Wilson score 95% CI: (p, lo, hi)."""
    if n == 0:
        return (math.nan, math.nan, math.nan)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (p, max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_ci(values, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Mean with a percentile bootstrap CI: (mean, lo, hi)."""
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return (math.nan, math.nan, math.nan)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    return (float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def mcnemar(a, b) -> dict:
    """Exact McNemar test on paired booleans (e.g. collisions of two methods on the same seeds)."""
    from math import comb

    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    n01 = int(np.sum(~a & b))
    n10 = int(np.sum(a & ~b))
    n = n01 + n10
    if n == 0:
        p = 1.0
    else:
        k = min(n01, n10)
        p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"n01": n01, "n10": n10, "p": p}
