"""Staleness filter for arriving LLM advice (master plan §3.5, plan 04 step 3).

StalenessFilter(cfg).check(advice, query_snapshot, current_snapshot, t) -> (ok, reason)

Rules, in order (the first failing enabled rule is the reason):
  age   : t - advice.query_t > A_max
  scene : vs. the query-time snapshot, the ego lane changed, or the lead vehicle (ego lane)
          has a different id, or (lane changes only) the nearest front/rear vehicle in the
          target lane has a different id
  ttc   : predict horizon_s ahead from the current snapshot, ego after the action, others at
          constant velocity; reject if TTC to the new lead < TTC_min or any gap (new lead, rear
          vehicle in the target lane for a lane change) < gap_min
Every rule is evaluated every time, so `last_flags` / the would-fail counts show overlap even
for disabled rules.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import yaml

from llmdelay.scenarios import REPO_ROOT, target_speeds
from llmdelay.snapshot import VEHICLE_LENGTH, Snapshot, lead_vehicle

LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER = 0, 1, 2, 3, 4
RULES = ("age", "scene", "ttc")

DEFAULTS = dict(A_max=2, TTC_min=2.0, gap_min=10.0, horizon_s=2.0, speed_tau_s=0.6,
                ttc_exempt_slower=True, rules=list(RULES))


def load_filter_config(preset: str | None = None, path: Path | None = None, **overrides) -> dict:
    path = Path(path) if path else REPO_ROOT / "configs" / "filter.yaml"
    raw = yaml.safe_load(open(path)) if path.exists() else {}
    presets = raw.pop("presets", {}) or {}
    cfg = dict(DEFAULTS)
    cfg.update(raw)
    if preset:
        if preset not in presets:
            raise KeyError(f"unknown filter preset {preset!r}; have {list(presets)}")
        cfg.update(presets[preset] or {})
    cfg.update(overrides)
    return cfg


def target_lane(s: Snapshot, action: int) -> int | None:
    """Lane after a lane-change action, or None if not a (valid) lane change."""
    if action == LANE_LEFT and s.ego.lane - 1 >= 0:
        return s.ego.lane - 1
    if action == LANE_RIGHT and s.ego.lane + 1 < s.lanes_count:
        return s.ego.lane + 1
    return None


def _vid(v):
    return None if v is None else v.vid


class StalenessFilter:
    def __init__(self, cfg: dict | None = None, *, preset: str | None = None):
        self.cfg = copy.deepcopy(cfg) if cfg is not None else load_filter_config(preset)
        for k, v in DEFAULTS.items():
            self.cfg.setdefault(k, v)
        unknown = set(self.cfg["rules"]) - set(RULES)
        if unknown:
            raise ValueError(f"unknown filter rules {unknown}")
        self.speeds = np.array(target_speeds(), dtype=float)
        self.last_flags: dict[str, bool] = {}
        self.last_detail: dict = {}

    # ------------------------------------------------------------------ rules
    def age_fails(self, advice, t: int) -> bool:
        return (t - advice.query_t) > self.cfg["A_max"]

    def scene_fails(self, action: int, q: Snapshot, c: Snapshot) -> bool:
        if q.ego.lane != c.ego.lane:
            return True
        if _vid(lead_vehicle(q, q.ego.lane)) != _vid(lead_vehicle(c, c.ego.lane)):
            return True
        lane = target_lane(c, action)
        if lane is not None:
            for ahead in (True, False):
                if _vid(lead_vehicle(q, lane, ahead)) != _vid(lead_vehicle(c, lane, ahead)):
                    return True
        return False

    def _ego_after(self, action: int, c: Snapshot) -> tuple[float, float]:
        """(x, speed) of the ego after horizon_s under `action` (first-order speed tracking)."""
        idx = int(np.argmin(np.abs(self.speeds - c.ego.speed)))
        if action == FASTER:
            idx = min(idx + 1, len(self.speeds) - 1)
        elif action == SLOWER:
            idx = max(idx - 1, 0)
        v_target = self.speeds[idx]
        x, v, dt = c.ego.x, c.ego.speed, 0.05
        for _ in range(int(round(self.cfg["horizon_s"] / dt))):
            v += (v_target - v) * dt / self.cfg["speed_tau_s"]
            x += v * dt
        return x, v

    def ttc_check(self, action: int, c: Snapshot) -> tuple[bool, dict]:
        """(fails, detail) for the TTC/gap rule."""
        H = self.cfg["horizon_s"]
        lane = target_lane(c, action)
        lane_after = c.ego.lane if lane is None else lane
        ex, ev = self._ego_after(action, c)
        detail = {"lane_after": lane_after, "ttc_lead": float("inf"), "gap_lead": float("inf"),
                  "gap_rear": float("inf"), "ttc_rear": float("inf")}
        # others at constant velocity, lanes as in the current snapshot
        ahead = [(v.x + v.speed * H, v.speed) for v in c.others if v.lane == lane_after and v.x >= c.ego.x]
        behind = [(v.x + v.speed * H, v.speed) for v in c.others if v.lane == lane_after and v.x < c.ego.x]
        if ahead:
            lx, lv = min(ahead, key=lambda p: p[0])
            g = lx - ex - VEHICLE_LENGTH
            detail["gap_lead"] = g
            closing = ev - lv
            detail["ttc_lead"] = (max(g, 0.0) / closing) if closing > 1e-6 else float("inf")
        if lane is not None and behind:  # rear vehicle in the target lane (lane changes only)
            rx, rv = max(behind, key=lambda p: p[0])
            g = ex - rx - VEHICLE_LENGTH
            detail["gap_rear"] = g
            closing = rv - ev
            detail["ttc_rear"] = (max(g, 0.0) / closing) if closing > 1e-6 else float("inf")
        fails = (detail["ttc_lead"] < self.cfg["TTC_min"] or detail["gap_lead"] < self.cfg["gap_min"]
                 or detail["gap_rear"] < self.cfg["gap_min"] or detail["ttc_rear"] < self.cfg["TTC_min"])
        if action == SLOWER and self.cfg["ttc_exempt_slower"]:
            fails = False
        return fails, detail

    # ------------------------------------------------------------------ API
    def check(self, advice, query_snapshot: Snapshot, current_snapshot: Snapshot, t: int):
        a = int(advice.action)
        ttc_fail, detail = self.ttc_check(a, current_snapshot)
        flags = {
            "age": self.age_fails(advice, t),
            "scene": self.scene_fails(a, query_snapshot, current_snapshot),
            "ttc": ttc_fail,
        }
        self.last_flags = flags
        self.last_detail = detail
        for rule in RULES:  # fixed order age -> scene -> ttc, whatever the config lists
            if rule in self.cfg["rules"] and flags[rule]:
                return False, rule
        return True, None
