"""Scenario configs (master plan §3.2), loaded from configs/scenarios.yaml."""
from __future__ import annotations

import copy
import os
from functools import lru_cache
from pathlib import Path

import yaml

REPO_ROOT = Path(os.environ.get("LLMDELAY_ROOT", Path(__file__).resolve().parents[2]))
SCENARIOS = ("dense", "brake", "aggressive")
OBS_TYPES = ("image", "kinematics")


@lru_cache(maxsize=1)
def _load() -> dict:
    with open(REPO_ROOT / "configs" / "scenarios.yaml") as f:
        return yaml.safe_load(f)


def scenario_config(scenario: str, obs: str = "image") -> tuple[dict, dict | None]:
    """Return (highway-env config, brake spec or None) for a scenario and obs mode."""
    cfg = _load()
    if scenario not in cfg["scenarios"]:
        raise ValueError(f"unknown scenario {scenario!r}; choose from {list(cfg['scenarios'])}")
    if obs not in cfg["observations"]:
        raise ValueError(f"unknown obs {obs!r}; choose from {list(cfg['observations'])}")
    env_cfg = copy.deepcopy(cfg["base"])
    sc = copy.deepcopy(cfg["scenarios"][scenario])
    brake = sc.pop("brake", None)
    env_cfg.update(sc)
    obs_cfg = copy.deepcopy(cfg["observations"][obs])
    if "observation_shape" in obs_cfg:
        obs_cfg["observation_shape"] = tuple(obs_cfg["observation_shape"])
    env_cfg["observation"] = obs_cfg
    return env_cfg, brake


def target_speeds() -> list[float]:
    return list(_load()["base"]["action"]["target_speeds"])
