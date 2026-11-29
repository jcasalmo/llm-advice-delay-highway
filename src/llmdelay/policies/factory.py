"""build_policy(cell) -> Policy: the policy factory for run_many / CLIs.

cell = {"method": ..., "scenario": ..., "seed": ..., "k": ..., optional extras}.
Methods built here: idm, random, dqn, hybrid_unfiltered_mock, hybrid_filtered_mock
(and *_noisymock variants). LLM-backed methods (llm_only, hybrids with the real DiLu
advisor) are registered by session B/C via ADVISOR_BUILDERS / POLICY_BUILDERS.
"""
from __future__ import annotations

from typing import Callable

POLICY_BUILDERS: dict[str, Callable[[dict], object]] = {}
ADVISOR_BUILDERS: dict[str, Callable[[dict], object]] = {}


def register_policy(method: str):
    def deco(fn):
        POLICY_BUILDERS[method] = fn
        return fn
    return deco


def build_policy(cell: dict):
    m = cell["method"]
    if m in POLICY_BUILDERS:
        return POLICY_BUILDERS[m](cell)
    if m == "idm":
        from llmdelay.policies.idm import IDMPolicy
        return IDMPolicy()
    if m == "random":
        from llmdelay.policies.random import RandomPolicy
        return RandomPolicy()
    if m == "dqn":
        from llmdelay.policies.dqn import DQNPolicy
        return DQNPolicy(cell.get("dqn_model"))
    raise KeyError(f"unknown method {m!r}")
