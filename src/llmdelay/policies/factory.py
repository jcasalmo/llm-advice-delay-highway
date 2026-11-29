"""build_policy(cell) -> Policy: the policy factory for run_many / CLIs.

cell = {"method": ..., "scenario": ..., "seed": ..., "k": ..., optional extras}.
Methods built here: idm, random, dqn, hybrid_unfiltered, hybrid_filtered (cell fields: k,
base=dqn|idm|random, advisor=mock|noisymock|dilu, p_bad, filter=<preset>, A_max/TTC_min/gap_min,
dqn_model). llm_only and the 'dilu' advisor are registered by session B's
policies/llm_only.py (imported on demand).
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


def _load_plugins() -> None:
    """Session B's module registers llm_only and the 'dilu' advisor on import."""
    try:
        import llmdelay.policies.llm_only  # noqa: F401
    except ImportError:
        pass


def build_base(cell: dict):
    """The hybrid's base driver: cell['base'] in {dqn (default), idm, random}."""
    return build_policy({**cell, "method": cell.get("base", "dqn")})


def build_advisor(cell: dict):
    """cell['advisor']: mock | noisymock (p_bad) | dilu (registered by B) | other registered keys."""
    kind = cell.get("advisor", "dilu")
    if kind == "mock":
        from llmdelay.llm.mock import MockAdvisor
        return MockAdvisor()
    if kind == "noisymock":
        from llmdelay.llm.mock import NoisyMockAdvisor
        return NoisyMockAdvisor(float(cell.get("p_bad", 0.3)))
    if kind not in ADVISOR_BUILDERS:
        _load_plugins()
    return ADVISOR_BUILDERS[kind](cell)


def build_hybrid(cell: dict):
    """method hybrid_unfiltered | hybrid_filtered; fields k, base, advisor, filter (preset name),
    optional filter overrides A_max / TTC_min / gap_min."""
    from llmdelay.filter import StalenessFilter, load_filter_config
    from llmdelay.policies.hybrid import HybridPolicy

    filt = None
    if cell["method"] == "hybrid_filtered":
        overrides = {k: cell[k] for k in ("A_max", "TTC_min", "gap_min") if k in cell}
        filt = StalenessFilter(load_filter_config(cell.get("filter"), **overrides))
    adv = build_advisor(cell)
    return HybridPolicy(build_base(cell), adv, int(cell.get("k", 0)), filt, name=cell["method"],
                        backend=getattr(adv, "backend", None))


def build_policy(cell: dict):
    m = cell["method"]
    if m not in POLICY_BUILDERS and m not in ("idm", "random", "dqn", "hybrid_unfiltered", "hybrid_filtered"):
        _load_plugins()
    if m in POLICY_BUILDERS:
        return POLICY_BUILDERS[m](cell)
    if m in ("hybrid_unfiltered", "hybrid_filtered"):
        return build_hybrid(cell)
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
