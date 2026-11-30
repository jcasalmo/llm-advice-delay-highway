"""build_policy(cell) -> Policy: the policy factory for run_many / CLIs.

cell = {"method": ..., "scenario": ..., "seed": ..., "k": ..., optional extras}.
Methods built here: idm, random, dqn, hybrid_unfiltered, hybrid_filtered (cell fields: k,
base=dqn|idm|random, advisor=mock|noisymock|dilu, p_bad, filter=<preset>, A_max/TTC_min/gap_min,
dqn_model). llm_only and the 'dilu' advisor are registered by session B's
policies/llm_only.py (imported on demand).

E5 (delay compensation by scene prediction, llmdelay.predict): hybrid_unfiltered_pred,
hybrid_filtered_pred and llm_only_pred are the same drivers with the query describing the scene
predicted for the arrival step. Any hybrid cell can also carry `predict: true`. Filtered
predicted hybrids default to the filter preset `pred` (scene + ttc; the scene rule compares the
predicted scene with the arrived one) unless the cell names a `filter`; A_max / TTC_min /
gap_min are per-cell overrides as usual. llm_only_pred takes `llm` (DiLu backend key) or
`advisor` (e.g. mock) like the hybrids. `lane_hold: true` (policies/lane_hold.py): in a hybrid
cell, the base may not change lanes while a query is pending; in a `dqn` cell, never (the
"DQN + lane hold, no LLM" control). `lane_hold_action`: slower (default) | q | idle, what
replaces a blocked lane change.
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
    base_cell = {k: v for k, v in cell.items() if k not in ("lane_hold", "lane_hold_action")}  # the hybrid applies the hold itself
    return build_policy({**base_cell, "method": cell.get("base", "dqn")})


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

    m = cell["method"]
    predict = m.endswith("_pred") or bool(cell.get("predict", False))
    filt = None
    if m.startswith("hybrid_filtered"):
        overrides = {k: cell[k] for k in ("A_max", "TTC_min", "gap_min") if k in cell}
        preset = cell.get("filter") or ("pred" if predict else None)
        filt = StalenessFilter(load_filter_config(preset, **overrides))
    adv = build_advisor(cell)
    return HybridPolicy(build_base(cell), adv, int(cell.get("k", 0)), filt, name=m,
                        backend=getattr(adv, "backend", None), predict=predict,
                        lane_hold=bool(cell.get("lane_hold", False)),
                        lane_hold_action=cell.get("lane_hold_action", "slower"))


def build_llm_only_pred(cell: dict):
    """llm_only_pred: session B's LLM-only driver, with the query describing the predicted scene.
    Subclasses B's LLMOnlyPolicy (its file is not changed); the advisor comes from `advisor`
    (default dilu, with `llm`)."""
    from llmdelay.delay import DelayedAdvisor
    from llmdelay.policies.llm_only import LLMOnlyPolicy

    class LLMOnlyPredPolicy(LLMOnlyPolicy):
        name = "llm_only_pred"

        def reset(self, env, seed: int) -> None:
            super().reset(env, seed)
            self.delayed = DelayedAdvisor(self.rec, self.k, predict=True)

        def episode_info(self) -> dict:
            return {**super().episode_info(), "predict": True}

    adv = build_advisor(cell)
    return LLMOnlyPredPolicy(adv, k=int(cell.get("k", 0)), backend=getattr(adv, "backend", None))


HYBRID_METHODS = ("hybrid_unfiltered", "hybrid_filtered", "hybrid_unfiltered_pred", "hybrid_filtered_pred")


def build_policy(cell: dict):
    m = cell["method"]
    if m not in POLICY_BUILDERS and m not in ("idm", "random", "dqn", "llm_only_pred", *HYBRID_METHODS):
        _load_plugins()
    if m in POLICY_BUILDERS:
        return POLICY_BUILDERS[m](cell)
    if m in HYBRID_METHODS:
        return build_hybrid(cell)
    if m == "llm_only_pred":
        return build_llm_only_pred(cell)
    if m == "idm":
        from llmdelay.policies.idm import IDMPolicy
        return IDMPolicy()
    if m == "random":
        from llmdelay.policies.random import RandomPolicy
        return RandomPolicy()
    if m == "dqn":
        from llmdelay.policies.dqn import DQNPolicy
        p = DQNPolicy(cell.get("dqn_model"))
        if cell.get("lane_hold"):
            from llmdelay.policies.lane_hold import LaneHoldPolicy
            p = LaneHoldPolicy(p, cell.get("lane_hold_action", "slower"))
        return p
    raise KeyError(f"unknown method {m!r}")
