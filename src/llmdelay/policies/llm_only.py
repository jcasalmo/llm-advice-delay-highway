"""LLM-only driver with delay k (master plan §3.3).

k = 0: the LLM picks every step from the current scene (one call per step).
k > 0: one query pending at a time; its answer is applied at its arrival step t_q + k, then the
       next query is sent with the scene at that step. Between arrivals the car sends IDLE
       ("the stale plan keeps going").
The delay schedule is session A's DelayedAdvisor (llmdelay.delay) when it exists; otherwise a
minimal internal one with the same semantics (plan 04 step 2).

Cell fields used by the factory: method="llm_only", k, llm (configs/llm.yaml backend key).
"""
from __future__ import annotations

from llmdelay.llm.base import IDLE, Advice
from llmdelay.policies.base import BasePolicy
from llmdelay.snapshot import take_snapshot

try:  # session A's implementation wins
    from llmdelay.delay import DelayedAdvisor as _Delayed
except ImportError:  # pragma: no cover - until delay.py exists
    _Delayed = None


class _SimpleDelayed:
    """Fallback DelayedAdvisor: step(env, t) -> Advice | None (plan 04 step 2 semantics)."""

    def __init__(self, advisor, k: int):
        self.advisor, self.k = advisor, int(k)
        self.pending: tuple[Advice, int] | None = None

    def _query(self, env, t):
        snap = take_snapshot(env, t)
        adv = self.advisor.advise(env, snap)
        adv.query_snapshot = snap
        self.pending = (adv, t + self.k)

    def step(self, env, t: int) -> Advice | None:
        if self.pending is None:
            self._query(env, t)
        adv, due = self.pending
        if t < due:
            return None
        self.pending = None
        if self.k > 0:
            self._query(env, t)  # next query with the scene at the arrival step
        return adv


class _Recorder:
    """Wraps an advisor and keeps every Advice it returned (calls issued, even if never applied)."""

    def __init__(self, advisor):
        self.advisor = advisor
        self.log: list[Advice] = []

    def advise(self, env, snapshot) -> Advice:
        a = self.advisor.advise(env, snapshot)
        self.log.append(a)
        return a


class LLMOnlyPolicy(BasePolicy):
    name = "llm_only"
    obs_type = "kinematics"

    def __init__(self, advisor, k: int = 0, backend: str | None = None):
        self.base_advisor = advisor
        self.k = int(k)
        self.backend = backend or getattr(advisor, "backend", "unknown")
        self.reset(None, -1)

    def reset(self, env, seed: int) -> None:
        self.rec = _Recorder(self.base_advisor)
        self.delayed = (_Delayed or _SimpleDelayed)(self.rec, self.k)
        self.applied = 0
        self.applied_parse_fail = 0
        self._last: dict = {}

    def act(self, env, obs, t: int) -> int:
        adv = self.delayed.step(env, t)
        if adv is None:
            self._last = {"source": "idle_wait", "action": IDLE}
            return IDLE
        self.applied += 1
        self.applied_parse_fail += int(adv.parse_fail)
        self._last = {"source": "llm", "action": adv.action, "query_t": adv.query_t,
                      "age": t - adv.query_t, "parse_fail": adv.parse_fail}
        return int(adv.action)

    def step_info(self) -> dict:
        return dict(self._last)

    def episode_info(self) -> dict:
        log = self.rec.log
        lat = [a.latency_s for a in log]
        return {
            "llm_backend": self.backend,
            "llm_calls": sum(a.calls for a in log),
            "llm_queries": len(log),
            "llm_cached": sum(int(a.cached) for a in log),
            "llm_tokens_in": sum(a.tokens_in for a in log),
            "llm_tokens_out": sum(a.tokens_out for a in log),
            "llm_cost": round(sum(a.cost for a in log), 6),
            "llm_latency_mean": (sum(lat) / len(lat)) if lat else 0.0,
            "parse_fails": sum(int(a.parse_fail) for a in log),
            "check_prompts": sum(int(a.used_check_prompt) for a in log),
            "unavailable_actions": sum(int(a.extra.get("unavailable", False)) for a in log),
            "advice_applied": self.applied,
        }


def build_llm_only(cell: dict) -> LLMOnlyPolicy:
    from llmdelay.llm.dilu import DiLuAdvisor
    adv = DiLuAdvisor(cell.get("llm"))
    return LLMOnlyPolicy(adv, k=int(cell.get("k", 0)), backend=adv.backend)


def _register() -> None:
    from llmdelay.policies import factory
    factory.POLICY_BUILDERS.setdefault("llm_only", build_llm_only)
    factory.ADVISOR_BUILDERS.setdefault("dilu", lambda cell: __import__(
        "llmdelay.llm.dilu", fromlist=["DiLuAdvisor"]).DiLuAdvisor(cell.get("llm")))


_register()
