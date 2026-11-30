"""DQN + delayed-LLM hybrids (master plan §3.3, plan 04 step 4).

HybridPolicy(base, advisor, k, filt=None)
  Every step the base policy (the DQN) acts. One LLM query is pending at a time (DelayedAdvisor).
  On the step advice arrives it REPLACES the base action, unless
    - the filter rejects it (filtered hybrid; reason logged), or
    - the reply could not be parsed (parse_fail): there is no real advice, so the base acts.
  At k = 0 advice arrives every step, so the unfiltered hybrid acts like the LLM-only driver.

Method names: hybrid_unfiltered (filt=None), hybrid_filtered; with predict=True (E5: the LLM sees
the scene predicted for the arrival step, see llmdelay.predict) hybrid_unfiltered_pred and
hybrid_filtered_pred.
"""
from __future__ import annotations

from llmdelay.delay import DelayedAdvisor
from llmdelay.filter import RULES
from llmdelay.policies.base import BasePolicy
from llmdelay.snapshot import take_snapshot


class _Recorder:
    """Keeps every Advice the advisor returned (all calls made, even if never applied)."""

    def __init__(self, advisor):
        self.advisor = advisor
        self.log = []

    def advise(self, env, snapshot):
        a = self.advisor.advise(env, snapshot)
        self.log.append(a)
        return a


class HybridPolicy(BasePolicy):
    def __init__(self, base, advisor, k: int, filt=None, name: str | None = None,
                 backend: str | None = None, predict: bool = False):
        self.base = base
        self.predict = bool(predict)
        self.advisor = advisor
        self.k = int(k)
        self.filt = filt
        self.name = name or (("hybrid_filtered" if filt is not None else "hybrid_unfiltered")
                             + ("_pred" if self.predict else ""))
        self.obs_type = getattr(base, "obs_type", "kinematics")
        self.backend = backend or getattr(advisor, "backend", "unknown")
        self._new_episode()

    def _new_episode(self):
        self.rec = _Recorder(self.advisor)
        self.delayed = DelayedAdvisor(self.rec, self.k, predict=self.predict)
        self.c = {"advice_arrived": 0, "advice_applied": 0, "advice_overrode_dqn": 0,
                  "advice_parse_fail_ignored": 0,
                  **{f"advice_rejected_{r}": 0 for r in RULES},
                  **{f"would_fail_{r}": 0 for r in RULES}}
        self._last: dict = {}

    def reset(self, env, seed: int) -> None:
        self.base.reset(env, seed)
        if hasattr(self.advisor, "reset"):
            self.advisor.reset(seed)
        self._new_episode()

    def act(self, env, obs, t: int) -> int:
        a_base = int(self.base.act(env, obs, t))
        adv = self.delayed.step(env, t)
        info = {"source": "base", "base_action": a_base}
        if adv is None:
            self._last = info
            return a_base
        self.c["advice_arrived"] += 1
        info.update(advice=int(adv.action), query_t=adv.query_t, age=t - adv.query_t)
        if adv.parse_fail:
            self.c["advice_parse_fail_ignored"] += 1
            info["reject"] = "parse_fail"
            self._last = info
            return a_base
        if self.filt is not None:
            ok, reason = self.filt.check(adv, adv.query_snapshot, take_snapshot(env, t), t)
            for r, failed in self.filt.last_flags.items():
                self.c[f"would_fail_{r}"] += int(failed)
            if not ok:
                self.c[f"advice_rejected_{reason}"] += 1
                info["reject"] = reason
                self._last = info
                return a_base
        self.c["advice_applied"] += 1
        self.c["advice_overrode_dqn"] += int(adv.action != a_base)
        info["source"] = "llm"
        self._last = info
        return int(adv.action)

    def step_info(self) -> dict:
        return dict(self._last)

    def episode_info(self) -> dict:
        log = self.rec.log
        lat = [a.latency_s for a in log]
        return {
            "llm_backend": self.backend,
            "llm_calls": sum(getattr(a, "calls", 1) for a in log),
            "llm_queries": len(log),
            "llm_cached": sum(int(a.cached) for a in log),
            "llm_tokens_in": sum(a.tokens_in for a in log),
            "llm_tokens_out": sum(a.tokens_out for a in log),
            "llm_cost": round(sum(a.cost for a in log), 6),
            "llm_latency_mean": (sum(lat) / len(lat)) if lat else 0.0,
            "parse_fails": sum(int(a.parse_fail) for a in log),
            **self.c,
            "filter_rules": ",".join(self.filt.cfg["rules"]) if self.filt is not None else "",
            "filter_A_max": self.filt.cfg["A_max"] if self.filt is not None else None,
            "predict": self.predict,
        }
