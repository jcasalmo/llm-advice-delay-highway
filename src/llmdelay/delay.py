"""Delayed LLM advice (master plan §3.3-3.4, plan 04 step 2).

DelayedAdvisor(advisor, k).step(env, t) -> Advice | None

One query is pending at a time. Advice computed from the snapshot at step t_q is returned at
step t_q + k (with `advice.query_snapshot` set, for the filter). On arrival, if k > 0, the
next query is sent at once with the scene at the arrival step. k = 0: query and return in the
same step, one call per step.

The advisor is called at query time, when env and snapshot match (DiLu's describer reads the
live env). The delay is simulated: the simulator waits for the answer, so results are
deterministic given the answers.

predict=True (E5, llmdelay.predict): the query describes the scene predicted for the arrival step
t + k instead of the scene at t. The advisor is called inside `predicted_scene(env, k)` (the live
env temporarily holds the predicted state, restored afterwards) with the snapshot taken there, so
`advice.query_snapshot` is the predicted scene (its .t = t + k) and the filter's scene rule
checks the prediction against the scene that actually arrives. `advice.query_t` stays t.

Queries whose answer could only arrive after the episode's last decision step
(t + k > duration - 1) are not sent (skip_unreachable=True): they could never affect driving
and would only cost GPU time.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from llmdelay.predict import predicted_scene
from llmdelay.snapshot import Snapshot, take_snapshot

DELAYS = (0, 1, 2, 4, 8, 16)


@dataclass
class DelayLog:
    query_steps: list[int] = field(default_factory=list)
    arrival_steps: list[int] = field(default_factory=list)
    skipped_unreachable: int = 0


class DelayedAdvisor:
    def __init__(self, advisor, k: int, *, skip_unreachable: bool = True, horizon: int | None = None,
                 predict: bool = False):
        if int(k) < 0:
            raise ValueError("k must be >= 0")
        self.advisor = advisor
        self.k = int(k)
        self.skip_unreachable = skip_unreachable
        self.horizon = horizon  # number of decision steps; read from env if None
        self.predict = bool(predict)
        self.pending = None  # (advice, due_step)
        self.log = DelayLog()
        self._exhausted = False

    def reset(self) -> None:
        self.pending = None
        self.log = DelayLog()
        self._exhausted = False

    def _horizon(self, env) -> int | None:
        if self.horizon is not None:
            return self.horizon
        try:
            return int(env.unwrapped.config["duration"])
        except Exception:
            return None

    def _query(self, env, t: int) -> None:
        if self._exhausted:
            return
        h = self._horizon(env)
        if self.skip_unreachable and h is not None and t + self.k > h - 1:
            self.log.skipped_unreachable += 1
            self._exhausted = True  # t only grows, so no later query could arrive either
            return
        if self.predict and self.k > 0:
            with predicted_scene(env, self.k):
                snap: Snapshot = take_snapshot(env, t + self.k)
                adv = self.advisor.advise(env, snap)
        else:
            snap = take_snapshot(env, t)
            adv = self.advisor.advise(env, snap)
        adv.query_t = t
        adv.query_snapshot = snap
        self.pending = (adv, t + self.k)
        self.log.query_steps.append(t)

    def step(self, env, t: int):
        if self.pending is None:
            self._query(env, t)
            if self.pending is None:
                return None
        adv, due = self.pending
        if t < due:
            return None
        self.pending = None
        self.log.arrival_steps.append(t)
        if self.k > 0:
            self._query(env, t)  # the next query uses the scene at the arrival step
        return adv
