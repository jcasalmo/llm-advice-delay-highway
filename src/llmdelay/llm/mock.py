"""Mock advisors (plan 04 step 1): free, deterministic stand-ins for the LLM.

MockAdvisor: the rule-based IDM driver's action for the query-time snapshot.
NoisyMockAdvisor(p_bad): the same, but with probability p_bad returns a bad action
(a lane change into an occupied lane, or FASTER when close to the lead), so the filter has
something to catch. Its randomness is derived from the scene itself (ego position + t), so it
is deterministic per scene and needs no reset.
"""
from __future__ import annotations

import numpy as np

from llmdelay.llm.base import FASTER, LANE_LEFT, LANE_RIGHT, Advice
from llmdelay.policies.idm import idm_decide
from llmdelay.snapshot import Snapshot, gap, lead_vehicle


def _advice(action: int, snapshot: Snapshot, reasoning: str, backend: str) -> Advice:
    return Advice(action=int(action), query_t=snapshot.t, reasoning=reasoning, latency_s=0.0,
                  tokens_in=0, tokens_out=0, cost=0.0, cached=False, backend=backend, parse_fail=False)


class MockAdvisor:
    backend = "mock"

    def advise(self, env, snapshot: Snapshot) -> Advice:
        return _advice(idm_decide(snapshot), snapshot, "mock: IDM rule", self.backend)


def bad_actions(s: Snapshot, near: float = 15.0, close_lead: float = 30.0) -> list[int]:
    """Actions that are clearly unsafe in this scene."""
    bad = []
    for action, lane in ((LANE_LEFT, s.ego.lane - 1), (LANE_RIGHT, s.ego.lane + 1)):
        if 0 <= lane < s.lanes_count and any(v.lane == lane and abs(v.x - s.ego.x) < near for v in s.others):
            bad.append(action)
    lead = lead_vehicle(s, s.ego.lane)
    if lead is not None and gap(s, lead) < close_lead:
        bad.append(FASTER)
    return bad


class NoisyMockAdvisor:
    backend = "noisymock"

    def __init__(self, p_bad: float = 0.3, salt: int = 0):
        self.p_bad = float(p_bad)
        self.salt = int(salt)

    def advise(self, env, snapshot: Snapshot) -> Advice:
        rng = np.random.default_rng([snapshot.t, int(abs(snapshot.ego.x) * 1000) % (2 ** 31), self.salt])
        if rng.random() < self.p_bad:
            bad = bad_actions(snapshot)
            action = int(rng.choice(bad)) if bad else FASTER
            return _advice(action, snapshot, "noisymock: bad action", self.backend)
        return _advice(idm_decide(snapshot), snapshot, "noisymock: IDM rule", self.backend)
