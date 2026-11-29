"""Rule-based IDM/MOBIL-like driver over the ground-truth snapshot.

A sanity driver, and the decision rule behind llm/mock.py's MockAdvisor.
"""
from __future__ import annotations

from llmdelay.policies.base import BasePolicy
from llmdelay.snapshot import Snapshot, gap, lead_vehicle, take_snapshot, ttc

LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER = 0, 1, 2, 3, 4


def lane_is_free(s: Snapshot, lane: int, front_gap_min: float = 25.0, rear_gap_min: float = 12.0) -> bool:
    if lane < 0 or lane >= s.lanes_count:
        return False
    front = lead_vehicle(s, lane, ahead=True)
    rear = lead_vehicle(s, lane, ahead=False)
    if front is not None:
        if gap(s, front) < front_gap_min or ttc(s, front) < 4.0:
            return False
    if rear is not None:
        g = gap(s, rear)
        closing = rear.speed - s.ego.speed
        if g < rear_gap_min or (closing > 0 and g / closing < 3.0):
            return False
    return True


def idm_decide(s: Snapshot, *, v_max: float = 29.0, safe_gap: float = 20.0,
               ttc_slow: float = 4.0, lane_changes: bool = True) -> int:
    ego = s.ego
    lead = lead_vehicle(s, ego.lane, ahead=True)
    g = gap(s, lead) if lead is not None else float("inf")
    tc = ttc(s, lead)
    blocked = lead is not None and (g < safe_gap or tc < ttc_slow)
    if blocked:
        if lane_changes:
            # MOBIL-like: move only if the adjacent lane's front vehicle is farther / faster.
            for action, lane in ((LANE_LEFT, ego.lane - 1), (LANE_RIGHT, ego.lane + 1)):
                if lane_is_free(s, lane):
                    f = lead_vehicle(s, lane, ahead=True)
                    if f is None or gap(s, f) > g + 10.0:
                        return action
        return SLOWER
    if lead is not None and g < 2.0 * safe_gap and ego.speed > lead.speed:
        return IDLE
    if ego.speed < v_max and (lead is None or g > 2.0 * safe_gap):
        return FASTER
    return IDLE


class IDMPolicy(BasePolicy):
    name = "idm"

    def __init__(self, lane_changes: bool = True):
        self.lane_changes = lane_changes

    def act(self, env, obs, t: int) -> int:
        return idm_decide(take_snapshot(env, t), lane_changes=self.lane_changes)
