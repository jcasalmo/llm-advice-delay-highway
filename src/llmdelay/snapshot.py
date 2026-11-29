"""Ground-truth state snapshots (master plan §6).

Vehicle ids are stable within an episode: ScenarioWrapper numbers every vehicle at reset
(ego = 0, then road.vehicles order) and stores the id on the vehicle object.
"""
from __future__ import annotations

from dataclasses import dataclass

SNAPSHOT_RANGE_M = 200.0
_ID_ATTR = "_llmdelay_vid"


@dataclass(frozen=True)
class VehicleState:
    vid: int
    lane: int
    x: float
    y: float
    speed: float
    heading: float


@dataclass(frozen=True)
class Snapshot:
    t: int  # decision step
    ego: VehicleState
    others: tuple[VehicleState, ...]  # all vehicles within 200 m (longitudinally) of the ego
    lanes_count: int


def assign_ids(base_env) -> None:
    """Number all vehicles on the road (ego first). Called by ScenarioWrapper.reset()."""
    road = base_env.road
    ego = base_env.vehicle
    ordered = [ego] + [v for v in road.vehicles if v is not ego]
    for i, v in enumerate(ordered):
        setattr(v, _ID_ATTR, i)
    base_env._llmdelay_next_vid = len(ordered)


def vehicle_id(base_env, v) -> int:
    vid = getattr(v, _ID_ATTR, None)
    if vid is None:  # a vehicle spawned after reset (not used in highway-v0)
        vid = getattr(base_env, "_llmdelay_next_vid", 10_000)
        base_env._llmdelay_next_vid = vid + 1
        setattr(v, _ID_ATTR, vid)
    return vid


def vehicle_state(base_env, v) -> VehicleState:
    return VehicleState(
        vid=vehicle_id(base_env, v),
        lane=int(v.lane_index[2]),
        x=float(v.position[0]),
        y=float(v.position[1]),
        speed=float(v.speed),
        heading=float(v.heading),
    )


def take_snapshot(env, t: int) -> Snapshot:
    """Pure read of env.unwrapped.road (apart from lazily numbering new vehicles)."""
    base = env.unwrapped
    ego_v = base.vehicle
    ego = vehicle_state(base, ego_v)
    others = tuple(
        vehicle_state(base, v)
        for v in base.road.vehicles
        if v is not ego_v and abs(float(v.position[0]) - ego.x) <= SNAPSHOT_RANGE_M
    )
    return Snapshot(t=int(t), ego=ego, others=others, lanes_count=int(base.config["lanes_count"]))


def lead_vehicle(s: Snapshot, lane: int, ahead: bool = True) -> VehicleState | None:
    """Nearest vehicle in `lane` ahead of (ahead=True) or behind (ahead=False) the ego."""
    best = None
    for v in s.others:
        if v.lane != lane:
            continue
        dx = v.x - s.ego.x
        if ahead and dx >= 0 and (best is None or dx < best.x - s.ego.x):
            best = v
        elif not ahead and dx < 0 and (best is None or dx > best.x - s.ego.x):
            best = v
    return best


VEHICLE_LENGTH = 5.0


def gap(s: Snapshot, other: VehicleState) -> float:
    """Bumper-to-bumper longitudinal gap between ego and `other` (m, >= 0 means no overlap)."""
    return abs(other.x - s.ego.x) - VEHICLE_LENGTH


def ttc(s: Snapshot, lead: VehicleState | None) -> float:
    """Time to collision with a lead vehicle at constant speeds (inf if not closing)."""
    if lead is None:
        return float("inf")
    closing = s.ego.speed - lead.speed
    if closing <= 1e-6:
        return float("inf")
    return max(gap(s, lead), 0.0) / closing
