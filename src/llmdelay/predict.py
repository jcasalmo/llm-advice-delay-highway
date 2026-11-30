"""Delay compensation by scene prediction (E5).

An answer to a query sent at step t_q is applied at t_q + k. With prediction the query does not
describe the scene at t_q but the scene predicted for t_q + k, so the advice is about the moment
it will be used.

Prediction model (deliberately simple, the same for every vehicle):
- every vehicle keeps its current speed and its current lane: it moves `speed * dt` along the
  road (dt = k / policy_frequency seconds), its lateral position snaps to the lane centre and
  its heading to the lane's (a lane change in progress is not continued);
- the ego is treated the same way by default (current speed, current lane). Rolling the ego
  forward with the DQN's own future actions would need the DQN's image observations of scenes
  that do not exist yet, so it is not done. `predict_snapshot` accepts an optional
  `ego_action_plan` (one meta-action per step) for analysis, with a simple model: lane changes
  move the ego one lane at that step, FASTER/SLOWER move its target speed one step of the
  DiLu speed grid and it reaches the target within the step;
- vehicle ids are kept; vehicles that leave the 200 m window around the predicted ego are dropped.

Two entry points that agree with each other (tested):
- `predict_snapshot(snap, k)`: pure, for the mock advisors, the filter and tests;
- `predicted_scene(env, k)`: a context manager that writes the predicted state into the live
  env's vehicles and restores it exactly on exit. DiLu's describer reads the live env, so
  calling the advisor inside it gives the predicted scene in DiLu's exact prompt wording.
  Unlike `predict_snapshot`, it also moves vehicles that were outside the 200 m window and
  enter it by t_q + k.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace

import numpy as np

from llmdelay.scenarios import target_speeds
from llmdelay.snapshot import SNAPSHOT_RANGE_M, Snapshot, VehicleState

LANE_WIDTH = 4.0  # highway-env StraightLane.DEFAULT_WIDTH; lane i's centre is y = 4 i in highway-v0
LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER = 0, 1, 2, 3, 4


def step_seconds(env) -> float:
    """Seconds per decision step (1 / policy_frequency)."""
    try:
        return 1.0 / float(env.unwrapped.config["policy_frequency"])
    except Exception:
        return 1.0


def _roll(v: VehicleState, dt: float) -> VehicleState:
    return replace(v, x=v.x + v.speed * dt, y=v.lane * LANE_WIDTH, heading=0.0)


def _roll_ego_plan(ego: VehicleState, plan, lanes_count: int, step_dt: float) -> VehicleState:
    speeds = np.asarray(target_speeds(), dtype=float)
    lane, x, v = ego.lane, ego.x, ego.speed
    for a in plan:
        a = int(a)
        if a == LANE_LEFT:
            lane = max(lane - 1, 0)
        elif a == LANE_RIGHT:
            lane = min(lane + 1, lanes_count - 1)
        idx = int(np.argmin(np.abs(speeds - v)))
        if a == FASTER:
            idx = min(idx + 1, len(speeds) - 1)
        elif a == SLOWER:
            idx = max(idx - 1, 0)
        v_new = float(speeds[idx]) if a in (FASTER, SLOWER) else v
        x += 0.5 * (v + v_new) * step_dt  # linear speed change over the step
        v = v_new
    return replace(ego, lane=lane, x=x, y=lane * LANE_WIDTH, speed=v, heading=0.0)


def predict_snapshot(snap: Snapshot, k: int, ego_action_plan=None, *, step_dt: float = 1.0) -> Snapshot:
    """The scene predicted k decision steps after `snap` (see module docstring).

    ego_action_plan: None (ego keeps speed and lane) or a sequence of k meta-actions.
    step_dt: seconds per decision step (1 s in all our scenarios).
    """
    k = int(k)
    if k < 0:
        raise ValueError("k must be >= 0")
    if k == 0:
        return snap
    dt = k * step_dt
    if ego_action_plan is None:
        ego = _roll(snap.ego, dt)
    else:
        if len(ego_action_plan) != k:
            raise ValueError(f"ego_action_plan needs {k} actions, got {len(ego_action_plan)}")
        ego = _roll_ego_plan(snap.ego, ego_action_plan, snap.lanes_count, step_dt)
    others = tuple(o for o in (_roll(v, dt) for v in snap.others) if abs(o.x - ego.x) <= SNAPSHOT_RANGE_M)
    return Snapshot(t=snap.t + k, ego=ego, others=others, lanes_count=snap.lanes_count)


@contextmanager
def predicted_scene(env, k: int):
    """Temporarily move every vehicle on the road to its predicted state k steps ahead.

    Changes position, heading and the displayed acceleration (0: constant velocity); lanes and
    speeds are unchanged. Everything is restored on exit (the original objects are put back),
    even if the body raises. Nothing must step the env inside the block.
    """
    base = env.unwrapped
    k = int(k)
    if k <= 0:
        yield base
        return
    dt = k * step_seconds(env)
    saved = []
    try:
        for v in base.road.vehicles:
            saved.append((v, v.position, v.heading, v.action))
            lane = base.road.network.get_lane(v.lane_index)
            s, _ = lane.local_coordinates(v.position)
            s_new = s + v.speed * dt
            v.position = np.asarray(lane.position(s_new, 0.0), dtype=float)
            v.heading = float(lane.heading_at(s_new))
            act = getattr(v, "action", None)
            if isinstance(act, dict):
                v.action = {**act, "acceleration": 0.0}
        yield base
    finally:
        for v, pos, heading, action in reversed(saved):
            v.position = pos
            v.heading = heading
            v.action = action
