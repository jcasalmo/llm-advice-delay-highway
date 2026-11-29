"""DiLu's scenario describer, ported from dilu/scenario/envScenario.py (PJLab-ADG/DiLu, Apache-2.0).

Only the highway (straight-lane) branch is ported; the intersection branch is not used. Wording
is kept identical to the released code. Two deliberate changes:
- Vehicle ids: DiLu prints `id(sv) % 1000`, a memory address, which changes on every run and
  would make prompts (and the cache) non-reproducible. We print a deterministic 3-digit id
  derived from the episode-stable vehicle id (llmdelay.snapshot): same seed -> same prompt.
- No sqlite logging (DBBridge) and no plotting.
"""
from __future__ import annotations

import math

import numpy as np
from highway_env.road.lane import StraightLane

from llmdelay.snapshot import vehicle_id

ACTIONS_DESCRIPTION = {
    0: "Turn-left - change lane to the left of the current lane",
    1: "IDLE - remain in the current lane with current speed",
    2: "Turn-right - change lane to the right of the current lane",
    3: "Acceleration - accelerate the vehicle",
    4: "Deceleration - decelerate the vehicle",
}
_LANE_RANK = {1: "second", 2: "third", 3: "fourth"}


def display_id(vid: int) -> int:
    """Stable vehicle id -> a 3-digit-style label like DiLu's `id(v) % 1000` (bijective on 0..999)."""
    return (vid * 389 + 101) % 1000


class DiLuDescriber:
    """Text description of the ego's surroundings, read live from env.unwrapped."""

    def __init__(self, env):
        self.env = env.unwrapped

    # --- helpers (names follow EnvScenario) ---
    @property
    def ego(self):
        return self.env.vehicle

    @property
    def network(self):
        return self.env.road.network

    def _label(self, v) -> int:
        return display_id(vehicle_id(self.env, v))

    def get_surround_vehicles(self, vehicles_count: int):
        return self.env.road.close_vehicles_to(
            self.ego, self.env.PERCEPTION_DISTANCE, count=vehicles_count - 1, see_behind=True, sort=True)

    def get_lane_position(self, vehicle) -> float:
        lane = self.network.get_lane(vehicle.lane_index)
        if not isinstance(lane, StraightLane):
            raise ValueError("The vehicle is in a junction, can't get lane position")
        return float(np.linalg.norm(vehicle.position - lane.start))

    def relative_state(self, sv) -> str:
        rel = sv.position - self.ego.position
        cos_val = rel[0] * math.cos(self.ego.heading) + rel[1] * math.sin(self.ego.heading)
        return "is ahead of you" if cos_val >= 0 else "is behind of you"

    def _closest(self, svs):
        if not svs:
            return None
        return min(svs, key=lambda sv: np.linalg.norm(self.ego.position - sv.position))

    def _ahead_behind(self, svs):
        ahead = [sv for sv in svs if self.relative_state(sv) == "is ahead of you"]
        behind = [sv for sv in svs if self.relative_state(sv) != "is ahead of you"]
        return self._closest(ahead), self._closest(behind)

    def _valid_vehicles(self, svs, cur):
        side = self.network.all_side_lanes(cur)
        nxt = self.network.next_lane(cur, self.ego.route, self.ego.position)
        groups = {"current lane": [], "left lane": [], "right lane": [], "target lane": []}
        for sv in svs:
            lidx = sv.lane_index
            if lidx in side:
                if lidx == cur:
                    groups["current lane"].append(sv)
                else:
                    rel = lidx[2] - cur[2]
                    if rel == 1:
                        groups["right lane"].append(sv)
                    elif rel == -1:
                        groups["left lane"].append(sv)
            elif lidx == nxt:
                groups["target lane"].append(sv)
        valid = []
        for v in groups.values():
            a, b = self._ahead_behind(v)
            valid += [x for x in (a, b) if x is not None]
        return valid

    # --- the three texts DiLu builds ---
    def road_condition(self) -> str:
        cur = self.ego.lane_index
        num = len(self.network.all_side_lanes(cur))
        if num == 1:
            d = "You are driving on a road with only one lane, you can't change lane. "
        else:
            rank = cur[2]
            if rank == 0:
                d = f"You are driving on a road with {num} lanes, and you are currently driving in the leftmost lane. "
            elif rank == num - 1:
                d = f"You are driving on a road with {num} lanes, and you are currently driving in the rightmost lane. "
            else:
                d = f"You are driving on a road with {num} lanes, and you are currently driving in the {_LANE_RANK[rank]} lane from the left. "
        e = self.ego
        d += (f"Your current position is `({e.position[0]:.2f}, {e.position[1]:.2f})`, speed is {e.speed:.2f} m/s, "
              f"acceleration is {e.action['acceleration']:.2f} m/s^2, and lane position is {self.get_lane_position(e):.2f} m.\n")
        return d

    def surrounding(self) -> str:
        cur = self.ego.lane_index
        side = self.network.all_side_lanes(cur)
        nxt = self.network.next_lane(cur, self.ego.route, self.ego.position)
        svs = self.get_surround_vehicles(10)
        none = "There are no other vehicles driving near you, so you can drive completely according to your own ideas.\n"
        if not svs:
            return none
        valid = self._valid_vehicles(svs, cur)
        out = ""
        for sv in svs:
            if sv not in valid:
                continue
            lidx = sv.lane_index
            if lidx in side:
                if lidx == cur:
                    where = "on the same lane as you"
                else:
                    rel = lidx[2] - cur[2]
                    if rel == 1:
                        where = "on the lane to your right"
                    elif rel == -1:
                        where = "on the lane to your left"
                    else:
                        continue
            elif lidx == nxt:
                where = "on your target lane"
            else:
                continue
            out += f"- Vehicle `{self._label(sv)}` is driving {where} and {self.relative_state(sv)}. "
            out += (f"The position of it is `({sv.position[0]:.2f}, {sv.position[1]:.2f})`, speed is {sv.speed:.2f} m/s, "
                    f"acceleration is {sv.action['acceleration']:.2f} m/s^2, and lane position is {self.get_lane_position(sv):.2f} m.\n")
        if out:
            return "There are other vehicles driving around you, and below is their basic information:\n" + out
        return none

    def describe(self) -> str:
        """EnvScenario.describe(frame): road condition + surrounding vehicles."""
        return self.road_condition() + self.surrounding()

    def available_actions(self) -> list[int]:
        return list(self.env.get_available_actions())

    def available_actions_description(self) -> str:
        """EnvScenario.availableActionsDescription()."""
        s = "Your available actions are: \n"
        for a in self.available_actions():
            s += ACTIONS_DESCRIPTION[a] + " Action_id: " + str(a) + "\n"
        return s
