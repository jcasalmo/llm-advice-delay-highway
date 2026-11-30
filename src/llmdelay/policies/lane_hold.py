"""Lane hold (E5): stop the base driver from changing lanes while an LLM query is pending.

E5's scene prediction keeps the ego in its lane, but the DQN changes lane so often that the
prediction is wrong most of the time (results/summary/e5_prediction_accuracy.csv). With lane
hold, a LANE_LEFT / LANE_RIGHT from the base is replaced by a lane-keeping action, chosen by
`mode` (cell field `lane_hold_action`):
- "slower" (default): SLOWER. The DQN changes lane to get around traffic ahead, so staying in
  lane means slowing down. Mock check, DQN + hold, no LLM, tuning seeds: collision 0.40 (DQN
  alone 0.47), distance 385 m (705 m).
- "q": the DQN's own best lane-keeping action (argmax of its Q-values over IDLE/FASTER/SLOWER,
  from the forward pass it just made): collision 0.97. The DQN's Q-values for non-chosen actions
  aren't meaningful enough here: it often picks FASTER or IDLE and drives into the car it was
  avoiding.
- "idle": IDLE: collision 0.97.
Bases without Q-values fall back to IDLE in mode "q". LLM advice itself may still change lanes.

- In the hybrids (cell field `lane_hold: true`) the hold is active whenever a query is pending,
  which for k >= 1 is almost the whole episode (the next query leaves when an answer arrives).
- `LaneHoldPolicy(base)`: the always-on version, the "DQN + lane hold, no LLM" control
  (cell {"method": "dqn", "lane_hold": true}).
"""
from __future__ import annotations

from llmdelay.policies.base import BasePolicy

LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER = 0, 1, 2, 3, 4
LANE_CHANGES = (LANE_LEFT, LANE_RIGHT)
KEEP_LANE = (IDLE, FASTER, SLOWER)


MODES = ("slower", "q", "idle")


def hold_action(base, action: int, mode: str = "slower") -> int:
    """`action` unless it is a lane change; then the lane-keeping action `mode` picks."""
    action = int(action)
    if action not in LANE_CHANGES:
        return action
    if mode == "slower":
        return SLOWER
    if mode == "idle":
        return IDLE
    if mode != "q":
        raise ValueError(f"lane_hold_action must be one of {MODES}, got {mode!r}")
    q = getattr(base, "last_q", None)
    if q is not None:
        return int(max(KEEP_LANE, key=lambda a: q[a]))
    return IDLE


class LaneHoldPolicy(BasePolicy):
    def __init__(self, base, mode: str = "slower"):
        if mode not in MODES:
            raise ValueError(f"lane_hold_action must be one of {MODES}, got {mode!r}")
        self.base = base
        self.mode = mode
        self.name = getattr(base, "name", "base")
        self.obs_type = getattr(base, "obs_type", "kinematics")
        self.k = getattr(base, "k", -1)
        self.blocked = 0

    def reset(self, env, seed: int) -> None:
        self.base.reset(env, seed)
        self.blocked = 0

    def act(self, env, obs, t: int) -> int:
        a = int(self.base.act(env, obs, t))
        h = hold_action(self.base, a, self.mode)
        self.blocked += int(h != a)
        return h

    def step_info(self) -> dict:
        return self.base.step_info()

    def episode_info(self) -> dict:
        return {**self.base.episode_info(), "lane_hold": True, "lane_hold_action": self.mode,
                "lane_changes_blocked": self.blocked}
