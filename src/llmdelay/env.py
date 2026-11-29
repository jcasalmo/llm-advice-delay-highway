"""Environment factory (master plan §3.1). Every driver calls make_env, so all drivers face
the same traffic for the same seed (the obs type does not change the dynamics)."""
from __future__ import annotations

import os

# SDL's "offscreen" driver works headless (Great Lakes). NOT "dummy": highway-env's EnvViewer
# disables all drawing when SDL_VIDEODRIVER == "dummy", so image observations come out black.
if os.environ.get("SDL_VIDEODRIVER", "") in ("", "dummy"):
    os.environ["SDL_VIDEODRIVER"] = "offscreen"
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import gymnasium as gym  # noqa: E402
import highway_env  # noqa: E402,F401  (registers highway-v0)
import numpy as np  # noqa: E402
from highway_env.vehicle.kinematics import Vehicle  # noqa: E402

from llmdelay.scenarios import scenario_config  # noqa: E402
from llmdelay.snapshot import assign_ids, vehicle_id  # noqa: E402


class SuddenBrake:
    """Overrides one vehicle's act() for `frames` simulation frames: hard braking towards
    target_speed (at most `decel`), lane kept. Then the original behaviour resumes."""

    def __init__(self, vehicle, frames: int, target_speed: float, decel: float, sim_freq: float):
        self.vehicle = vehicle
        self.frames_left = frames
        self.target = target_speed
        self.decel = decel
        self.sim_freq = sim_freq
        self.orig_target_speed = vehicle.target_speed
        vehicle.target_lane_index = vehicle.lane_index  # cancel any lane change in progress
        vehicle.act = self.act  # instance attribute shadows the class method

    def restore(self):
        v = self.vehicle
        if "act" in v.__dict__:
            del v.act
        v.target_speed = self.orig_target_speed

    @property
    def active(self) -> bool:
        return self.frames_left > 0

    def act(self, action=None):
        v = self.vehicle
        if self.frames_left <= 0 or v.crashed:
            self.restore()
            return v.act(action)
        self.frames_left -= 1
        v.target_speed = self.target
        v.follow_road()
        steering = float(np.clip(v.steering_control(v.target_lane_index),
                                 -v.MAX_STEERING_ANGLE, v.MAX_STEERING_ANGLE))
        acc = float(np.clip((self.target - v.speed) * self.sim_freq, self.decel, 0.0))
        Vehicle.act(v, {"steering": steering, "acceleration": acc})


class ScenarioWrapper(gym.Wrapper):
    """Fixes the scenario and seed, numbers vehicles, counts decision steps (self.t) and runs
    the sudden-brake event of the `brake` scenario."""

    def __init__(self, env, scenario: str, seed: int, brake: dict | None):
        super().__init__(env)
        self.scenario = scenario
        self.seed = seed
        self.brake_spec = brake
        self.t = 0
        self.brake_step: int | None = None
        self.brake_fired_t: int | None = None
        self.brake_vid: int | None = None
        self._brake: SuddenBrake | None = None

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.seed = seed
        obs, info = self.env.reset(seed=self.seed, options=options)
        base = self.env.unwrapped
        assign_ids(base)
        self.t = 0
        self.brake_fired_t = None
        self.brake_vid = None
        self._brake = None
        if self.brake_spec:
            lo, hi = self.brake_spec["step_range"]
            self.brake_step = int(np.random.default_rng(self.seed).integers(lo, hi + 1))
        else:
            self.brake_step = None
        info = dict(info, t=self.t)
        return obs, info

    def _maybe_fire_brake(self):
        if self.brake_step is None or self.brake_fired_t is not None or self.t < self.brake_step:
            return
        base = self.env.unwrapped
        ego = base.vehicle
        front, _ = base.road.neighbour_vehicles(ego, ego.lane_index)
        if front is None or front.position[0] - ego.position[0] > self.brake_spec["max_lead_distance"]:
            return  # no lead yet: retry next step
        sim_freq = base.config["simulation_frequency"]
        frames = int(round(self.brake_spec["duration_s"] * sim_freq))
        self._brake = SuddenBrake(front, frames, self.brake_spec["target_speed"],
                                  self.brake_spec["decel"], sim_freq)
        self.brake_fired_t = self.t
        self.brake_vid = vehicle_id(base, front)

    def step(self, action):
        self._maybe_fire_brake()
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.t += 1
        info = dict(info, t=self.t, brake_fired_t=self.brake_fired_t)
        return obs, reward, terminated, truncated, info

    def reconfigure(self, scenario: str, obs: str = "image"):
        """Switch scenario in place (used by DQN training to mix scenarios per episode).
        Takes effect at the next reset()."""
        env_cfg, brake = scenario_config(scenario, obs)
        self.env.unwrapped.configure(env_cfg)
        self.env.unwrapped.define_spaces()
        self.scenario = scenario
        self.brake_spec = brake


def make_env(scenario: str, seed: int, obs: str = "image", render: bool = False) -> ScenarioWrapper:
    """Build the highway-v0 env for a scenario.

    obs="image": GrayscaleObservation 128x64 stack 4 (the DQN's input).
    obs="kinematics": Kinematics (cheap; for rule/LLM drivers that read the road directly).
    render=True: render_mode="rgb_array" (videos).
    The returned env is NOT reset yet; env.reset() (no args) resets with `seed`.
    """
    env_cfg, brake = scenario_config(scenario, obs)
    if render:  # draw to an offscreen surface (works headless, e.g. on the cluster)
        env_cfg.update(offscreen_rendering=True, screen_width=900, screen_height=180)
    env = gym.make("highway-v0", render_mode="rgb_array" if render else None)
    env.unwrapped.configure(env_cfg)
    env.unwrapped.define_spaces()  # so observation_space matches `obs` before the first reset
    return ScenarioWrapper(env, scenario, seed, brake)
