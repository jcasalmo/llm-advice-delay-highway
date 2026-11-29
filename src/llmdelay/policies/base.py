"""Policy interface (master plan §6)."""
from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class Policy(Protocol):
    name: str
    # Optional attributes read by the runner:
    #   obs_type: "image" | "kinematics" (default "kinematics"): what make_env builds.
    #   k: int (delay; default -1 in the results row).

    def reset(self, env, seed: int) -> None: ...

    def act(self, env, obs, t: int) -> int: ...  # action id 0-4

    def episode_info(self) -> dict: ...  # extra metrics (llm_calls, rejections, ...)


class BasePolicy:
    """Convenience base class with no-op defaults."""

    name = "base"
    obs_type = "kinematics"
    k = -1

    def reset(self, env, seed: int) -> None:
        pass

    def act(self, env, obs, t: int) -> int:
        raise NotImplementedError

    def episode_info(self) -> dict:
        return {}

    def step_info(self) -> dict:
        """Optional per-step info for traces (action source, advice, rejection...)."""
        return {}
