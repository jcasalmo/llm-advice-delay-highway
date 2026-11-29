"""Uniform random driver (sanity baseline)."""
from __future__ import annotations

import numpy as np

from llmdelay.policies.base import BasePolicy


class RandomPolicy(BasePolicy):
    name = "random"

    def __init__(self, salt: int = 7):
        self.salt = salt
        self.rng = np.random.default_rng(salt)

    def reset(self, env, seed: int) -> None:
        self.rng = np.random.default_rng([seed, self.salt])

    def act(self, env, obs, t: int) -> int:
        return int(self.rng.integers(0, 5))
