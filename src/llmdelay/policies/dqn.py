"""CNN-DQN driver (plans/02_dqn_baseline.md): greedy SB3 DQN on the 4x128x64 image stack.

The frame stack lives in highway-env's GrayscaleObservation and is re-initialised by
env.reset(), so the policy itself is stateless. Models are loaded once per process and shared
across threads (run_many), on CPU by default (the cluster GPU belongs to vLLM).
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

from llmdelay.policies.base import BasePolicy
from llmdelay.scenarios import REPO_ROOT

DEFAULT_MODEL = REPO_ROOT / "models" / "dqn_final.zip"
_CACHE: dict = {}
_LOCK = threading.Lock()


def load_model(path: str | Path | None = None, device: str | None = None):
    from stable_baselines3 import DQN

    path = Path(path) if path else Path(os.environ.get("LLMDELAY_DQN_MODEL", DEFAULT_MODEL))
    if not path.is_absolute():
        path = REPO_ROOT / path
    device = device or os.environ.get("LLMDELAY_DQN_DEVICE", "cpu")
    key = (str(path), device)
    with _LOCK:
        if key not in _CACHE:
            _CACHE[key] = DQN.load(str(path), device=device, custom_objects={
                "learning_rate": 0.0, "lr_schedule": lambda _: 0.0, "exploration_schedule": lambda _: 0.0})
        return _CACHE[key]


class DQNPolicy(BasePolicy):
    name = "dqn"

    def __init__(self, model_path: str | Path | None = None, device: str | None = None):
        self.model = load_model(model_path, device)
        self.obs_type = "kinematics" if self.model.policy.__class__.__name__ == "MlpPolicy" else "image"
        self.model_path = str(model_path or DEFAULT_MODEL)

    def q_values(self, obs):
        """Q-values of the 5 meta-actions for this observation (one forward pass)."""
        import torch

        pol = self.model.policy
        obs_t, _ = pol.obs_to_tensor(obs)
        with torch.no_grad():
            return pol.q_net(obs_t)[0].cpu().numpy()

    def act(self, env, obs, t: int) -> int:
        # greedy = argmax Q, exactly what model.predict(deterministic=True) returns; the Q-values
        # are kept for lane hold (policies/lane_hold.py) so it needs no second forward pass
        self.last_q = self.q_values(obs)
        return int(self.last_q.argmax())

    def episode_info(self) -> dict:
        return {"dqn_model": Path(self.model_path).name}
