"""Train the CNN-DQN baseline (plans/02_dqn_baseline.md).

Each training episode resamples the scenario (dense/brake/aggressive) and uses a fresh
training seed >= 10_000 (eval seeds are 0-29, tuning seeds 100-109).

  python scripts/train_dqn.py --run cnn_v1 --steps 100000            # CNN on image obs (main)
  python scripts/train_dqn.py --run mlp_v1 --obs kinematics --steps 100000   # fallback MLP-DQN
  python scripts/train_dqn.py --run cnn_v1b --resume models/ckpt/cnn_v1/final.zip --steps 100000

Outputs: models/ckpt/<run>/ckpt_<steps>_steps.zip every 10k env steps, models/ckpt/<run>/final.zip,
monitor CSVs in results/raw/dqn/<run>/, TensorBoard in results/raw/tb/.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ("dense", "brake", "aggressive")
TRAIN_SEED0 = 10_000


class MixedScenarioEnv(gym.Wrapper):
    """Resamples the scenario and the training seed at every reset."""

    def __init__(self, rank: int, n_envs: int, obs: str, seed_offset: int = 0, reward: dict | None = None):
        from llmdelay.env import make_env

        self.rank, self.n_envs, self.obs = rank, n_envs, obs
        self.rng = np.random.default_rng([rank, seed_offset, 535])
        self.episode = 0
        self.seed_offset = seed_offset
        self.reward = reward or {}
        super().__init__(make_env("dense", TRAIN_SEED0, obs=obs))
        self.scenario = "dense"

    def reset(self, *, seed=None, options=None):
        self.scenario = str(self.rng.choice(SCENARIOS))
        self.env.reconfigure(self.scenario, self.obs)
        if self.reward:  # training-only reward shaping (evaluation never looks at rewards)
            self.env.unwrapped.configure(self.reward)
        s = TRAIN_SEED0 + self.seed_offset + self.episode * self.n_envs + self.rank
        self.episode += 1
        return self.env.reset(seed=s)

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        info["scenario"] = self.scenario
        info["crashed"] = bool(self.env.unwrapped.vehicle.crashed)
        return obs, r, term, trunc, info


def _make(rank, n_envs, obs, monitor_dir, seed_offset, reward=None):
    def thunk():
        from stable_baselines3.common.monitor import Monitor
        env = MixedScenarioEnv(rank, n_envs, obs, seed_offset, reward)
        return Monitor(env, str(monitor_dir / f"rank{rank}"), info_keywords=("scenario", "crashed"))
    return thunk



class ResumeEpsilon:
    """Picklable epsilon schedule that decays eps0 -> eps1 over the first `frac` of the new steps."""

    def __init__(self, eps0, eps1, frac, start, n_new):
        self.eps0, self.eps1, self.frac, self.start, self.n_new = eps0, eps1, frac, start, n_new

    def __call__(self, progress_remaining):
        done_new = (1.0 - progress_remaining) * (self.start + self.n_new) - self.start
        return self.eps1 + (self.eps0 - self.eps1) * max(0.0, 1 - done_new / (self.frac * self.n_new))


class ConstantSchedule:
    def __init__(self, value):
        self.value = value

    def __call__(self, _progress_remaining):
        return self.value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="cnn_v1")
    ap.add_argument("--obs", default="image", choices=["image", "kinematics"])
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--gamma", type=float, default=0.8)
    ap.add_argument("--buffer", type=int, default=15_000)
    ap.add_argument("--exploration-fraction", type=float, default=0.7)
    ap.add_argument("--exploration-final", type=float, default=0.05)
    ap.add_argument("--target-update", type=int, default=50)
    ap.add_argument("--gradient-steps", type=int, default=-1,
                    help="-1 = n_envs (one update per env step, like the single-env docs example)")
    ap.add_argument("--resume", default=None, help="continue from a saved model zip")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--collision-reward", type=float, default=None, help="override highway-env collision_reward (default -1)")
    ap.add_argument("--high-speed-reward", type=float, default=None, help="override high_speed_reward (default 0.4)")
    ap.add_argument("--resume-eps", type=float, default=None,
                    help="with --resume: start epsilon, decayed linearly to --exploration-final over --exploration-fraction")
    a = ap.parse_args()
    reward = {}
    if a.collision_reward is not None:
        reward["collision_reward"] = a.collision_reward
    if a.high_speed_reward is not None:
        reward["high_speed_reward"] = a.high_speed_reward

    import torch
    from stable_baselines3 import DQN
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv

    device = a.device if (a.device != "mps" or torch.backends.mps.is_available()) else "cpu"
    ckpt_dir = ROOT / "models" / "ckpt" / a.run
    mon_dir = ROOT / "results" / "raw" / "dqn" / a.run
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    mon_dir.mkdir(parents=True, exist_ok=True)
    venv = SubprocVecEnv([_make(i, a.n_envs, a.obs, mon_dir, a.seed_offset, reward) for i in range(a.n_envs)],
                         start_method="spawn")
    grad_steps = a.n_envs if a.gradient_steps == -1 else a.gradient_steps
    policy = "CnnPolicy" if a.obs == "image" else "MlpPolicy"
    hp = dict(learning_rate=a.lr, buffer_size=a.buffer, learning_starts=200, batch_size=32,
              gamma=a.gamma, train_freq=1, gradient_steps=grad_steps,
              target_update_interval=a.target_update, exploration_fraction=a.exploration_fraction,
              exploration_final_eps=a.exploration_final)
    if a.obs == "kinematics":
        hp["policy_kwargs"] = dict(net_arch=[256, 256])
    if a.resume:
        model = DQN.load(a.resume, env=venv, device=device, tensorboard_log=str(ROOT / "results/raw/tb"))
        eps0, eps1, frac = (a.resume_eps if a.resume_eps is not None else a.exploration_final,
                            a.exploration_final, a.exploration_fraction)
        # decay over the NEW steps only (SB3's progress counts the parent run's steps too)
        # The schedules must not capture `model`: SB3 pickles them into every checkpoint, and
        # pickling the model drags in the SubprocVecEnv (AuthenticationString TypeError).
        # learn(reset_num_timesteps=False) gives progress_remaining = 1 - num_timesteps / (start + n_new),
        # so the new-step count is recovered from progress_remaining alone.
        start, n_new = int(model.num_timesteps), a.steps
        model.exploration_schedule = ResumeEpsilon(eps0, eps1, frac, start, n_new)
        model.gamma = a.gamma
        model.learning_rate = a.lr
        model.lr_schedule = ConstantSchedule(a.lr)
    else:
        model = DQN(policy, venv, verbose=1, device=device, seed=TRAIN_SEED0 + a.seed_offset,
                    tensorboard_log=str(ROOT / "results/raw/tb"), **hp)
    meta = dict(vars(a), device=device, policy=policy, hyperparameters=hp, reward_overrides=reward,
                started=time.ctime())
    (ckpt_dir / "train_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    cb = CheckpointCallback(save_freq=max(10_000 // a.n_envs, 1), save_path=str(ckpt_dir), name_prefix="ckpt")
    t0 = time.time()
    model.learn(total_timesteps=a.steps, callback=cb, tb_log_name=a.run, log_interval=20,
                reset_num_timesteps=not a.resume, progress_bar=False)
    model.save(ckpt_dir / "final.zip")
    meta.update(wall_s=round(time.time() - t0, 1), num_timesteps=int(model.num_timesteps), finished=time.ctime())
    (ckpt_dir / "train_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"done in {time.time() - t0:.0f}s; saved {ckpt_dir / 'final.zip'}")
    venv.close()


if __name__ == "__main__":
    main()
