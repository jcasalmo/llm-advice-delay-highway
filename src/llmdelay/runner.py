"""Episode runner (master plan §6, 01 step 8).

run_episode(policy, scenario, seed) -> one metrics row (dict).
run_many(policy_factory, cells, out_path, processes, threads_per_process, slice_=(i, N))
    runs many episodes at once (spawned processes x threads), appends one JSON line per
    episode to out_path, and skips cells already in out_path (resumable).

CLI (sanity runs): python -m llmdelay.runner --method idm --scenarios dense,brake,aggressive \
    --seeds 0-4 --out results/raw/smoke.jsonl --processes 4 --threads 2 [--slice 0/2]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import queue
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterable

from llmdelay.env import make_env
from llmdelay.metrics import EpisodeMetrics
from llmdelay.snapshot import take_snapshot

# Columns every row has, in this order (policy.episode_info() keys follow).
BASE_COLUMNS = ["method", "scenario", "seed", "k", "collision", "steps_survived", "distance",
                "avg_speed", "min_ttc", "brake_t", "wall_s"]


class _FrameGrabber:
    """Stands in for gymnasium's RecordVideo so highway-env hands us its intermediate frames."""

    def __init__(self, base_env):
        self.base = base_env
        self.frames = []
        self.video_recorder = self

    def capture_frame(self):
        self.frames.append(self.base.render())


def _write_video(frames, path: Path, fps: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from moviepy import ImageSequenceClip  # moviepy >= 2
    except ImportError:  # pragma: no cover
        from moviepy.editor import ImageSequenceClip
    ImageSequenceClip(list(frames), fps=fps).write_videofile(str(path), codec="libx264", logger=None)


def run_episode(policy, scenario: str, seed: int, *, record_video: Path | None = None,
                obs: str | None = None, trace: bool = False, env_lock=None) -> dict:
    """Run one episode and return its metrics row.

    obs: overrides policy.obs_type ("image" for the DQN and hybrids, else "kinematics").
    trace: add a per-step list (t, action, ego lane/x/speed, policy.step_info()) under "trace".
    env_lock: optional lock held around env.reset/env.step (run_many passes one per process,
              because pygame rendering of image obs is not thread-safe).
    """
    t0 = time.time()
    obs_type = obs or getattr(policy, "obs_type", "kinematics")
    env = make_env(scenario, seed, obs=obs_type, render=record_video is not None)
    lock = env_lock or _NullLock()
    with lock:
        o, _ = env.reset()
    base = env.unwrapped
    grabber = None
    if record_video is not None:
        grabber = _FrameGrabber(base)
        base._record_video_wrapper = grabber
        grabber.capture_frame()
    policy.reset(env, seed)
    m = EpisodeMetrics(env)
    steps = []
    duration = int(base.config["duration"])
    for t in range(duration):
        a = int(policy.act(env, o, t))
        with lock:
            o, _, terminated, truncated, _ = env.step(a)
            if grabber is not None:
                grabber.capture_frame()
        m.step(env, a, t + 1)
        if trace:
            s = take_snapshot(env, t + 1)
            step = {"t": t, "action": a, "lane": s.ego.lane, "x": round(s.ego.x, 2),
                    "speed": round(s.ego.speed, 2), "crashed": bool(base.vehicle.crashed)}
            if hasattr(policy, "step_info"):
                step.update(policy.step_info())
            steps.append(step)
        if terminated or truncated:
            break
    row = {
        "method": policy.name,
        "scenario": scenario,
        "seed": int(seed),
        "k": int(getattr(policy, "k", -1)),
        **m.finish(env),
        "brake_t": env.brake_fired_t if env.brake_fired_t is not None else -1,
    }
    row.update(policy.episode_info())
    row["wall_s"] = round(time.time() - t0, 3)
    if trace:
        row["trace"] = steps
    if grabber is not None:
        _write_video(grabber.frames, record_video, fps=int(base.config["simulation_frequency"]))
    env.close()
    return row


class _NullLock:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# ----------------------------------------------------------------------------- run_many

def cell_key(cell: dict) -> str:
    """Stable identity of a cell (used for resuming). Uses cell['key'] if given."""
    if "key" in cell:
        return str(cell["key"])
    return json.dumps({k: cell[k] for k in sorted(cell) if not k.startswith("_")}, sort_keys=True,
                      default=str)


def parse_slice(s: str | None) -> tuple[int, int]:
    if not s:
        return (0, 1)
    i, n = s.split("/")
    i, n = int(i), int(n)
    if not (0 <= i < n):
        raise ValueError(f"bad slice {s!r}")
    return (i, n)


def select_cells(cells: Iterable[dict], slice_: tuple[int, int] = (0, 1)) -> list[dict]:
    """Deterministic split: sort by key, take every N-th starting at i."""
    cells = sorted(cells, key=cell_key)
    i, n = slice_
    return cells[i::n]


def done_keys(out_path: Path) -> set[str]:
    keys: set[str] = set()
    p = Path(out_path)
    if not p.exists():
        return keys
    with open(p) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                keys.add(json.loads(line)["cell_key"])
            except (json.JSONDecodeError, KeyError):
                continue  # a torn last line from a killed job: that cell is re-run
    return keys


def _run_cell(policy_factory, cell: dict, env_lock, trace: bool) -> dict:
    policy = policy_factory(cell)
    row = run_episode(policy, cell["scenario"], int(cell["seed"]), env_lock=env_lock, trace=trace)
    # cell fields the policy didn't report (e.g. model, filter variant) go into the row too
    for k, v in cell.items():
        if not k.startswith("_") and k != "key" and k not in row:
            row[k] = v
    row["cell_key"] = cell_key(cell)
    row["worker_pid"] = os.getpid()
    return row


def _worker(policy_factory, task_q, result_q, threads: int, trace: bool, worker_init):
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    if worker_init is not None:
        worker_init()
    env_lock = threading.Lock()

    def loop():
        # Blocking get + one None sentinel per worker thread. (get_nowait() raises Empty whenever
        # another process holds the queue's read lock, even with cells left, so workers quit early.)
        while True:
            cell = task_q.get()
            if cell is None:
                return
            try:
                result_q.put(("ok", _run_cell(policy_factory, cell, env_lock, trace)))
            except Exception:
                result_q.put(("err", {"cell_key": cell_key(cell), "cell": cell,
                                      "error": traceback.format_exc()}))

    with ThreadPoolExecutor(threads) as ex:
        for _ in range(threads):
            ex.submit(loop)


def run_many(policy_factory: Callable[[dict], object], cells: Iterable[dict], out_path: Path, *,
             processes: int = 4, threads_per_process: int = 1, slice_: tuple[int, int] = (0, 1),
             resume: bool = True, trace: bool = False, progress: bool = True,
             worker_init: Callable[[], None] | None = None) -> Path:
    """Run every cell {scenario, seed, method, k, ...} through policy_factory(cell) -> Policy.

    policy_factory and worker_init must be importable top-level functions (spawn pickles them).
    Rows are appended to out_path (JSONL, one per episode, with 'cell_key'); failures go to
    out_path + '.errors.jsonl' and are retried on the next run. Returns out_path.
    In flight at once = processes x threads_per_process episodes.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    todo = select_cells(cells, slice_)
    if resume:
        done = done_keys(out_path)
        todo = [c for c in todo if cell_key(c) not in done]
    if not todo:
        return out_path
    ctx = mp.get_context("spawn")
    task_q, result_q = ctx.Queue(), ctx.Queue()
    processes = max(1, min(processes, len(todo)))
    threads = max(1, min(threads_per_process, -(-len(todo) // processes)))
    for c in todo:
        task_q.put(c)
    for _ in range(processes * threads):
        task_q.put(None)  # one stop sentinel per worker thread
    procs = [ctx.Process(target=_worker, args=(policy_factory, task_q, result_q, threads, trace,
                                               worker_init), daemon=True) for _ in range(processes)]
    for p in procs:
        p.start()
    bar = None
    if progress:
        from tqdm import tqdm
        bar = tqdm(total=len(todo), desc=out_path.name, smoothing=0.05)
    err_path = out_path.with_name(out_path.name + ".errors.jsonl")
    n_done = 0
    with open(out_path, "a") as f:
        while n_done < len(todo):
            try:
                status, payload = result_q.get(timeout=5)
            except queue.Empty:
                if not any(p.is_alive() for p in procs):
                    break  # workers died (e.g. killed); remaining cells stay todo
                continue
            n_done += 1
            if status == "ok":
                f.write(json.dumps(payload, default=float) + "\n")
                f.flush()
            else:
                with open(err_path, "a") as ef:
                    ef.write(json.dumps(payload, default=str) + "\n")
            if bar is not None:
                bar.update(1)
    if bar is not None:
        bar.close()
    for p in procs:
        p.join(timeout=10)
    if n_done < len(todo):
        import sys
        print(f"WARNING run_many: workers exited with {len(todo) - n_done} of {len(todo)} cells unfinished "
              f"(exit codes {[p.exitcode for p in procs]}); re-run to resume", file=sys.stderr)
    return out_path


def load_rows(path: Path):
    import pandas as pd
    rows = [json.loads(line) for line in open(path) if line.strip()]
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- CLI

def _parse_seeds(s: str) -> list[int]:
    out: list[int] = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main(argv=None):
    from llmdelay.policies.factory import build_policy

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", default="idm", help="comma list: idm, random, dqn, hybrid_*_mock ...")
    ap.add_argument("--scenarios", default="dense,brake,aggressive")
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--k", default="-1", help="comma list of delays (hybrid methods)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--processes", type=int, default=os.cpu_count() // 2)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--slice", default=None, help="i/N")
    ap.add_argument("--csv", default=None, help="also write all rows of --out to this CSV")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="extra cell field, e.g. --set base=idm --set advisor=noisymock --set p_bad=0.3")
    a = ap.parse_args(argv)
    extra = {}
    for kv in a.set:
        key, val = kv.split("=", 1)
        try:
            val = json.loads(val)
        except json.JSONDecodeError:
            pass
        extra[key] = val
    cells = [{"method": m, "scenario": sc, "seed": s, "k": int(k), **extra}
             for m in a.method.split(",") for sc in a.scenarios.split(",")
             for s in _parse_seeds(a.seeds) for k in a.k.split(",")]
    run_many(build_policy, cells, Path(a.out), processes=a.processes, threads_per_process=a.threads,
             slice_=parse_slice(a.slice))
    if a.csv:
        df = load_rows(Path(a.out))
        Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
        df.drop(columns=[c for c in ("trace",) if c in df]).to_csv(a.csv, index=False)
        keys = ["method", "scenario"] + (["k"] if df["k"].nunique() > 1 else [])
        print(df.groupby(keys)[["collision", "distance", "avg_speed"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
