"""Render episodes to MP4 + GIF by replaying them from the LLM cache (no server, no cost).

  python scripts/record_video.py --f6                       # the F6 pair (results/summary/f6_case.json)
  python scripts/record_video.py --method hybrid_filtered --scenario brake --k 4 --seed 3 --llm qwen38-27b

Replays with LLM_CACHE_ONLY=1 against llm_cache/cache.sqlite (merge the cluster caches first:
scripts/analyze.py does not; use `python scripts/record_video.py --merge-caches`). Because the
simulator is deterministic and every LLM reply comes from the cache, the replay is the same
episode that produced the row. Output: figures/video/<method>_<scenario>_k<k>_s<seed>.{mp4,gif}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "figures" / "video"
HYBRID_EXTRA = {"base": "dqn", "advisor": "dilu", "filter": "full"}


def merge_caches():
    from llmdelay.llm.cache import merge_caches as merge
    srcs = sorted((ROOT / "llm_cache" / "gl").glob("*.sqlite"))
    n = merge(ROOT / "llm_cache" / "cache.sqlite", srcs)
    print(f"merged {len(srcs)} cluster caches into llm_cache/cache.sqlite (+{n} replies)")


def record(method: str, scenario: str, k: int, seed: int, llm: str | None, gif_fps: int = 10) -> Path:
    os.environ["LLM_CACHE_ONLY"] = "1"
    from llmdelay.policies.factory import build_policy
    from llmdelay.runner import run_episode
    cell = {"method": method, "scenario": scenario, "seed": seed, "k": k}
    if llm and method != "dqn":
        cell["llm"] = llm
    if method.startswith("hybrid"):
        cell.update(HYBRID_EXTRA)
    pol = build_policy(cell)
    OUT.mkdir(parents=True, exist_ok=True)
    stem = f"{method}_{scenario}_k{k}_s{seed}"
    mp4 = OUT / f"{stem}.mp4"
    row = run_episode(pol, scenario, seed, record_video=mp4)
    from moviepy import VideoFileClip
    clip = VideoFileClip(str(mp4))
    clip.resized(width=480).write_gif(str(OUT / f"{stem}.gif"), fps=gif_fps, logger=None)
    clip.close()
    print(f"{stem}: collision={row['collision']} steps={row['steps_survived']} -> {mp4} (+ .gif)")
    return mp4


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--f6", action="store_true")
    ap.add_argument("--merge-caches", action="store_true")
    ap.add_argument("--method")
    ap.add_argument("--scenario")
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--llm", default="qwen38-27b")
    a = ap.parse_args(argv)
    if a.merge_caches:
        merge_caches()
    if a.f6:
        case = json.loads((ROOT / "results" / "summary" / "f6_case.json").read_text())
        for m in ("hybrid_unfiltered", "hybrid_filtered"):
            record(m, case["scenario"], case["k"], case["seed"], case.get("llm"))
    elif a.method:
        record(a.method, a.scenario, a.k, a.seed, a.llm)


if __name__ == "__main__":
    main()
