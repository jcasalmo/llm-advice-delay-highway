"""Run an experiment grid (session C). Resumable, sliceable, >= 96 episodes in flight.

  python scripts/run_grid.py --config configs/grid_main.yaml --slice 0/1 --llm qwen38-27b \
      --out results/raw/grid_main/qwen38-27b_0of1.jsonl [--select e1_llm_only] [--limit N]

Config: `blocks`, each {name, methods, scenarios, ks, seeds ("a-b" or list), llm (key or list),
extra (dict copied into every cell)}, plus defaults `processes`, `threads`, `trace`.
- `--llm KEY` keeps the cells whose `llm` is KEY (cells without an LLM, e.g. dqn, only when
  --llm is omitted or "none"). `--force-llm KEY` instead rewrites every LLM cell to KEY (Mac checks).
- Cells run in priority order: block order in the file, then scenario order, then k ascending
  (k = 0 episodes make the most sequential calls, so they start first), then seed.
- Rows are appended to --out (one per episode, `cell_key`); finished cells are skipped on re-run.
- Under Slurm the run stops itself `--margin-min` (default 6) minutes before the walltime, so
  the job ends cleanly; in-flight episodes are simply re-run next time.
- At the end (or at the deadline) the LLM cache WAL is folded into the main sqlite file.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def parse_seeds(s) -> list[int]:
    if isinstance(s, int):
        return [s]
    if isinstance(s, list):
        return [int(x) for x in s]
    out = []
    for part in str(s).split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def as_list(x):
    if x is None:
        return [None]
    return x if isinstance(x, list) else [x]


def knat_for(llm: str) -> int:
    """k_nat of a model from its benchmark JSON (cluster/bench_dilu.py): repo results/bench, else
    ~/llmdelay/results/bench (where cluster jobs write it)."""
    for d in (ROOT / "results" / "bench", Path.home() / "llmdelay" / "results" / "bench"):
        f = d / f"{llm}.json"
        if f.exists():
            return int(json.loads(f.read_text())["k_nat"])
    return None  # not benchmarked (yet): its k_nat cells are skipped


def build_cells(cfg: dict, select=None, force_llm=None) -> list[dict]:
    cells = []
    for bi, b in enumerate(cfg["blocks"]):
        if select and b["name"] not in select:
            continue
        scen_order = {s: i for i, s in enumerate(b["scenarios"])}
        for m, s, k, seed, llm in itertools.product(b["methods"], b["scenarios"], b.get("ks", [-1]),
                                                     parse_seeds(b["seeds"]), as_list(b.get("llm"))):
            if k == "knat":  # the model's own delay (E3); skipped if the model has no benchmark yet
                k = knat_for(force_llm or llm)
                if k is None:
                    continue
            c = {"method": m, "scenario": s, "seed": int(seed), "k": int(k), "block": b["name"]}
            if llm is not None:
                c["llm"] = force_llm or llm
            c.update(b.get("extra", {}))
            body = json.dumps(c, sort_keys=True)
            # sort key = priority; runner.select_cells sorts by cell_key, so this sets the order
            c["key"] = f"{bi:02d}.{scen_order[s]}.{int(k) + 1:02d}.{m}.{int(seed):04d}|{body}"
            cells.append(c)
    # duplicates (same cell in two blocks) run once
    seen, uniq = set(), []
    for c in cells:
        if c["key"].split("|", 1)[1] in seen:
            continue
        seen.add(c["key"].split("|", 1)[1])
        uniq.append(c)
    return uniq


def slurm_seconds_left() -> float | None:
    jid = os.environ.get("SLURM_JOB_ID")
    if not jid:
        return None
    try:
        left = subprocess.run(["squeue", "-h", "-j", jid, "-o", "%L"], capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception:
        return None
    if not left or left in ("UNLIMITED", "NOT_SET"):
        return None
    days = 0
    if "-" in left:
        d, left = left.split("-")
        days = int(d)
    parts = [int(x) for x in left.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, s = parts
    return days * 86400 + h * 3600 + m * 60 + s


def checkpoint_cache():
    try:
        from llmdelay.llm.cache import LLMCache
        c = LLMCache()
        c.checkpoint()
        c.close()
    except Exception as e:  # never fail a run over this
        print(f"run_grid: cache checkpoint failed: {e!r}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--slice", default="0/1")
    ap.add_argument("--llm", default=None, help="keep only cells using this backend ('none' = no-LLM cells)")
    ap.add_argument("--force-llm", default=None, help="rewrite all LLM cells to this backend")
    ap.add_argument("--out", required=True)
    ap.add_argument("--select", default=None, help="comma-separated block names")
    ap.add_argument("--methods", default=None)
    ap.add_argument("--scenarios", default=None)
    ap.add_argument("--ks", default=None)
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--limit", type=int, default=None, help="first N cells (priority order) of this slice")
    ap.add_argument("--processes", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--trace", action="store_true", default=None)
    ap.add_argument("--no-trace", dest="trace", action="store_false")
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--margin-min", type=float, default=6.0)
    ap.add_argument("--cache-only", action="store_true", help="replay from the LLM cache only")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    if a.cache_only:
        os.environ["LLM_CACHE_ONLY"] = "1"
    from llmdelay.policies.factory import build_policy
    from llmdelay.runner import cell_key, done_keys, parse_slice, run_many, select_cells

    cfg = yaml.safe_load(open(a.config))
    select = set(a.select.split(",")) if a.select else None
    cells = build_cells(cfg, select, a.force_llm)
    if a.llm and not a.force_llm:
        want = None if a.llm == "none" else a.llm
        cells = [c for c in cells if c.get("llm") == want]
    if a.methods:
        cells = [c for c in cells if c["method"] in a.methods.split(",")]
    if a.scenarios:
        cells = [c for c in cells if c["scenario"] in a.scenarios.split(",")]
    if a.ks:
        ks = {int(x) for x in a.ks.split(",")}
        cells = [c for c in cells if c["k"] in ks]
    if a.seeds:
        seeds = set(parse_seeds(a.seeds))
        cells = [c for c in cells if c["seed"] in seeds]
    sl = parse_slice(a.slice)
    cells = select_cells(cells, sl)
    if a.limit:
        cells = cells[: a.limit]
    out = Path(a.out)
    done = done_keys(out) if out.exists() else set()
    todo = [c for c in cells if cell_key(c) not in done]
    procs = a.processes or int(cfg.get("processes", 16))
    threads = a.threads or int(cfg.get("threads", 6))
    trace = cfg.get("trace", True) if a.trace is None else a.trace
    print(f"run_grid: {a.config} slice {a.slice} llm={a.llm or a.force_llm}: {len(cells)} cells, "
          f"{len(cells) - len(todo)} done, {len(todo)} to run; {procs}x{threads} in flight; trace={trace}",
          flush=True)
    by = {}
    for c in todo:
        by[(c["block"], c["method"], c["scenario"])] = by.get((c["block"], c["method"], c["scenario"]), 0) + 1
    for k, v in sorted(by.items()):
        print(f"  {k}: {v}", flush=True)
    if a.dry_run or not todo:
        return

    # deadline: stop before the Slurm walltime (or --max-minutes)
    budget = None
    left = slurm_seconds_left()
    if left is not None:
        budget = left - a.margin_min * 60
    if a.max_minutes is not None:
        budget = min(budget or 1e18, a.max_minutes * 60)
    if budget is not None:
        def _stop():
            print(f"run_grid: DEADLINE reached after {budget / 60:.0f} min; stopping (re-run resumes)", flush=True)
            checkpoint_cache()
            os._exit(0)
        tm = threading.Timer(max(budget, 60), _stop)
        tm.daemon = True
        tm.start()
        print(f"run_grid: will stop after {budget / 60:.0f} min", flush=True)

    from llmdelay.llm.cache import LLMCache
    LLMCache().close()  # create the cache file once before the workers race for it
    err_old = Path(str(out) + ".errors.jsonl")
    if err_old.exists():  # failed cells are retried now; keep the old log aside
        err_old.rename(str(err_old) + f".{int(time.time())}")
    t0 = time.time()
    run_many(build_policy, todo, out, processes=procs, threads_per_process=threads,
             slice_=(0, 1), resume=True, trace=trace, progress=False)
    checkpoint_cache()
    n = sum(1 for _ in open(out)) if out.exists() else 0
    err = Path(str(out) + ".errors.jsonl")
    n_err = sum(1 for _ in open(err)) if err.exists() else 0
    print(f"run_grid: finished in {(time.time() - t0) / 60:.1f} min; {n} rows in {out}; {n_err} error lines", flush=True)


if __name__ == "__main__":
    main()
