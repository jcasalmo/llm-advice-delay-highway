"""Small grid runner for LLM validation and cluster smoke tests (session B).

Session C's scripts/run_grid.py is the real experiment driver; this one exists so the LLM
path can be validated before it does, with the same CLI shape run_grid.sbatch uses:

  python -m llmdelay.llm.minigrid --config cluster/grid_smoke.yaml --slice 0/1 --llm qwen38-27b --out results/raw/x.jsonl
  python -m llmdelay.llm.minigrid --methods llm_only --scenarios dense --seeds 100-102 --ks 0 --llm gpt41-mini --out ...

Config yaml keys: methods, scenarios, seeds (list or "a-b"), ks, processes, threads, trace.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import yaml


def _seeds(s) -> list[int]:
    if isinstance(s, list):
        return [int(x) for x in s]
    out = []
    for part in str(s).split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _csv(s) -> list[str]:
    return s if isinstance(s, list) else [x for x in str(s).split(",") if x]


def worker_init():
    import llmdelay.policies.llm_only  # noqa: F401  registers llm_only in the factory


def factory(cell: dict):
    from llmdelay.policies.factory import build_policy
    worker_init()
    return build_policy(cell)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--slice", default="0/1")
    ap.add_argument("--llm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", default="llm_only")
    ap.add_argument("--scenarios", default="dense")
    ap.add_argument("--seeds", default="100-102")
    ap.add_argument("--ks", default="0")
    ap.add_argument("--processes", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="only the first N cells of this slice")
    ap.add_argument("--trace", action="store_true")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(a.config)) if a.config and Path(a.config).exists() else {}
    methods = _csv(cfg.get("methods", a.methods))
    scenarios = _csv(cfg.get("scenarios", a.scenarios))
    seeds = _seeds(cfg.get("seeds", a.seeds))
    ks = [int(k) for k in _csv(cfg.get("ks", a.ks))]
    processes = a.processes or cfg.get("processes", 4)
    threads = a.threads or cfg.get("threads", 1)
    trace = a.trace or bool(cfg.get("trace", False))

    from llmdelay.llm.cache import LLMCache
    from llmdelay.runner import parse_slice, run_many, select_cells
    LLMCache().close()  # create the cache file (and WAL mode) once, before the workers race for it
    old_err = Path(str(a.out) + ".errors.jsonl")
    if old_err.exists():  # failed cells are retried now; keep the old log aside
        old_err.rename(str(old_err) + f".{int(time.time())}")
    cells = [{"method": m, "scenario": s, "seed": sd, "k": k, "llm": a.llm}
             for m, s, k, sd in itertools.product(methods, scenarios, ks, seeds)]
    sl = parse_slice(a.slice)
    if a.limit:
        cells = select_cells(cells, sl)[: a.limit]
        sl = (0, 1)
    t0 = time.time()
    print(f"minigrid: {len(cells)} cells (before slicing), slice {a.slice}, llm={a.llm}, "
          f"{processes}x{threads} in flight", flush=True)
    out = run_many(factory, cells, Path(a.out), processes=processes, threads_per_process=threads,
                   slice_=sl, trace=trace, worker_init=worker_init, progress=False)
    rows = [json.loads(x) for x in open(out)] if Path(out).exists() else []
    print(f"minigrid: done in {time.time() - t0:.0f} s, {len(rows)} rows in {out}", flush=True)
    err = Path(str(out) + ".errors.jsonl")
    if err.exists():
        print(f"minigrid: ERRORS in {err}:\n" + err.read_text()[-3000:], flush=True)


if __name__ == "__main__":
    main()
