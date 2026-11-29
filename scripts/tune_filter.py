"""Tune the staleness filter thresholds on the TUNING seeds 100-109 (never on eval seeds 0-29).

Grid: A_max in {1,2,3,4} x TTC_min in {1.5,2,3} (gap_min fixed), filtered hybrid only,
over scenarios x delays. Picks the best by collision rate, then by distance.

  # now, with the mock advisor and the IDM stand-in base:
  python scripts/tune_filter.py --base idm --advisor noisymock --set p_bad=0.3 --tag mock
  # session C, with the real advisor and the DQN on Great Lakes:
  python scripts/tune_filter.py --base dqn --advisor dilu --set llm=qwen38-27b --k 1,2,4,8 \
      --processes 16 --threads 6 --tag qwen38 [--write-config]

Writes results/raw/tune_filter_<tag>.jsonl (resumable) and results/summary/tune_filter_<tag>.csv.
--write-config stores the winning A_max / TTC_min in configs/filter.yaml.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TUNING_SEEDS = list(range(100, 110))


def main(argv=None):
    from llmdelay.policies.factory import build_policy
    from llmdelay.runner import load_rows, parse_slice, run_many

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="dqn")
    ap.add_argument("--advisor", default="mock")
    ap.add_argument("--scenarios", default="dense,brake,aggressive")
    ap.add_argument("--k", default="1,2,4,8")
    ap.add_argument("--A-max", default="1,2,3,4")
    ap.add_argument("--TTC-min", default="1.5,2,3")
    ap.add_argument("--seeds", default="100-109")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--tag", default="mock")
    ap.add_argument("--processes", type=int, default=6)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--slice", default=None)
    ap.add_argument("--include-unfiltered", action="store_true", help="also run the unfiltered hybrid as a reference")
    ap.add_argument("--write-config", action="store_true")
    a = ap.parse_args(argv)

    lo, hi = (int(x) for x in a.seeds.split("-"))
    seeds = list(range(lo, hi + 1))
    if set(seeds) & set(range(30)):
        sys.exit("refusing to tune on evaluation seeds 0-29")
    extra = {}
    for kv in a.set:
        key, val = kv.split("=", 1)
        try:
            val = json.loads(val)
        except json.JSONDecodeError:
            pass
        extra[key] = val
    common = {"base": a.base, "advisor": a.advisor, **extra}
    grid = [(int(am), float(tm)) for am in a.A_max.split(",") for tm in a.TTC_min.split(",")]
    cells = []
    for sc in a.scenarios.split(","):
        for k in (int(x) for x in a.k.split(",")):
            for s in seeds:
                for am, tm in grid:
                    cells.append({"method": "hybrid_filtered", "scenario": sc, "seed": s, "k": k,
                                  "A_max": am, "TTC_min": tm, **common})
                if a.include_unfiltered:
                    cells.append({"method": "hybrid_unfiltered", "scenario": sc, "seed": s, "k": k, **common})
    out = ROOT / "results" / "raw" / f"tune_filter_{a.tag}.jsonl"
    run_many(build_policy, cells, out, processes=a.processes, threads_per_process=a.threads,
             slice_=parse_slice(a.slice))

    df = load_rows(out)
    filt = df[df["method"] == "hybrid_filtered"]
    summ = (filt.groupby(["A_max", "TTC_min"])
            .agg(collision=("collision", "mean"), distance=("distance", "mean"),
                 avg_speed=("avg_speed", "mean"), applied=("advice_applied", "mean"), n=("seed", "size"))
            .reset_index().sort_values(["collision", "distance"], ascending=[True, False]))
    by_k = (filt.groupby(["A_max", "TTC_min", "k"])["collision"].mean().unstack("k").add_prefix("coll_k"))
    summ = summ.merge(by_k.reset_index(), on=["A_max", "TTC_min"])
    dest = ROOT / "results" / "summary" / f"tune_filter_{a.tag}.csv"
    summ.to_csv(dest, index=False)
    print(summ.round(3).to_string(index=False))
    if a.include_unfiltered:
        ref = df[df["method"] == "hybrid_unfiltered"].groupby("k")[["collision", "distance"]].mean()
        print("\nunfiltered reference:\n", ref.round(3).to_string())
    best = summ.iloc[0]
    print(f"\nbest: A_max={int(best.A_max)} TTC_min={best.TTC_min} "
          f"(collision {best.collision:.3f}, distance {best.distance:.1f}); wrote {dest}")
    if a.write_config:
        cfg_path = ROOT / "configs" / "filter.yaml"
        txt = cfg_path.read_text()
        txt = re.sub(r"^A_max: *[0-9.]+", f"A_max: {int(best.A_max)}", txt, count=1, flags=re.M)
        txt = re.sub(r"^TTC_min: *[0-9.]+", f"TTC_min: {float(best.TTC_min)}", txt, count=1, flags=re.M)
        cfg_path.write_text(txt)
        print(f"updated {cfg_path}")


if __name__ == "__main__":
    main()
