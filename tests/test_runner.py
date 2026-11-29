import json

from llmdelay.metrics import bootstrap_ci, mcnemar, wilson_ci
from llmdelay.policies.factory import build_policy
from llmdelay.policies.idm import IDMPolicy
from llmdelay.runner import BASE_COLUMNS, cell_key, parse_slice, run_episode, run_many, select_cells


def test_run_episode_columns():
    row = run_episode(IDMPolicy(), "brake", 1)
    for c in BASE_COLUMNS:
        assert c in row, c
    assert row["method"] == "idm" and row["k"] == -1 and row["seed"] == 1
    assert 1 <= row["steps_survived"] <= 40
    assert row["distance"] > 0
    json.dumps(row)


def test_run_episode_trace():
    row = run_episode(IDMPolicy(), "dense", 2, trace=True)
    assert len(row["trace"]) == row["steps_survived"]
    assert {"t", "action", "lane", "x", "speed"} <= set(row["trace"][0])


def test_slices_partition_cells():
    cells = [{"method": "idm", "scenario": s, "seed": i, "k": -1} for s in ("dense", "brake") for i in range(7)]
    parts = [select_cells(cells, (i, 3)) for i in range(3)]
    keys = [cell_key(c) for p in parts for c in p]
    assert sorted(keys) == sorted(cell_key(c) for c in cells)
    assert len(set(keys)) == len(keys)
    assert parse_slice("2/4") == (2, 4)


def test_run_many_resumes(tmp_path):
    out = tmp_path / "rows.jsonl"
    cells = [{"method": "idm", "scenario": "dense", "seed": s, "k": -1} for s in range(3)]
    run_many(build_policy, cells[:2], out, processes=2, threads_per_process=1, progress=False)
    assert len(out.read_text().splitlines()) == 2
    run_many(build_policy, cells, out, processes=2, threads_per_process=2, progress=False)
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(rows) == 3 and len({r["cell_key"] for r in rows}) == 3


def test_all_worker_processes_take_cells(tmp_path):
    """Regression: workers used get_nowait() and could quit while cells were left (B, job 66985406)."""
    out = tmp_path / "rows.jsonl"
    cells = [{"method": "idm", "scenario": "dense", "seed": s, "k": -1} for s in range(12)]
    run_many(build_policy, cells, out, processes=4, threads_per_process=1, progress=False)
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(rows) == 12
    assert len({r["worker_pid"] for r in rows}) >= 3


def test_threads_match_serial(tmp_path):
    """Episodes run 2 threads x 1 process give the same rows as serial runs."""
    out = tmp_path / "rows.jsonl"
    cells = [{"method": "idm", "scenario": "aggressive", "seed": s, "k": -1} for s in range(4)]
    run_many(build_policy, cells, out, processes=1, threads_per_process=4, progress=False)
    rows = {r["seed"]: r for r in map(json.loads, out.read_text().splitlines())}
    for s in range(2):
        serial = run_episode(IDMPolicy(), "aggressive", s)
        assert serial["distance"] == rows[s]["distance"]
        assert serial["collision"] == rows[s]["collision"]


def test_stats_helpers():
    p, lo, hi = wilson_ci(3, 30)
    assert lo < p < hi and abs(p - 0.1) < 1e-9
    m, lo, hi = bootstrap_ci([1.0, 2.0, 3.0, 4.0])
    assert lo <= m <= hi
    r = mcnemar([1, 1, 1, 0, 0], [0, 0, 0, 0, 0])
    assert r["n10"] == 3 and r["n01"] == 0 and 0 < r["p"] <= 1
