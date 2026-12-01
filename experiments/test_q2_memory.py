"""Session 4 memory fix: q2-head was killed because run_group kept every case's slim records (about 4.3 GB per
32,000-replication case) for the final table. Cases are now reduced to per-replication metric arrays right
after they run. The golden file was produced by the table code BEFORE the change."""
import json
import pathlib

import numpy as np

from experiments import q2

GOLDEN = json.loads((pathlib.Path(__file__).parent / "fixtures/q2_table_golden.json").read_text())


def test_table_identical_to_pre_change_golden():
    assert q2.table("g", GOLDEN["input"], GOLDEN["design"]) == GOLDEN["table"]


def test_table_from_reduced_cases_identical_to_golden():
    reduced = {name: q2.reduce_case(case, GOLDEN["design"]) for name, case in GOLDEN["input"].items()}
    assert q2.table("g", reduced, GOLDEN["design"]) == GOLDEN["table"]


def test_reduced_case_holds_no_slim_records():
    red = q2.reduce_case(GOLDEN["input"]["SYNC/all"], GOLDEN["design"])
    for T, v in red.items():
        assert "slim" not in v
        assert all(isinstance(a, np.ndarray) and a.dtype == float for a in v["m"].values())


def test_run_group_returns_reduced_cases(monkeypatch):
    case = GOLDEN["input"]["SYNC/all"]
    monkeypatch.setattr(q2, "run_case", lambda *a, **k: case)
    monkeypatch.setattr(q2, "warm_W", lambda: 1.0)
    res = q2.run_group("g", GOLDEN["design"], 7, policies=[("SYNC", "all")], warm=True)
    assert set(res) == {"SYNC/all", "WARM"}
    assert all("slim" not in v for r in res.values() for v in r.values())
