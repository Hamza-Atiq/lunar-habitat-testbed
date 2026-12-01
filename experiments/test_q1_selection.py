"""Codex experiments review r1, blocking points 2-4 and should-fix (Engine 1 corrected winners)."""
from experiments import q1


def row(d, start, cls_a, U, se, nout, mass, R=250, T=8760, warm=None, c=1.0):
    return dict(design_id=d, start=start, T_h=T, R=R, class_a=cls_a, class_b="FEASIBLE", U_a=U, se_a=se,
                nout_a=nout, U_b=0.01, se_b=0.001, nout_b=R, mass={"printed": mass, "paper": mass}, warm=warm or {}, c=c)


def test_stage2_keeps_unconverged_warm_even_if_far_infeasible():
    rows = [row("far", "WARM", "INFEASIBLE", 5e-2, 1e-4, 100, 1.0, warm={"converged": False, "W_h": 700800}),
            row("ok", "WARM", "FEASIBLE", 1e-5, 1e-6, 100, 2.0, warm={"converged": True})]
    keep = q1.stage2_candidates(rows, targets={"a": 0.9999})
    assert ("WARM", "far") in keep and ("WARM", "ok") in keep


def test_stage3_contenders_include_undetermined_near_ties_and_no_winner_case():
    rows = [row("win", "NEW", "FEASIBLE", 1e-5, 1e-6, 100, 100.0),
            row("tie_und", "NEW", "UNDETERMINED", 9e-5, 2e-5, 10, 100.5),
            row("cheaper_und", "NEW", "UNDETERMINED", 9e-5, 2e-5, 10, 90.0),
            row("far", "NEW", "FEASIBLE", 1e-5, 1e-6, 100, 200.0)]
    c = q1.stage3_contenders(rows, targets={"a": 0.9999})
    assert c[("NEW", 8760, "a", "paper")] == {"win", "tie_und", "cheaper_und"}


def test_winners_report_engine1_corrected_convention():
    rows = [dict(design_id="d1", start="ENGINE1", T_h=8760, class_a="FEASIBLE", class_a_corrected="INFEASIBLE",
                 class_b="FEASIBLE", class_b_corrected="FEASIBLE", mass={"printed": 1.0, "paper": 1.0}),
            dict(design_id="d2", start="ENGINE1", T_h=8760, class_a="FEASIBLE", class_a_corrected="FEASIBLE",
                 class_b="FEASIBLE", class_b_corrected="FEASIBLE", mass={"printed": 2.0, "paper": 2.0})]
    w = {(x["start"], x["target"], x["reading"]): x for x in q1.winners(rows, T_list=[8760]) if x["start"].startswith("ENGINE1")}
    assert w[("ENGINE1", "a", "paper")]["winner"] == "d1"
    assert w[("ENGINE1_corrected", "a", "paper")]["winner"] == "d2"


def test_warm_cap_uses_longest_run(monkeypatch):
    calls = []

    def fake_run_case(cid, design, start, R, seed, out_dir, warmup_h=0.0, **kw):
        calls.append(warmup_h)
        return {"8760": {"summary": {"W": warmup_h}}}

    monkeypatch.setattr(q1, "run_case", fake_run_case)
    monkeypatch.setattr(q1, "warm_converged", lambda a, b: ["x"])          # never converges
    monkeypatch.setattr(q1, "warm_W", lambda: 10 * 8760)
    summ, info = q1.run_start("d", {}, "WARM", 10, "tmp")
    assert info["converged"] is False and info["W_h"] == 80 * 8760
    assert summ["8760"]["W"] == 80 * 8760                                   # the longest run is reported


def test_stage3_no_feasible_advances_all_undetermined():
    rows = [row(f"u{i}", "NEW", "UNDETERMINED", 9e-5, 2e-5, 10, 100.0 + i) for i in range(5)]
    c = q1.stage3_contenders(rows, targets={"a": 0.9999})
    assert c[("NEW", 8760, "a", "paper")] == {f"u{i}" for i in range(5)}


def test_winners_list_all_undetermined_when_no_feasible():
    rows = [dict(design_id="u1", start="NEW", T_h=8760, class_a="UNDETERMINED", class_b="INFEASIBLE",
                 mass={"printed": 1.0, "paper": 1.0}, c=1.0)]
    w = [x for x in q1.winners(rows, T_list=[8760]) if x["start"] == "NEW" and x["target"] == "a" and x["reading"] == "paper"][0]
    assert w["winner"] is None and w["unresolved"] == ["u1"]


def test_stage3_needs_resolution_for_target_a_winner():
    r = row("w", "NEW", "FEASIBLE", 1e-5, 1e-6, 100, 1.0)
    r["resolution_ok"] = False
    assert q1.needs_more_reps([r]) == ["w"]
    r["resolution_ok"] = True
    assert q1.needs_more_reps([r]) == []


def test_budget_stops_warm_doubling_when_over_budget(monkeypatch):
    monkeypatch.setattr(q1, "run_case", lambda cid, d, s, R, seed, od, warmup_h=0.0, **k: {"8760": {"summary": {"W": warmup_h}}})
    monkeypatch.setattr(q1, "warm_converged", lambda a, b: ["x"])
    monkeypatch.setattr(q1, "warm_W", lambda: 10 * 8760)
    q1.BUDGET.update(remaining_h=0.0)                       # no budget left for any extra doubling
    summ, info = q1.run_start("d", {}, "WARM", 10, "tmp")
    q1.BUDGET.update(remaining_h=float("inf"))
    assert info["converged"] is False and info["W_h"] == 20 * 8760 and "budget" in info["stopped"]


def test_stage3_fallback_adds_next_cheapest_feasible_when_winner_fails():
    rows2 = [row("cheap", "NEW", "FEASIBLE", 1e-5, 1e-6, 100, 100.0), row("next", "NEW", "FEASIBLE", 1e-5, 1e-6, 100, 150.0),
             row("third", "NEW", "FEASIBLE", 1e-5, 1e-6, 100, 200.0)]
    rows3 = [row("cheap", "NEW", "INFEASIBLE", 2e-4, 1e-6, 100, 100.0, R=8000)]
    add = q1.stage3_fallback(rows2, rows3, targets={"a": 0.9999})
    assert add == {"NEW": {"next"}}


def test_budget_gate_halves_then_stops():
    from experiments.budget import gate
    R, ok = gate(lambda R: R / 100.0, R=4000, floor=1000, limit_h=24)       # 40 h -> 20 h at R=2000
    assert (R, ok) == (2000, True)
    R, ok = gate(lambda R: R / 10.0, R=4000, floor=1000, limit_h=24)        # still 100 h at the floor
    assert (R, ok) == (1000, False)


def test_stage3_reruns_stop_when_budget_exhausted(monkeypatch):
    calls = []

    def fake_rows(ds, R, out_dir, starts):
        calls.append(R)
        return [row(ds[0][0], starts[0], "UNDETERMINED", 9e-5, 2e-5, 10, 1.0, R=R)]   # never resolves

    monkeypatch.setattr(q1, "table_rows", fake_rows)
    q1.BUDGET.update(remaining_h=0.0)
    rows, stopped = q1.run_stage3("NEW", ["d"], 8000, {"d": ({}, 1.0)}, n_batches=1)
    q1.BUDGET.update(remaining_h=float("inf"))
    assert calls == [8000] and stopped and rows[0]["R"] == 8000


def test_stage3_refuses_batching():
    import subprocess, sys, os
    r = subprocess.run([sys.executable, "experiments/q1.py", "stage3", "--batch=1/2"], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH="."))
    assert r.returncode != 0 and "not batched" in (r.stderr + r.stdout)


def test_short_list_keeps_k_lightest_per_start_and_reading():
    from experiments.q1 import short_list, STARTS
    rows = []
    for st in STARTS:
        for i, (mp, mq) in enumerate([(40, 4), (10, 1), (30, 3), (20, 9)]):        # readings disagree on d3
            rows.append(dict(design_id=f"d{i}", start=st, T_h=8760, R=250, U_a=0.0, se_a=0.0, nout_a=0,
                             U_b=0.0, se_b=0.0, nout_b=0, mass={"printed": mp, "paper": mq}))
        rows.append(dict(rows[-1], T_h=4380, design_id="other_T"))                 # other horizons are ignored
    keep = {(st, r["design_id"]) for r in rows for st in STARTS}
    out = short_list(rows, keep, 2)
    for st in STARTS:
        # printed: d1 (10), d3 (20); paper: d1 (1), d2 (3)  -> union d1, d2, d3
        assert {d for s, d in out if s == st} == {"d1", "d2", "d3"}
    assert short_list(rows, set(), 2) == set()                                      # only stage-2 candidates


def test_short_list_snapshot_on_real_stage1_table():
    """Pins the session-5 short Q1 selection (Codex q1_short r1 #4): 40 pairs, NEW 8 / EQ-AGE 16 / WARM 16."""
    import json, pathlib
    import pytest
    from collections import Counter
    from experiments.q1 import short_list, stage2_candidates
    p = pathlib.Path("results/q1/stage1_table.json")
    if not p.exists():
        pytest.skip("stage-1 table not present")
    with open(p) as f:
        rows = [r for r in json.load(f) if r["start"] != "ENGINE1"]
    rows = [dict(r, design_id=r["design_id"] + "_c1.0") for r in rows]
    keep = short_list(rows, stage2_candidates(rows), 8)
    assert Counter(s for s, _ in keep) == {"WARM": 16, "EQ-AGE": 16, "NEW": 8}
    assert keep == short_list(rows, stage2_candidates(rows), 8)                      # deterministic
    import hashlib                                                                   # exact frozen selection (Codex r2 #4)
    assert hashlib.sha256(json.dumps(sorted(map(list, keep))).encode()).hexdigest() == (
        "f71bbc94b9bfffa6c767e9546750fc6b5a6b5a1c34a50fe3ca95824d0c262f95")
