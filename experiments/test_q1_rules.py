from experiments.common import candidates, classify_target


def row(U, se, outage_reps, R=500):
    return dict(U=U, se=se, outage_reps=outage_reps, R=R)


def test_candidate_rule():
    rows = {"cheap_feasible": row(1e-5, 1e-6, 100), "undetermined": row(9e-5, 1e-5, 5),
            "near_infeasible": row(1.5e-4, 1e-6, 100), "far_infeasible": row(5e-3, 1e-5, 100)}
    keep = candidates(rows, target=0.9999)
    assert keep == {"cheap_feasible", "undetermined", "near_infeasible"}


def test_classify_target_b_uses_position_unavailability():
    summ = {"A_pos": {"2,1": {"mean": 0.96, "se": 0.001}}, "U_hab": {"mean": 0.0, "se": 0.0}, "outage_reps": 0, "R": 500}
    assert classify_target(summ, "b") == "FEASIBLE"
    summ["A_pos"]["2,1"]["mean"] = 0.90
    assert classify_target(summ, "b") == "INFEASIBLE"


def test_warm_converged():
    from experiments.common import warm_converged
    s = lambda m: {"mean": m, "se": 0.01}
    a = {"mean_age_h": {"2,1": s(100.0)}, "mean_stock": {"2,1": s(1.0)}, "A_pos": {"2,1": s(0.9)},
         "renew_q_mean": s(1.0), "repair_q_mean": s(0.3)}
    b = {k: (dict(v) if "mean" in v else {kk: dict(vv) for kk, vv in v.items()}) for k, v in a.items()}
    assert warm_converged(a, b) == []
    b["A_pos"]["2,1"]["mean"] = 0.8
    assert warm_converged(a, b) == ["A_pos[2,1]"]


def test_q1_designs_include_other_part_spare_level():
    from experiments.common import q1_designs
    ds = dict(q1_designs())
    assert len(ds) == 300
    d = ds["s12_o1_p1_r2"]
    assert d["s"]["2,1"] == 1 and d["s"]["3,4"] == 2 and d["s"]["1,1"] == 1 and d["r"] == 2


def test_engine1_target_tolerance():
    from experiments.common import engine1_class
    assert engine1_class(0.9998999999997722, 0.9999) == "FEASIBLE"     # reference design meets 0.9999 with equality
    assert engine1_class(0.99989, 0.9999) == "INFEASIBLE"


def test_batch_slices_cover_all_designs_once():
    from experiments.common import q1_designs, batch_slice
    ds = q1_designs()
    parts = [batch_slice(ds, i, 4) for i in range(1, 5)]
    ids = [d for p in parts for d, _ in p]
    assert sorted(ids) == sorted(d for d, _ in ds) and len(ids) == len(set(ids)) == 300


def test_merge_tables(tmp_path):
    import json
    from experiments.q1 import merge_tables
    for i in (1, 2):
        (tmp_path / f"stage1_table_b{i}of2.json").write_text(json.dumps([{"design_id": f"d{i}"}]))
    rows = merge_tables(tmp_path, "stage1", 2)
    assert [r["design_id"] for r in rows] == ["d1", "d2"]


def test_engine1_row_has_mass_parts():
    from experiments.common import engine1_row
    e = engine1_row({"s": {"2,1": 1}, "p": 1, "r": 1}, 8760)
    for rd in ("printed", "paper"):
        parts = e["mass_parts"][rd]
        assert abs(parts["moon_launched_kg"] + parts["leo_launched_kg"] + parts["cm_log_kg"] - e["mass"][rd]) < 1e-6
