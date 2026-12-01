from experiments import budget


def test_warm_years_use_warm_rate():
    assert budget.SEC_WARM != budget.SEC_NEW
    assert abs(budget.hours(0, warm_years=1000) - 1000 * budget.SEC_WARM / (budget.CORES * budget.EFF) / 3600) < 1e-12


def test_stage_sizes_scale_with_candidates():
    assert budget.q1_stage2(n_cand=200) > budget.q1_stage2(n_cand=100) > 0
    assert budget.q1_stage1c() > 0


def test_stage3_cost_by_start():
    warm = budget.q1_runs(10, 8000, "WARM")
    new = budget.q1_runs(10, 8000, "NEW")
    assert warm == budget.hours(0, 10 * 8000 * ((budget.W + 3) + (2 * budget.W + 3)))
    assert new == budget.hours(10 * 8000 * 3, 0)
