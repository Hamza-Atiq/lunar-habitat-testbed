import json

import numpy as np
import pytest

from des.codex.habitat import run_habitat


def run(design, T=20, **kwargs):
    return run_habitat(design, "NEW", [T], np.random.default_rng(1), weekly=False,
                       **kwargs)["by_T"][T]


def test_same_time_batch_has_no_outage():
    trace = []
    x = run(dict(parts=["2,1"], n=[1,1,1,1], b=1, s={"2,1":100},
                 t_HR_override=0, policy={"2,1":"CM"}),
            life_override=lambda uv,rng: 5, trace=trace)
    assert x["A_hab"] == [1]
    assert x["hab_outages"] == 0
    assert not any(row[1].startswith("hab_") for row in trace)
    assert x["n_cm"]["2,1"] == 4


def test_stagger_threshold_and_reset():
    design = dict(parts=["2,1"], n=[1,2,1,1], b=1, s={"2,1":100},
                  policy={"2,1":"PM"}, tau={"2,1":10/8760}, t_HR_override=0)
    trace = []
    x = run(design, T=16, stagger_policy="STAG-U", trace=trace,
            life_override=lambda uv,rng: 1000)
    first = [z for z in trace if z[1] == "remove_PM"]
    assert [z[0] for z in first] == [5,10,15]
    assert x["n_first_pm_adv"]["2,1"] == 1


def test_stagu_baseline_counts_original_pm_advances():
    x = run(dict(parts=["2,1"], s={"2,1":100}), T=1541,
            stagger_policy="STAG-U", life_override=lambda uv,rng: 1e9)
    assert x["n_pm"]["2,1"] == 45
    assert x["n_first_pm_adv"]["2,1"] == 44


def test_zero_stock_and_json():
    x = run(dict(parts=["2,1"],n=[1,1,1,1],b=1,s={"2,1":0},
                 policy={"2,1":"CM"}),life_override=lambda uv,rng: 5)
    assert x["demands"]["2,1"] == x["stockouts"]["2,1"] == 1
    json.dumps(x, allow_nan=False)


def test_operating_clock_pauses_with_module_down():
    d = dict(parts=["2,1","2,2"], n=[1,1,1,1], b=1,
             s={"2,1":10,"2,2":10}, policy={"2,1":"PM","2,2":"PM"},
             tau={"2,1":5/8760,"2,2":10/8760}, t_HR_override=5)
    trace = []
    run(d, T=16, aging="operating", trace=trace, life_override=lambda uv,rng: 1000)
    times = [z[0] for z in trace if z[1] == "remove_PM" and z[2] == "2,2"]
    assert times == [15]


def test_invalid_initial_stagger_and_noninteger_horizon():
    with pytest.raises(ValueError):
        run_habitat({},"EQ-AGE",[10],np.random.default_rng(1),stagger_policy="STAG-H")
    with pytest.raises(ValueError):
        run_habitat({},"NEW",[10.5],np.random.default_rng(1))
