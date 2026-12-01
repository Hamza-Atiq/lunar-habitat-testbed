import math
import numpy as np
from engine1.reference import load_reference
from engine1.data import HOURS
from des.claude.habitat import run_habitat
from des.claude.stats import summarize, classify, paired_diff, boot_ci_diff

BASE = load_reference("BASELINE")


def test_classify():
    assert classify(5e-5, 1e-6, 2000, 100, 0.9999) == "FEASIBLE"
    assert classify(5e-5, 1e-6, 2000, 10, 0.9999) == "UNDETERMINED"
    assert classify(2e-4, 1e-6, 2000, 100, 0.9999) == "INFEASIBLE"


def test_partial_week():
    tr = []
    w = run_habitat(dict(BASE, alpha_scale=50), "NEW", [4380], np.random.default_rng(2), trace=tr)["by_T"][4380]
    wk = w["weekly"]
    assert len(wk["bin_h"]) == 27 and wk["bin_h"][-1] == 12
    # oracle from hab_down / hab_up trace rows over [4368, 4380]
    up = [True] * 5
    lo, hi, area, t_last = 4368.0, 4380.0, 0.0, 0.0
    rows = sorted([r for r in tr if r[1] in ("hab_down", "hab_up")], key=lambda r: r[0])
    for t, kind, _, _, _, h in rows + [(hi, "end", None, None, None, None)]:
        a, b = max(t_last, lo), min(t, hi)
        if b > a:
            area += (b - a) * sum(up) / 5
        if kind == "end":
            break
        t_last = t
        up[h] = kind == "hab_up"
    assert abs(wk["A_hab_mean"][-1] - area / 12) < 1e-9


def test_short_mission_no_pm():
    w = run_habitat(BASE, "NEW", [4380], np.random.default_rng(4))["by_T"][4380]
    for uv, t in BASE["tau"].items():
        if t * HOURS > 4380:
            assert w["n_pm"][f"{uv[0]},{uv[1]}"] == 0


def test_wait_p95():
    reps = [dict(waits_h=list(range(1, 101)), x=1.0), dict(waits_h=list(range(101, 201)), x=3.0)]
    s = summarize(reps)
    assert s["wait_p95"] == np.percentile(range(1, 201), 95)
    assert s["x"]["mean"] == 2.0


def test_paired_and_boot():
    a, b = [1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 2.0, 3.0]
    pd = paired_diff(a, b)
    assert pd["mean"] == 1.0 and pd["se"] == 0.0
    lo, hi = boot_ci_diff(a, b, stat="mean")
    assert lo <= 1.0 <= hi


def test_nested_mass_dict():
    reps = [dict(mass={"paper": {"total_kg": 1.0, "reading": "paper"}}),
            dict(mass={"paper": {"total_kg": 3.0, "reading": "paper"}})]
    assert summarize(reps)["mass"]["paper"]["total_kg"]["mean"] == 2.0
