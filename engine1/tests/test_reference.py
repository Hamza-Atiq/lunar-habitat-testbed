from engine1.data import POLICY_LIT, pm_parts, uv_key, HOURS
from engine1.model import evaluate
from engine1.reference import load_reference


def test_baseline_tau21():
    d = load_reference("BASELINE")
    assert abs(d["tau"][(2, 1)] * HOURS - 1540.561358) < 1e-4


def test_baseline_rates():
    out = evaluate(load_reference("BASELINE"))
    assert abs(out["lam_p"] - 323.9722006) < 1e-5
    assert abs(out["lam_r"] - 37.6825495) < 1e-5


def test_amax():
    d = load_reference("LIT_AMAX")
    assert list(d["_x"]) == [uv_key(uv) for uv in pm_parts(POLICY_LIT)]
    assert round(evaluate(d)["A_LH"], 7) == 0.9999719


def test_labels():
    for name in ("BASELINE", "LIT_AMAX"):
        assert {"tau", "b", "policy"} <= set(load_reference(name)["_labels"])
