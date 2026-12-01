import math
import numpy as np
import pytest
from engine1.data import POLICY_R12, S_INF, TABLE_I, HOURS, uv_key
from engine1.reference import load_reference
from des.claude.habitat import run_habitat

BASE = load_reference("BASELINE")
TAU21 = BASE["tau"][(2, 1)] * HOURS
NO_FAIL = lambda uv, rng: 1e12
KEYS = {"A_hab", "A_hab_worst", "all_up", "hab_outages", "hab_outage_h", "any_outage", "A_sub", "A_mod",
        "A_pos", "op_frac", "n_cm", "n_pm", "n_first_pm_adv", "demands", "stockouts", "backorders_at_T",
        "censored", "wait_sum_h", "waits_h", "waits_h_uv", "censored_elapsed_h", "renew_q_mean",
        "renew_q_peak", "renew_util", "repair_q_mean", "repair_q_peak", "repair_util", "repair_full_frac",
        "ext_wait_h_mean", "crew_h", "crew_h_peak7d", "scv_trips", "mean_age_h", "mean_stock", "weekly"}


def one(design, T, **kw):
    start = kw.pop("start", "NEW")
    out = run_habitat(design, start, [T], np.random.default_rng(kw.pop("seed", 1)), **kw)
    return out["by_T"][T]


def test_sync_tie_burst():
    tr = []
    w = one(dict(BASE, parts=[(2, 1)], s={(2, 1): 2}), 1600, trace=tr, life_override=NO_FAIL)
    rem = [r for r in tr if r[1] == "remove_PM"]
    assert len(rem) == 45 and all(r[0] == TAU21 for r in rem)
    assert [r[3] for r in rem] == list(range(45))                     # storage order
    bo = [r[3] for r in tr if r[1] == "backorder"]
    assert bo == list(range(2, 45))
    inst = [r[3] for r in tr if r[1] == "install"]
    assert inst[:2] == [0, 1]
    assert all(r[4] is None or r[4] >= 0 for r in tr)
    assert w["stockouts"]["2,1"] == 43


def test_cm_part_never_staggered():
    w = one(BASE, 8760, stagger_policy="STAG-U")
    for uv, pol in POLICY_R12.items():
        if pol == "CM":
            assert w["n_pm"][uv_key(uv)] == 0 and w["n_first_pm_adv"][uv_key(uv)] == 0


def test_stag_u_thresholds():
    tr = []
    one(dict(BASE, parts=[(2, 1)], s={(2, 1): S_INF}), int(TAU21) + 1, trace=tr,
        life_override=NO_FAIL, stagger_policy="STAG-U")
    rem = [r for r in tr if r[1] == "remove_PM"][:45]
    assert np.allclose([r[0] for r in rem], [TAU21 * j / 45 for j in range(1, 46)])
    want = [h * 9 + m for m in range(9) for h in range(5)]          # rank order = (m, h); storage i = h*9+m
    assert [r[3] for r in rem] == want


def test_reset_rule():
    calls = {"n": 0}

    def life(uv, rng):
        calls["n"] += 1
        return 10.0 if calls["n"] == 1 else 1e12

    tr = []
    one(dict(BASE, parts=[(2, 1)], s={(2, 1): 1}), int(TAU21) + 100, trace=tr, life_override=life,
        stagger_policy="STAG-U")
    p0 = [r for r in tr if r[3] == 0 and r[1] in ("install", "remove_PM", "remove_CM")]
    assert p0[0][1] == "remove_CM" and p0[0][0] == 10.0
    assert p0[1][1] == "install" and abs(p0[1][0] - 14.8) < 1e-9
    assert p0[2][1] == "remove_PM" and abs(p0[2][0] - (14.8 + TAU21)) < 1e-6


def test_infinite_stock():
    w = one(dict(BASE, s={uv: S_INF for uv in TABLE_I}), 8760)
    assert all(v == 0 for v in w["stockouts"].values())


def test_iso_scope():
    w = one(BASE, 3 * 8760, stagger_policy="STAG-U", stagger_scope="iso")
    adv = {k for k, v in w["n_first_pm_adv"].items() if v > 0}
    assert adv == {"2,1", "3,4"}


def test_nested_windows():
    a = run_habitat(BASE, "NEW", [4380, 8760], np.random.default_rng(3))["by_T"]
    b = run_habitat(BASE, "NEW", [8760], np.random.default_rng(3))["by_T"]
    assert all(a[4380]["n_pm"][k] <= a[8760]["n_pm"][k] for k in a[8760]["n_pm"])
    assert a[8760] == b[8760]


def test_keys():
    w = one(BASE, 8760)
    assert KEYS <= set(w)


def test_rejects_bad_combinations():
    with pytest.raises(ValueError):
        run_habitat(BASE, "EQ-AGE", [8760], np.random.default_rng(0), stagger_policy="STAG-U")
    with pytest.raises(ValueError):
        run_habitat(BASE, "NEW", [100.5], np.random.default_rng(0))


def test_json_serialisable():
    import json
    for start in ("NEW", "EQ-AGE"):
        w = run_habitat({}, start, [2000], np.random.default_rng([42, 0]))["by_T"][2000]
        json.dumps(w)


def test_regression_identical_to_saved_reference():
    """Speed changes must not change any number: outputs equal those saved before optimisation."""
    import json
    ref = json.load(open("des/claude/regression_ref.json"))
    cases = [('warm', ('EQ-AGE', [8760]), dict(warmup_h=87600.0)), ('new', ('NEW', [4380, 8760]), {}),
             ('stag', ('NEW', [8760]), dict(stagger_policy='STAG-R')), ('op', ('NEW', [8760]), dict(aging='operating'))]
    for name, args, kw in cases:
        got = [run_habitat({'s': {'2,1': 1}}, *args, np.random.default_rng([9, i]), **kw)['by_T'] for i in range(3)]
        assert json.loads(json.dumps(got)) == ref[name], name
