import math

from experiments.reverify import compare

C = 700800 + 26280                      # clock magnitude of the 80-year warm-up case (h)
ULP = math.ulp(C)                       # about 1.16e-10 h


def _case(field, val, T="8760"):
    return {T: {"slim": [{field: val}], "summary": {}}}


def test_identical_and_noise_pass():
    a = {"8760": {"slim": [{"n_cm": {"2,1": 3}, "U": 0.25}], "summary": {"A": {"mean": 0.5}}}}
    b = {"8760": {"slim": [{"n_cm": {"2,1": 3}, "U": 0.25 * (1 + 3e-15)}], "summary": {"A": {"mean": 0.5}}}}
    r = compare(a, b)
    assert r["ok"] and r["n_float_diff"] == 1 and r["max_rel"] < 1e-14


def test_hour_field_within_clock_steps_passes_only_with_clock():
    x = 63.829089880688116
    two_steps = _case("hab_outage_h", x + 2 * ULP)
    assert not compare(_case("hab_outage_h", x), two_steps)["ok"]                 # strict rule (no clock)
    r = compare(_case("hab_outage_h", x), two_steps, clock_h=C)
    assert r["ok"] and r["n_clock_exceptions"] == 1 and r["clock_exception_paths"][0].startswith(".8760.slim[0].hab_outage_h")
    assert not compare(_case("hab_outage_h", x), _case("hab_outage_h", x + 100 * ULP), clock_h=C)["ok"]


def test_fraction_field_scaled_by_window():
    u = 0.0014572851570934242
    assert compare(_case("U_hab", u), _case("U_hab", u + 2 * ULP / 8760), clock_h=C)["ok"]
    assert not compare(_case("U_hab", u), _case("U_hab", u + 100 * ULP / 8760), clock_h=C)["ok"]


def test_clock_exception_does_not_apply_to_other_floats():
    m = 0.0012345678                                     # small, so 2 clock steps exceed REL_TOL
    assert not compare(_case("mass_kg", m), _case("mass_kg", m + 2 * ULP), clock_h=C)["ok"]
    assert compare(_case("crew_h", m), _case("crew_h", m + 2 * ULP), clock_h=C)["ok"]


def test_integer_count_change_fails():
    a = {"8760": {"slim": [{"n_cm": {"2,1": 3}}], "summary": {}}}
    b = {"8760": {"slim": [{"n_cm": {"2,1": 4}}], "summary": {}}}
    assert not compare(a, b)["ok"]


def test_type_changes_fail():
    assert not compare(_case("n", 3), _case("n", 3.0))["ok"]          # int -> float
    assert not compare(_case("n", True), _case("n", 1))["ok"]         # bool -> int
    assert not compare(_case("n", None), _case("n", 0))["ok"]


def test_structure_or_large_float_change_fails():
    a = {"8760": {"slim": [{"U": 0.25}], "summary": {}}}
    assert not compare(a, {"8760": {"slim": [{"U": 0.2500001}], "summary": {}}})["ok"]
    assert not compare(a, {"8760": {"slim": [{"U": 0.25, "extra": 1}], "summary": {}}})["ok"]
    assert not compare(a, {"8760": {"slim": [], "summary": {}}})["ok"]
