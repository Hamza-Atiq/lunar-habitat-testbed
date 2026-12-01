from engine1.mass import mass_ledger, G_TABLE
from engine1.model import evaluate
from engine1.reference import load_reference

BASE = load_reference("BASELINE")


def test_leo_r1():
    assert abs(mass_ledger(BASE, {}, "printed")["leo_launched_kg"] - 25227) < 1
    assert abs(mass_ledger(BASE, {}, "paper")["leo_launched_kg"] - 24681) < 1


def test_moon_spares():
    d = dict(BASE, s={(2, 1): 2})
    m = mass_ledger(d, {}, "paper")
    assert abs(m["moon_payload_kg"] - 427.8) < 1e-9
    assert abs(m["moon_launched_kg"] - 427.8 * 92.4) < 1e-6


def test_cm_steady_total():
    m = mass_ledger(BASE, evaluate(BASE)["exp_cm"], "paper")
    assert abs(m["cm_log_kg"] - 55936.6) < 0.5


def test_no_launch_factor_on_cm():
    cm = evaluate(BASE)["exp_cm"]
    doubled = {k: {r: 2 * g for r, g in v.items()} for k, v in G_TABLE.items()}
    assert mass_ledger(BASE, cm, "paper", g_table=doubled)["cm_log_kg"] == mass_ledger(BASE, cm, "paper")["cm_log_kg"]
