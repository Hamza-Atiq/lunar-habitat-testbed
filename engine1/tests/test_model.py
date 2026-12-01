import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "verify"))
import tier3_availability as v3
from engine1.data import POLICY_LIT, POLICY_R12, TABLE_I, mtbf, pm_parts
from engine1.model import evaluate


def lit(x, **kw):
    d = dict(policy=POLICY_LIT, tau={uv: x * mtbf(uv) for uv in pm_parts(POLICY_LIT)})
    d.update(kw)
    return d


def r12(x=0.5, **kw):
    d = dict(policy=POLICY_R12, tau={uv: x * mtbf(uv) for uv in pm_parts(POLICY_R12)})
    d.update(kw)
    return d


def test_lit_matches_verify():
    for x in (0.2, 0.5, 0.9):
        want = v3.availability((2, 9, 3, 2), {}, x)[0]
        assert abs(evaluate(lit(x))["A_LH"] - want) < 1e-12


def test_policy_used():
    a, b = evaluate(lit(0.5)), evaluate(r12(0.5))
    assert abs((b["lam_p"] - a["lam_p"]) - b["lam_p_uv"][(3, 5)]) < 1e-9
    assert a["lam_p_uv"][(3, 5)] == 0.0


def test_b_scales_rates():
    a, b = evaluate(r12()), evaluate(r12(b=10))
    assert abs(b["lam_p"] / a["lam_p"] - 2) < 1e-12 and abs(b["lam_r"] / a["lam_r"] - 2) < 1e-12


def test_n_used():
    a, b = evaluate(r12()), evaluate(r12(n=(2, 8, 3, 2)))
    assert abs(b["lam_p_uv"][(2, 1)] / a["lam_p_uv"][(2, 1)] - 8 / 9) < 1e-12


def test_k_used():
    assert evaluate(r12(k=(1, 9, 1, 1)))["A_LH"] < evaluate(r12())["A_LH"]


def test_tau_used():
    d = r12(); d2 = r12(); d2["tau"] = dict(d["tau"]); d2["tau"][(2, 1)] *= 0.8
    assert evaluate(d2)["lam_p_uv"][(2, 1)] > evaluate(d)["lam_p_uv"][(2, 1)]


def test_alpha_used():
    assert evaluate(r12(alpha_scale=1.2))["lam_r"] > evaluate(r12())["lam_r"]


def test_component_override():
    a = evaluate(r12())
    b = evaluate(r12(alpha_uv={(2, 3): 2 * TABLE_I[(2, 3)][2]}))
    assert b["lam_r_uv"][(2, 3)] > a["lam_r_uv"][(2, 3)]
    assert all(abs(b["lam_r_uv"][uv] - a["lam_r_uv"][uv]) < 1e-12 for uv in TABLE_I if uv != (2, 3))
    c = evaluate(r12(beta_uv={(2, 1): 1.0}))
    assert c["lam_r_uv"][(2, 1)] != a["lam_r_uv"][(2, 1)]
    assert all(abs(c["lam_r_uv"][uv] - a["lam_r_uv"][uv]) < 1e-12 for uv in TABLE_I if uv != (2, 1))


def test_thr_override():
    a, b = evaluate(r12()), evaluate(r12(t_HR_override=0.0))
    assert all(b["A_part"][uv] > a["A_part"][uv] for uv in TABLE_I)


def test_repair_overload():
    out = evaluate(dict(policy={uv: "CM" for uv in TABLE_I}, tau={}, alpha_scale=5))
    assert out["unstable"] and out["overloaded"] == ["repair"] and out["A_LH"] is None


def test_renewal_overload():
    out = evaluate(r12(0.02))
    assert out["unstable"] and "renewal" in out["overloaded"] and out["A_LH"] is None


def test_missing_s_is_zero():
    assert evaluate(r12(s={}))["A_LH"] == evaluate(r12(s={uv: 0 for uv in TABLE_I}))["A_LH"]


def test_sparse_maps_merge_onto_defaults():
    from engine1.reference import load_reference
    base = evaluate(load_reference("BASELINE"))
    sparse = evaluate({"policy": {(3, 5): "PM"}, "tau": {}})   # merged onto R12 + BASELINE tau
    assert abs(sparse["A_LH"] - base["A_LH"]) < 1e-15
    assert abs(evaluate({})["lam_p"] - base["lam_p"]) < 1e-12
