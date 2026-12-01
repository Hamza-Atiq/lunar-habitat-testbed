import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "verify"))
import data as vdata  # verify/data.py
from engine1 import data as e1


def test_table_matches_verify():
    assert e1.TABLE_I == vdata.TABLE_I


def test_policy_counts():
    assert sum(v == "PM" for v in e1.POLICY_LIT.values()) == 11
    assert sum(v == "PM" for v in e1.POLICY_R12.values()) == 12
    assert e1.POLICY_R12[(3, 5)] == "PM" and e1.POLICY_LIT[(3, 5)] == "CM"


def test_pm_parts_order():
    order = list(e1.TABLE_I)
    got = e1.pm_parts(e1.POLICY_R12)
    assert got == [uv for uv in order if uv in got] and len(got) == 12


def test_mtbf_21():
    assert abs(e1.mtbf((2, 1)) - 0.93) < 0.005
    assert abs(e1.mtbf((2, 1), alpha_scale=2.0) - e1.mtbf((2, 1)) / 2) < 1e-12


def test_keys_roundtrip():
    assert e1.uv_key((2, 1)) == "2,1" and e1.parse_uv("2,1") == (2, 1)
