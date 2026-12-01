import copy
import numpy as np
from des.compare_habitat import compare_case
from des.claude.habitat import run_habitat


def _reps(seed0, n=30):
    return [run_habitat({}, "NEW", [2000], np.random.default_rng([seed0, i]), weekly=False)["by_T"][2000] for i in range(n)]


def test_identical_outputs_pass():
    r = _reps(1)
    rows, _ = compare_case(r, copy.deepcopy(r))
    assert all(x[1] == "PASS" for x in rows)


def test_shifted_mean_fails():
    r = _reps(1)
    r2 = copy.deepcopy(r)
    sd = np.std([x["A_pos"]["2,1"] for x in r], ddof=1) / np.sqrt(len(r))
    for x in r2:
        x["A_pos"]["2,1"] += 10 * max(sd, 1e-6) * np.sqrt(2)
    rows, _ = compare_case(r, r2)
    assert any(n == "A_pos.2,1" and s == "FAIL" for n, s, _ in rows)
