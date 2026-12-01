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


def test_missing_metric_fails():
    r = _reps(1, n=10)
    r2 = copy.deepcopy(r)
    for x in r2:
        del x["A_pos"]["2,1"]
    rows, _ = compare_case(r, r2)
    assert any(n == "A_pos.2,1" and s == "FAIL" for n, s, _ in rows)


def test_missing_case_fails(tmp_path):
    import json
    from des.compare_habitat import main
    r = _reps(1, n=10)
    a = {"C1": {"2000": r}, "C2": {"2000": r}}
    b = {"C1": {"2000": copy.deepcopy(r)}}
    pa, pb = tmp_path / "a.json", tmp_path / "b.json"
    pa.write_text(json.dumps(a)); pb.write_text(json.dumps(b))
    assert main(str(pa), str(pb)) is False
    assert main(str(pa), str(pa)) is True


def test_metric_missing_in_some_replications_fails_not_crashes():
    r = _reps(1, n=4)
    r2 = copy.deepcopy(r)
    del r2[1]["A_pos"]["2,1"]
    rows, _ = compare_case(r, r2)
    assert any(n == "A_pos.2,1" and s == "FAIL" for n, s, _ in rows)


def test_empty_replications_fail():
    rows, _ = compare_case([], _reps(1, n=2))
    assert rows and all(s == "FAIL" for _, s, _ in rows)


def test_required_case_missing_from_both_fails(tmp_path):
    import json
    from des.compare_habitat import main
    r = _reps(1, n=10)
    out = {"C1": {"2000": r}}
    spec = [{"id": "C1", "T_h_list": [2000]}, {"id": "C2", "T_h_list": [2000]}]
    pa, ps = tmp_path / "a.json", tmp_path / "spec.json"
    pa.write_text(json.dumps(out)); ps.write_text(json.dumps(spec))
    assert main(str(pa), str(pa), str(ps)) is False
    spec_ok = tmp_path / "ok.json"; spec_ok.write_text(json.dumps(spec[:1]))
    assert main(str(pa), str(pa), str(spec_ok)) is True


def test_required_metric_missing_from_both_fails():
    r = _reps(1, n=6)
    a, b = copy.deepcopy(r), copy.deepcopy(r)
    for x in a + b:
        del x["A_pos"]["2,1"]
    rows, _ = compare_case(a, b, required={"A_pos.2,1"})
    assert any(n == "A_pos.2,1" and s == "FAIL" for n, s, _ in rows)
    rows, _ = compare_case(a, b, required=set())
    assert not any(n == "A_pos.2,1" for n, s, _ in rows)
