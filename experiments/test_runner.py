import json
from experiments import manifest
from experiments.runner import run_cases, load_reps

CASE = dict(id="t1", design={}, start="NEW", T_h_list=[2000], stagger_policy="SYNC", R=3, seed=42)


def test_crn(tmp_path):
    a = run_cases([CASE], workers=1, reps_dir=str(tmp_path / "a"), manifest_path=str(tmp_path / "m.json"))
    b = run_cases([CASE], workers=1, reps_dir=str(tmp_path / "b"), manifest_path=str(tmp_path / "m.json"))
    assert a["t1"]["2000"]["summary"] == b["t1"]["2000"]["summary"]


def test_manifest_detects_change(tmp_path):
    out = tmp_path / "r.json"; out.write_text("{}")
    code = tmp_path / "c.py"; code.write_text("x=1")
    mp = str(tmp_path / "m.json")
    eid = manifest.record(str(out), {"a": 1}, [str(code)], [], [1], effective_R=3, manifest_path=mp)
    assert manifest.verify(eid, manifest_path=mp)
    out.write_text('{"changed": 1}')
    assert not manifest.verify(eid, manifest_path=mp)
    assert len(json.load(open(mp))[0]["out_sha256"]) == 64


def test_canonical_tuple_keys():
    assert manifest.canonical({(2, 1): 1}) == '{"2,1": 1}'


def test_mass_attached(tmp_path):
    res = run_cases([CASE], workers=1, reps_dir=str(tmp_path), manifest_path=str(tmp_path / "m.json"))
    reps = load_reps(res["t1"]["2000"]["reps_file"])["2000"]
    assert all(r["mass"]["paper"]["total_kg"] > 0 and "printed" in r["mass"] for r in reps)


def test_manifest_lock_serialises_writers(tmp_path):
    import threading
    out = tmp_path / "r.json"; out.write_text("{}")
    mp = str(tmp_path / "m.json")
    ths = [threading.Thread(target=manifest.record, args=(str(out), {"i": i}, [], [], [], 0), kwargs=dict(manifest_path=mp))
           for i in range(20)]
    [t.start() for t in ths]; [t.join() for t in ths]
    assert len(json.load(open(mp))) == 20


def test_manifest_canonical_accepts_numpy_floats():
    """Stage 2 passes np.float64 taus (tau_scaled); numpy 2 reprs them as 'np.float64(x)' (found by the session-5 dry run)."""
    import numpy as np
    from experiments.manifest import canonical
    assert canonical({"tau": {"2,1": np.float64(1540.5613), "x": [np.float64(0.1)]}}) == \
        canonical({"tau": {"2,1": 1540.5613, "x": [0.1]}})
