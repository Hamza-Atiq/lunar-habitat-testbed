"""Chunked run_case (session 4 fix for the q2-head out-of-memory kill): running R replications in blocks
must give exactly the same per-replication slim records as one block, because replication i is seeded by
(seed, i) only."""
from experiments import common, manifest, q2


def _run(tmp_path, monkeypatch, chunk, sub):
    monkeypatch.setattr(manifest, "DEFAULT", str(tmp_path / "m.json"))
    return common.run_case("c", q2.design(0, 0), "NEW", 6, 77, tmp_path / sub, stagger_policy="STAG-R",
                           T_list=[1500, 3000], workers=1, chunk=chunk)


def test_chunked_slim_identical_to_unchunked(tmp_path, monkeypatch):
    full = _run(tmp_path, monkeypatch, None, "full")
    part = _run(tmp_path, monkeypatch, 4, "part")
    for T in ("1500", "3000"):
        assert part[T]["slim"] == full[T]["slim"]
        assert len(part[T]["slim"]) == 6
        assert part[T]["summary"] is None and part[T]["chunked"] == 4      # summary needs all full reps
        assert full[T]["summary"] is not None and "chunked" not in full[T]


def test_chunk_not_smaller_than_R_is_unchunked(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch, 6, "same")
    assert out["1500"]["summary"] is not None and "chunked" not in out["1500"]


def test_run_group_passes_chunk(monkeypatch):
    seen = []
    monkeypatch.setattr(q2, "run_case", lambda *a, **k: seen.append(k.get("chunk")) or {})
    monkeypatch.setattr(q2, "warm_W", lambda: 1.0)
    q2.run_group("g", {}, 10, policies=[("SYNC", "all")], warm=True, chunk=4000)
    assert seen == [4000, 4000]
    seen.clear()
    q2.run_group("g", {}, 10, policies=[("SYNC", "all")], warm=True)
    assert seen == [None, None]
