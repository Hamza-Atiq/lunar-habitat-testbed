"""Runs habitat cases with common random numbers, attaches the mass ledger per replication, saves
per-replication files (for paired comparisons) and records them in the manifest (plan Task 10)."""
import json
import pathlib

from engine1.data import parse_uv
from engine1.mass import mass_ledger
from des.claude.habitat import _tuple_keys
from des.claude.run_habitat import run_cases as _run
from des.claude.stats import summarize
from experiments import manifest

CODE = ["des/claude/habitat.py", "des/claude/shops.py", "des/claude/stats.py", "des/claude/run_habitat.py",
        "engine1/model.py", "engine1/data.py", "engine1/mass.py", "engine1/reference.py", "experiments/runner.py"]
INPUTS = ["engine1/reference_inputs.json"]


def run_cases(cases, workers=None, reps_dir="results/reps", manifest_path=manifest.DEFAULT):
    raw = _run(cases, workers)
    out = {}
    pathlib.Path(reps_dir).mkdir(parents=True, exist_ok=True)
    for c in cases:
        design = _tuple_keys(c.get("design") or {})
        by_T = raw[c["id"]]
        for Tk, reps in by_T.items():
            for r in reps:
                cm = {parse_uv(k): v for k, v in r["n_cm"].items()}
                r["mass"] = {rd: mass_ledger(design, cm, rd) for rd in ("printed", "paper")}
        path = pathlib.Path(reps_dir) / f"{c['id']}.json"
        path.write_text(json.dumps(by_T), encoding="utf-8")
        manifest.record(str(path), c, CODE, INPUTS, [c["seed"]], effective_R=c["R"], manifest_path=manifest_path)
        out[c["id"]] = {Tk: {"summary": summarize(reps, T_h=int(Tk)), "reps_file": str(path)}
                        for Tk, reps in by_T.items()}
    return out


def load_reps(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
