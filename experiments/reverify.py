"""Re-verify stored result files against the CURRENT code (session 4).

The manifest records the code hashes used for each run. When code changes later (e.g. review fixes to
experiments/common.py), strict manifest.verify() fails even if the outputs would be the same. This tool
re-runs a sample of stored cases with the current code and the SAME params/seeds and compares outputs:
  - structure (keys, list lengths) must match exactly;
  - integers (counts) must match exactly;
  - integers, booleans, None: exact, type included; floats: relative <= REL_TOL, except clock-derived fields
    (hours, time fractions), which may also differ by <= CLOCK_STEPS clock steps (see below).
It writes results/reverify_<tag>.json with the per-case outcome and records it in the manifest with the
current code hashes, so the evidence is itself traceable.

PYTHONPATH=. python experiments/reverify.py <manifest.json> <n_sample> <tag> [workers]
"""
import hashlib
import json
import math
import os
import pathlib
import random
import sys
import tempfile

REL_TOL = 1e-12
# Clock-rounding exception, added after the strict rule failed on s12_o0_p2_r2__WARM_W700800 (80-year warm-up)
# and narrowed after Codex review r1. Event times there live on a clock near C = warmup_h + max(T) = 727,080 h,
# where one double-precision step is ulp(C) = 1.16e-10 h. Across ALL re-runs, the only strict-rule failures were
# hab_outage_h (at most 2 steps) and U_hab (at most 0.4 steps after multiplying by the window T). The exception:
#   - applies ONLY to clock-derived fields: hours (field name ends in "_h" or contains "_h_") and time fractions
#     (field name starts "A_" or "U_", or is "op_frac");
#   - allows at most CLOCK_STEPS * ulp(C) for hours and CLOCK_STEPS * ulp(C) / T for fractions in window T;
#   - is OFF unless the caller passes the case's clock magnitude.
# Every other float must be within REL_TOL; integers, booleans and None must match exactly, type included.
CLOCK_STEPS = 4


def _field(path):
    """('8760', 'U_hab') from '.8760.slim[3].U_hab' or ('8760', 'A_mod') from '.8760.summary.A_mod.2.se'."""
    parts = [p.split("[")[0] for p in path.split(".")]
    return (parts[1] if len(parts) > 1 else None), (parts[3] if len(parts) > 3 else None)


def _clock_allowance(path, clock_h):
    if clock_h is None:
        return 0.0
    T, f = _field(path)
    if f is None or T is None or not T.isdigit():
        return 0.0
    step = math.ulp(clock_h)
    if f.endswith("_h") or "_h_" in f:
        return CLOCK_STEPS * step
    if f.startswith(("A_", "U_")) or f == "op_frac":
        return CLOCK_STEPS * step / int(T)
    return 0.0


def compare(a, b, clock_h=None):
    acc = dict(ok=True, n_values=0, n_float_diff=0, n_clock_exceptions=0, clock_exception_paths=[], max_rel=0.0, problems=[])

    def bad(msg):
        acc["ok"] = False
        if len(acc["problems"]) < 20:
            acc["problems"].append(msg)

    def walk(x, y, path):
        if isinstance(x, dict) and isinstance(y, dict):
            if set(x) != set(y):
                bad(f"keys differ at {path}: {sorted(set(x) ^ set(y))[:5]}")
            for k in set(x) & set(y):
                walk(x[k], y[k], f"{path}.{k}")
        elif isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                bad(f"length differs at {path}: {len(x)} vs {len(y)}")
            for i, (u, v) in enumerate(zip(x, y)):
                walk(u, v, f"{path}[{i}]")
        elif type(x) is not type(y):
            acc["n_values"] += 1
            bad(f"type differs at {path}: {type(x).__name__} {x!r} vs {type(y).__name__} {y!r}")
        elif isinstance(x, float):
            acc["n_values"] += 1
            if x != y:
                acc["n_float_diff"] += 1
                rel = abs(x - y) / max(abs(x), abs(y))
                acc["max_rel"] = max(acc["max_rel"], rel)
                if rel > REL_TOL:
                    if abs(x - y) <= _clock_allowance(path, clock_h):
                        acc["n_clock_exceptions"] += 1
                        if len(acc["clock_exception_paths"]) < 50:
                            acc["clock_exception_paths"].append(f"{path}: {x!r} vs {y!r} (abs {abs(x - y):.2e})")
                    else:
                        bad(f"float differs at {path}: {x} vs {y} (rel {rel:.2e}, abs {abs(x - y):.2e})")
        else:                                                  # int, bool, None, str: exact
            acc["n_values"] += 1
            if x != y:
                bad(f"exact value differs at {path}: {x!r} vs {y!r}")

    walk(a, b, "")
    return acc


def main():
    mp, n, tag = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    entries = [e for e in json.load(open(mp)) if "case_id" in e["params"]]
    rng = random.Random(7)
    by_kind = {}
    for e in entries:                                    # stratify: NEW / EQ-AGE / WARM W / WARM 2W
        by_kind.setdefault((e["params"]["start"], float(e["params"]["warmup_h"])), []).append(e)
    pick = [rng.choice(by_kind[k]) for k in sorted(by_kind)]
    rest = [e for e in entries if e not in pick]
    pick += rng.sample(rest, max(0, n - len(pick)))
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="reverify_"))
    os.environ["TESTBED_MANIFEST"] = str(tmp / "scratch_manifest.json")   # re-runs never touch the real manifest
    from experiments import manifest
    from experiments.common import run_case
    from experiments.runner import CODE, INPUTS
    rows = []
    for e in pick:
        p = e["params"]
        run_case(p["case_id"], p["design"], p["start"], p["R"], p["seed"], tmp, warmup_h=p["warmup_h"],
                 stagger_policy=p["stagger_policy"], stagger_scope=p["stagger_scope"], aging=p["aging"],
                 T_list=p["T_list"], workers=workers)
        clock_h = float(p["warmup_h"]) + max(p["T_list"])
        r = compare(json.load(open(e["out"])), json.load(open(tmp / f"{p['case_id']}.json")), clock_h=clock_h)
        r["clock_h"] = clock_h
        r.update(entry=e["id"], case_id=p["case_id"], stored_out=e["out"], stored_out_intact=manifest.sha(e["out"]) == e["out_sha256"])
        r["ok"] = r["ok"] and r["stored_out_intact"]
        rows.append(r)
        print(e["id"], p["case_id"], "OK" if r["ok"] else "FAIL", f"float diffs {r['n_float_diff']}/{r['n_values']}",
              f"max rel {r['max_rel']:.1e}", r["problems"][:2], flush=True)
    out = pathlib.Path(f"results/reverify_{tag}.json")
    rule = dict(rel_tol=REL_TOL, clock_steps=CLOCK_STEPS, clock_fields="*_h, *_h_*, A_*, U_*, op_frac",
                fraction_allowance="clock_steps*ulp(clock_h)/T", types="exact for int/bool/None/str",
                reverify_py_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest())
    out.write_text(json.dumps(dict(manifest=mp, rule=rule, sampling="one per (start, warmup_h) stratum, then random to n",
                                   n_cases=len(rows), all_ok=all(r["ok"] for r in rows), cases=rows), indent=1))
    manifest.record(str(out), {"reverify": mp, "n": n, "entries": [r["entry"] for r in rows]},
                    CODE + ["experiments/common.py", "experiments/reverify.py"], INPUTS + [mp], [7],
                    effective_R=0, manifest_path="results/manifest.json")
    print("ALL OK" if all(r["ok"] for r in rows) else "SOME FAILED", "->", out)


if __name__ == "__main__":
    main()
