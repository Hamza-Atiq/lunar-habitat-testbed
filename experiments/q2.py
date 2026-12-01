"""Q2: synchronized vs staggered first PM across the whole habitat (spec 6.4-6.5, plan Task 12).

PYTHONPATH=. python experiments/q2.py main [R] [headline_R]
Outputs results/q2/<case>.json (+ manifest) and results/q2/q2_table.json with paired differences vs SYNC.
"""
import json
import pathlib
import sys

import numpy as np

from engine1.data import TABLE_I, parse_uv, uv_key
from engine1.mass import mass_ledger
from des.claude.habitat import _tuple_keys
from des.claude.stats import paired_diff
from experiments import manifest
from experiments.common import READINGS, T_LIST, run_case, warm_W

OUT = pathlib.Path("results/q2")
SEED = 5000                         # common random numbers across policies
HEADLINE_CHUNK = 4000               # replications held in memory at once for the headline group
POLICIES = [("SYNC", "all"), ("STAG-U", "all"), ("STAG-U", "iso"), ("STAG-H", "all"), ("STAG-H", "iso"),
            ("STAG-R", "all"), ("STAG-R", "iso")]


def design(s21, s34, s_other=1, **extra):
    s = {uv_key(uv): s_other for uv in TABLE_I}
    s.update({"2,1": s21, "3,4": s34})
    return dict(s=s, **extra)


def mass_components(design, n_cm, reading):
    """Full ledger for one replication, recomputed from its CM counts (deterministic given the design)."""
    return mass_ledger(_tuple_keys(design), {parse_uv(k): v for k, v in n_cm.items()}, reading)


def metrics(sl):
    """Per-replication scalars used for paired comparisons."""
    tot = lambda d: sum(d.values())
    dem = tot(sl["demands"])
    per_part = {f"{k}_{uv}": sl[k][uv] for k in ("n_pm", "n_cm", "stockouts", "demands") for uv in ("2,1", "3,4")}
    return dict(U_hab=sl["U_hab"], A_pos21=sl["A_pos"]["2,1"], A_pos34=sl["A_pos"]["3,4"], n_pm=tot(sl["n_pm"]),
                n_first_pm_adv=tot(sl["n_first_pm_adv"]), n_cm=tot(sl["n_cm"]), crew_h=sl["crew_h"],
                crew_h_peak7d=sl["crew_h_peak7d"], renew_q_peak=sl["renew_q_peak"], repair_q_peak=sl["repair_q_peak"],
                stockout_frac=tot(sl["stockouts"]) / dem if dem else 0.0, A_hab_worst=sl["A_hab_worst"],
                hab_outage_h=sl["hab_outage_h"], hab_outages=sl["hab_outages"], any_outage=float(sl["any_outage"]),
                **per_part, **{f"mass_{rd}": sl["mass_total"][rd] for rd in READINGS})


def reduce_case(case, design=None):
    """{T: {"m": {metric: float array over replications}, "mass_parts": {reading: means} | None}}.
    Holds about 30 floats per replication instead of the slim records (about 0.13 MB per replication), so a
    group of 32,000-replication cases fits in memory (session 4: q2-head was killed holding all slims)."""
    out = {}
    for T, v in case.items():
        ms = [metrics(x) for x in v["slim"]]
        m = {k: np.asarray([x[k] for x in ms], dtype=float) for k in ms[0]}
        parts = None
        if design is not None:                      # mass components per reading, from each replication's n_cm
            parts = {}
            for rd in READINGS:
                comps = [mass_components(design, x["n_cm"], rd) for x in v["slim"]]
                parts[rd] = {k: float(np.mean([c[k] for c in comps])) for k in comps[0] if k != "reading"}
        out[T] = {"m": m, "mass_parts": parts}
    return out


def run_group(tag, d, R, policies=POLICIES, warm=True, aging="calendar", chunk=None):
    """Runs the group's cases (each saved to its own file) and returns them REDUCED (see reduce_case)."""
    res = {}
    for pol, scope in policies:
        res[f"{pol}/{scope}"] = reduce_case(run_case(f"{tag}__{pol}_{scope}_{aging}", d, "NEW", R, SEED, OUT,
                                                     stagger_policy=pol, stagger_scope=scope, aging=aging,
                                                     chunk=chunk), d)
    if warm:
        res["WARM"] = reduce_case(run_case(f"{tag}__WARM", d, "EQ-AGE", R, SEED + 1, OUT, warmup_h=warm_W(),
                                           aging=aging, chunk=chunk), d)
    return res


def rebuild_group(tag, policies, warm=True, aging="calendar", design=None):
    """Recompute a group's table from its saved case files (no re-simulation), one file in memory at a time."""
    load = lambda name: reduce_case(json.loads((OUT / name).read_text()), design)
    res = {f"{pol}/{scope}": load(f"{tag}__{pol}_{scope}_{aging}.json") for pol, scope in policies}
    if warm:
        res["WARM"] = load(f"{tag}__WARM.json")
    return table(tag, res, design)


def rebuild_all():
    rows, missing = [], []
    for name, d, rk, pols, warm, aging in GROUPS:
        try:
            rows += rebuild_group(name, pols, warm, aging, d)
        except FileNotFoundError:
            missing.append(name)
    return rows, missing


def table(tag, res, design=None):
    """res: {policy: case} where each case is a saved case dict (with "slim") or already reduced."""
    res = {name: (reduce_case(r, design) if "slim" in next(iter(r.values())) else r) for name, r in res.items()}
    rows = []
    for T in map(str, T_LIST):
        base = res["SYNC/all"][T]["m"]
        for name, r in res.items():
            m = r[T]["m"]
            row = dict(group=tag, policy=name, T_h=int(T), R=len(next(iter(m.values()))))
            for k, vals in m.items():
                mu, se = float(np.mean(vals)), float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
                row[k] = dict(mean=mu, se=se, ci95=[mu - 1.96 * se, mu + 1.96 * se])
                bv = base[k]
                if name == "WARM":                              # different start and seed: unpaired difference
                    bmu, bse = float(np.mean(bv)), float(np.std(bv, ddof=1) / np.sqrt(len(bv)))
                    d, dse = mu - bmu, float(np.hypot(se, bse))
                    row[k + "_vs_SYNC_unpaired"] = dict(mean=d, se=dse, ci95=[d - 1.96 * dse, d + 1.96 * dse])
                elif name != "SYNC/all":
                    row[k + "_vs_SYNC"] = paired_diff(vals, bv)
            if design is not None and r[T]["mass_parts"] is not None:
                for rd in READINGS:
                    row[f"mass_parts_{rd}"] = r[T]["mass_parts"][rd]
            rows.append(row)
    return rows


SENS = [("SYNC", "all"), ("STAG-U", "all")]
# (name, design, R key, policies, warm, aging)
GROUPS = ([(f"s{a}{b}_o1", design(a, b), "R", POLICIES, True, "calendar") for a in range(3) for b in range(3)]
          + [("HEADLINE_s00_o1", design(0, 0), "HR", POLICIES, True, "calendar"),
             ("SENS_k_ARM_n-1", design(0, 0, k=[1, 8, 1, 1]), "R", SENS, False, "calendar"),
             ("SENS_operating_age", design(0, 0), "R", SENS, False, "operating"),
             ("SENS_s_other0", design(0, 0, s_other=0), "R", SENS, False, "calendar")])


if __name__ == "__main__" and sys.argv[1] == "rebuild":      # python q2.py rebuild
    rows, missing = rebuild_all()
    path = OUT / "q2_table.json"
    path.write_text(json.dumps(rows, indent=0), encoding="utf-8")
    (OUT / "q2_table_status.json").write_text(json.dumps({"complete": not missing, "missing_groups": missing}))
    manifest.record(str(path), {"table": "q2", "rebuild": True, "missing_groups": missing},
                    ["experiments/q2.py", "experiments/common.py"], sorted(str(p) for p in OUT.glob("*__*.json")),
                    [SEED, SEED + 1], effective_R=0)
    print("missing groups:", missing or "none")
elif __name__ == "__main__":
    # python q2.py main [R] [HR] [--groups=i,j,...]   (0-based indices into GROUPS; default all)
    R = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 2000
    HR = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 32000
    sel = next((a.split("=")[1] for a in sys.argv if a.startswith("--groups=")), None)
    idx = [int(x) for x in sel.split(",")] if sel else list(range(len(GROUPS)))
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in idx:
        name, d, rk, pols, warm, aging = GROUPS[i]
        # the R=32000 headline runs in blocks of HEADLINE_CHUNK (q2-head was killed for memory in session 3)
        rows += table(name, run_group(name, d, R if rk == "R" else HR, pols, warm=warm, aging=aging,
                                      chunk=None if rk == "R" else HEADLINE_CHUNK), d)
    tag = "" if sel is None else "_g" + "-".join(map(str, idx))
    path = OUT / f"q2_table{tag}.json"
    path.write_text(json.dumps(rows, indent=0), encoding="utf-8")
    manifest.record(str(path), {"table": "q2", "R": R, "headline_R": HR, "groups": idx},
                    ["experiments/q2.py", "experiments/common.py"], [], [SEED, SEED + 1], effective_R=R)
