"""Shared helpers for the Q1/Q2 experiments (plan Task 12): grids, slim per-replication records,
feasibility classification, candidate rule, and manifest-backed saving."""
import json
import math
import pathlib

from engine1.data import HOURS, TABLE_I, parse_uv, uv_key
from engine1.mass import mass_ledger
from engine1.model import evaluate
from engine1.reference import load_reference
from des.claude.habitat import _tuple_keys
from des.claude.run_habitat import replicate
from des.claude.stats import summarize, classify
from experiments import manifest
from experiments.runner import CODE, INPUTS

YEAR = 8760
T_LIST = [4380, 8760, 13140, 26280]          # 0.5, 1, 1.5, 3 y (nested windows)
TARGETS = {"a": 0.9999, "b": 0.95}           # (a) habitat A_LH; (b) position A of part (2,1)
READINGS = ("printed", "paper")
W_FILE = "des/claude/warm_W.json"
SLIM_SCALARS = ("A_hab_worst", "any_outage", "hab_outages", "hab_outage_h", "crew_h", "crew_h_peak7d",
                "renew_q_peak", "repair_q_peak", "scv_trips")
SLIM_DICTS = ("A_pos", "n_cm", "n_pm", "n_first_pm_adv", "stockouts", "demands")


def warm_W():
    return json.load(open(W_FILE))["W_h"]


def q1_designs():
    """s(2,1), s(3,4) in 0..4; s_other (every other part) in {0,1,2}; p, r in {1,2}  (ledger ruling, Task 12)."""
    out = []
    for s21 in range(5):
        for s34 in range(5):
            for so in (0, 1, 2):
                for p in (1, 2):
                    for r in (1, 2):
                        s = {uv_key(uv): so for uv in TABLE_I}
                        s.update({"2,1": s21, "3,4": s34})
                        out.append((f"s{s21}{s34}_o{so}_p{p}_r{r}", {"s": s, "p": p, "r": r}))
    return out


def batch_slice(items, i, n):
    """Batch i of n (1-based): contiguous, near-equal slices that together cover every item once."""
    k = len(items)
    return items[(i - 1) * k // n: i * k // n]


def engine1_class(A, target, rel_tol=1e-9):
    """Engine 1 is deterministic; the reference design meets 0.9999 with equality, so allow float round-off."""
    if A is None:
        return None
    return "FEASIBLE" if A >= target * (1 - rel_tol) else "INFEASIBLE"


def tau_scaled(design, c, parts=None):
    """Multiply the BASELINE tau of every PM part (or only `parts`) by c."""
    base = load_reference("BASELINE")["tau"]
    tau = {uv_key(uv): t * (c if (parts is None or uv in parts) else 1.0) for uv, t in base.items()}
    return dict(design, tau=tau)


def slim(rep):
    s = {k: rep[k] for k in SLIM_SCALARS}
    s.update({k: rep[k] for k in SLIM_DICTS})
    s["U_hab"] = 1 - sum(rep["A_hab"]) / len(rep["A_hab"])
    s["mass_total"] = {rd: rep["mass"][rd]["total_kg"] for rd in READINGS}
    return s


def attach_mass(design, reps):
    d = _tuple_keys(design)
    for r in reps:
        cm = {parse_uv(k): v for k, v in r["n_cm"].items()}
        r["mass"] = {rd: mass_ledger(d, cm, rd) for rd in READINGS}


def _replicate_block(design, start, T_list, seed, lo, hi, workers, **kw):
    """Replications lo..hi-1 with the same (seed, i) streams that replicate() uses, so blocks join exactly."""
    from multiprocessing import Pool
    from des.claude.run_habitat import _one
    args = [(design, start, T_list, seed, i, kw) for i in range(lo, hi)]
    if workers == 1 or len(args) < 8:
        res = [_one(a) for a in args]
    else:
        with Pool(workers) as pool:
            res = pool.map(_one, args, chunksize=max(1, len(args) // 64))
    return {T: [r[T] for r in res] for T in T_list}


def run_case(case_id, design, start, R, seed, out_dir, *, warmup_h=0.0, stagger_policy="SYNC",
             stagger_scope="all", aging="calendar", T_list=T_LIST, workers=None, keep_full=False, chunk=None):
    """Runs one case, saves {T: {summary, slim}} (or full reps) to out_dir/case_id.json with a manifest entry.

    chunk: if set and < R, replications run in blocks of `chunk` and only slim records are kept (memory-safe for
    the R=32000 Q2 headline). Slim records are identical to an unchunked run; summary is None (it needs every full
    replication) and the entry carries "chunked". Q2 tables use slim records only."""
    kw = dict(warmup_h=warmup_h, stagger_policy=stagger_policy, stagger_scope=stagger_scope, aging=aging)
    if chunk and chunk < R and not keep_full:
        slims = {T: [] for T in T_list}
        for lo in range(0, R, chunk):
            block = _replicate_block(design, start, T_list, seed, lo, min(R, lo + chunk), workers, weekly=False, **kw)
            for T, reps in block.items():
                attach_mass(design, reps)
                slims[T] += [slim(r) for r in reps]
            del block
        out = {str(T): {"summary": None, "chunked": chunk, "slim": slims[T]} for T in T_list}
        return _save_case(case_id, design, start, R, seed, out_dir, out, T_list, dict(kw, chunk=chunk))
    res = replicate(design, start, T_list, R, seed, workers, weekly=keep_full, **kw)
    out = {}
    for T, reps in res.items():
        attach_mass(design, reps)
        out[str(T)] = {"summary": summarize(reps, T_h=T), "slim": [slim(r) for r in reps]}
        if keep_full:
            out[str(T)]["reps"] = reps
    return _save_case(case_id, design, start, R, seed, out_dir, out, T_list, kw)


def _save_case(case_id, design, start, R, seed, out_dir, out, T_list, kw):
    warmup_h, stagger_policy, stagger_scope, aging = (kw["warmup_h"], kw["stagger_policy"], kw["stagger_scope"],
                                                      kw["aging"])
    path = pathlib.Path(out_dir) / f"{case_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out), encoding="utf-8")
    params = dict(case_id=case_id, design=design, start=start, R=R, seed=seed, warmup_h=warmup_h,
                  stagger_policy=stagger_policy, stagger_scope=stagger_scope, aging=aging, T_list=T_list)
    if kw.get("chunk"):
        params["chunk"] = kw["chunk"]          # unchunked params stay byte-identical to earlier entries
    manifest.record(str(path), params, CODE + ["experiments/common.py"], INPUTS, [seed], effective_R=R)
    return out


def u_of(summary, kind):
    """(U mean, U se, outage_reps) for target kind a (habitat) or b (position (2,1))."""
    if kind == "a":
        return summary["U_hab"]["mean"], summary["U_hab"]["se"], summary["outage_reps"]
    a = summary["A_pos"]["2,1"]
    return 1 - a["mean"], a["se"], summary["R"]          # every replication has (2,1) downtime


def classify_target(summary, kind):
    U, se, n_out = u_of(summary, kind)
    return classify(U, se, summary["R"], n_out, TARGETS[kind])


def candidates(rows, target):
    """Stage-2 rule: keep FEASIBLE or UNDETERMINED, plus INFEASIBLE with U lower bound <= 2 (1 - target)."""
    from scipy.stats import t as tdist
    keep = set()
    for name, r in rows.items():
        c = classify(r["U"], r["se"], r["R"], r["outage_reps"], target)
        lower = r["U"] - tdist.ppf(0.95, r["R"] - 1) * r["se"]
        if c != "INFEASIBLE" or lower <= 2 * (1 - target):
            keep.add(name)
    return keep


def engine1_row(design, T_h):
    """Engine 1 evaluation and mass for a DES design dict (u,v string keys)."""
    d = dict(load_reference("BASELINE"))
    dd = _tuple_keys(design)
    for k in ("s", "p", "r", "tau", "k", "alpha_scale"):
        if k in design and design[k] is not None:
            d[k] = dd[k] if k in ("s", "tau") else dd[k]
    d["t_MS"] = T_h / YEAR
    e = evaluate(d)
    ec = evaluate(dict(d, stockout="corrected"))
    out = dict(A_LH=e["A_LH"], A_21=None if e["A_part"] is None else e["A_part"][(2, 1)], unstable=e["unstable"],
               A_LH_corrected=ec["A_LH"], A_21_corrected=None if ec["A_part"] is None else ec["A_part"][(2, 1)])
    led = {rd: mass_ledger(d, e["exp_cm"], rd) for rd in READINGS}
    out["mass"] = {rd: led[rd]["total_kg"] for rd in READINGS}
    out["mass_parts"] = {rd: {k: v for k, v in led[rd].items() if k != "reading"} for rd in READINGS}
    return out


def warm_converged(sa, sb):
    """Task 9 rule on two summaries (W vs 2W): returns the list of failing metrics (empty = converged)."""
    fails = []
    for name in ("mean_age_h", "mean_stock", "A_pos"):
        for k, x in sa[name].items():
            y = sb[name][k]
            if x["mean"] is None or y["mean"] is None:
                continue
            if abs(x["mean"] - y["mean"]) > 3 * math.hypot(x["se"], y["se"]):
                fails.append(f"{name}[{k}]")
    for name in ("renew_q_mean", "repair_q_mean"):
        x, y = sa[name], sb[name]
        if abs(x["mean"] - y["mean"]) > 3 * math.hypot(x["se"], y["se"]):
            fails.append(name)
    return fails
