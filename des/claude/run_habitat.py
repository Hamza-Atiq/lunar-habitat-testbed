"""CLI for the habitat DES (SPEC_HABITAT 6.3): `cases <in.json> <out.json>` and `validate` (section 7).

Run from the project root:  PYTHONPATH=. python des/claude/run_habitat.py validate
"""
import json
import math
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.special import comb

from engine1.data import HOURS, S_INF, TABLE_I, uv_key
from engine1.model import evaluate
from engine1.reference import load_reference
from des.claude.habitat import run_habitat
from des.claude.shops import shop_harness

YEAR = 8760
CASE_KEYS = {"id", "design", "start", "T_h_list", "stagger_policy", "stagger_scope", "warmup_h", "aging", "R", "seed"}


def _one(args):
    design, start, T_h_list, seed, i, kw = args
    out = run_habitat(design, start, T_h_list, np.random.default_rng([seed, i]), **kw)
    return out["by_T"]


def replicate(design, start, T_h_list, R, seed, workers=None, **kw):
    """Returns {T: [window dicts in replication order]}."""
    args = [(design, start, T_h_list, seed, i, kw) for i in range(R)]
    if workers == 1 or R < 8:
        res = [_one(a) for a in args]
    else:
        with Pool(workers) as pool:
            res = pool.map(_one, args, chunksize=max(1, R // 64))
    return {T: [r[T] for r in res] for T in T_h_list}


def run_cases(cases, workers=None):
    out = {}
    for c in cases:
        if "policy" in c:
            raise ValueError("top-level 'policy' is not allowed in cases; use 'stagger_policy'")
        extra = set(c) - CASE_KEYS
        if extra:
            raise ValueError(f"unknown case fields {extra}")
        kw = dict(stagger_policy=c.get("stagger_policy", "SYNC"), stagger_scope=c.get("stagger_scope", "all"),
                  warmup_h=c.get("warmup_h", 0.0), aging=c.get("aging", "calendar"))
        Ts = [int(T) for T in c["T_h_list"]]
        res = replicate(c.get("design") or {}, c["start"], Ts, c["R"], c["seed"], workers, **kw)
        out[c["id"]] = {str(T): v for T, v in res.items()}
    return out


# ---------------------------------------------------------------- validations
def ms(v):
    v = np.asarray(v, float)
    return float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v)))


def line(name, ok, msg):
    s = f"{'PASS' if ok else 'FAIL'}  {name}: {msg}"
    print(s, flush=True)
    return s


def tol_ok(est, se, target):
    return abs(est - target) <= max(0.01 * abs(target), 3 * se)


def validate(workers=None):
    out = []
    base = load_reference("BASELINE")
    t0 = time.time()
    # V1a / V1b
    d1 = dict(parts=["2,1"], alpha_uv={"2,1": 0.95}, beta_uv={"2,1": 1.0}, policy={"2,1": "CM"},
              s={"2,1": S_INF}, t_HR_override=0.0)
    r = replicate(d1, "NEW", [20 * YEAR], 200, 11, workers, weekly=False)[20 * YEAR]
    m, se = ms([x["n_cm"]["2,1"] for x in r])
    out.append(line("V1a", abs(m - 855.0) <= 3 * se, f"n_cm {m:.2f} ± {se:.2f} vs 855.0"))
    d1b = dict(d1); d1b.pop("t_HR_override")
    r = replicate(d1b, "NEW", [20 * YEAR], 200, 12, workers, weekly=False)[20 * YEAR]
    m, se = ms([x["A_pos"]["2,1"] for x in r])
    mt = 8760 / 0.95
    out.append(line("V1b", abs(m - mt / (mt + 4.8)) <= 3 * se, f"A_pos {m:.7f} ± {se:.7f} vs {mt / (mt + 4.8):.9f}"))
    # V2
    vals = [shop_harness(200 / 8760, 365 / 8760, 1, 200 * YEAR, np.random.default_rng([13, i])) for i in range(20)]
    m, se = ms(vals)
    out.append(line("V2", abs(m - 8760 / 165) <= 3 * se, f"sojourn {m:.3f} ± {se:.3f} h vs 53.0909"))
    # V3
    d3 = dict(parts=["2,1"], alpha_uv={"2,1": 0.95}, beta_uv={"2,1": 1.90}, policy={"2,1": "PM"},
              tau={"2,1": 1540 / 8760}, s={"2,1": S_INF}, t_HR_override=0.0)
    r = replicate(d3, "EQ-AGE", [20 * YEAR], 200, 14, workers, weekly=False)[20 * YEAR]
    mc, sc = ms([x["n_cm"]["2,1"] / 20 for x in r]); mp, sp = ms([x["n_pm"]["2,1"] / 20 for x in r])
    out.append(line("V3", tol_ok(mc, sc, 8.49479) and tol_ok(mp, sp, 250.42782),
                    f"CM/y {mc:.3f} ± {sc:.3f} vs 8.49479; PM/y {mp:.2f} ± {sp:.2f} vs 250.42782"))
    # V4
    r = replicate(dict(s={}), "NEW", [YEAR], 5, 15, workers, weekly=False)[YEAR]
    ok = all(x["stockouts"][k] == x["demands"][k] for x in r for k in x["demands"])
    out.append(line("V4", ok, "s=0: every demand is a stockout"))
    # V5
    d5 = dict(s={uv_key(uv): S_INF for uv in TABLE_I}, t_HR_override=0.0)
    e1 = evaluate(dict(base, s={uv: S_INF for uv in TABLE_I}, t_HR_override=0.0))
    r = replicate(d5, "EQ-AGE", [20 * YEAR], 200, 16, workers, weekly=False)[20 * YEAR]
    bad = []
    for uv in TABLE_I:
        k = uv_key(uv)
        for name, tgt in (("n_cm", e1["lam_r_uv"][uv]), ("n_pm", e1["lam_p_uv"][uv])):
            m, se = ms([x[name][k] / 20 for x in r])
            if tgt == 0:
                if m != 0:
                    bad.append(f"{k} {name} {m} (target 0)")
            elif not tol_ok(m, se, tgt):
                bad.append(f"{k} {name} {m:.4f}±{se:.4f} vs {tgt:.4f}")
    tp, sp_ = ms([sum(x["n_pm"].values()) / 20 for x in r]); tc, sc_ = ms([sum(x["n_cm"].values()) / 20 for x in r])
    tot_ok = tol_ok(tp, sp_, 323.9722) and tol_ok(tc, sc_, 37.6825)
    out.append(line("V5", not bad and tot_ok, f"totals PM {tp:.2f}±{sp_:.2f} (323.97), CM {tc:.3f}±{sc_:.3f} (37.68); "
                    f"part failures: {bad if bad else 'none'}"))
    # V6
    d6 = dict(k=[2, 9, 3, 2], s={uv_key(uv): S_INF for uv in TABLE_I})
    r = replicate(d6, "NEW", [YEAR], 2000, 17, workers, weekly=False, snapshot_h=24)[YEAR]
    n, kk = (2, 9, 3, 2), (2, 9, 3, 2)

    def F(p):
        return np.prod([sum(comb(n[u], l) * p[u] ** l * (1 - p[u]) ** (n[u] - l) for l in range(kk[u], n[u] + 1))
                        for u in range(4)], axis=0)

    H = np.array([[np.mean(h) for h in x["snapshots"]["hab_up"]] for x in r])               # R x J
    P = np.array([[x["snapshots"]["mod_up_frac"][str(u)] for u in range(1, 5)] for x in r])  # R x 4 x J

    def D(idx):
        return float(np.mean(H[idx].mean(0) - F(P[idx].mean(0))))

    d_hat = D(np.arange(len(r)))
    rng = np.random.default_rng(0)
    boots = [D(rng.integers(0, len(r), len(r))) for _ in range(1000)]
    se_d = float(np.std(boots, ddof=1))
    out.append(line("V6", abs(d_hat) <= 3 * se_d, f"D = {d_hat:.3e}, SE_D = {se_d:.3e} (mean habitat A {H.mean():.6f})"))
    # V7
    d7 = dict(alpha_scale=10, s={uv_key(uv): 2 for uv in TABLE_I})
    ok_i, ok_cov = True, dict(full=False, so21=False, so34=False, done21=False)
    for i in range(20):
        tr = []
        w = run_habitat(d7, "NEW", [YEAR], np.random.default_rng([18, i]), trace=tr, weekly=False)["by_T"][YEAR]
        if any(row[4] is not None and row[4] < 0 for row in tr):
            ok_i = False
        pend, order = {}, {}
        for row in tr:
            t, kind, k, pos = row[:4]
            if kind == "backorder":
                pend[pos] = (len(order.setdefault(k, [])), k); order[k].append(None)
            elif kind == "install" and pos in pend:
                j, k2 = pend.pop(pos); order[k2][j] = t
        for k, ts in order.items():
            done = [x for x in ts if x is not None]
            if done != sorted(done):
                ok_i = False
            if k == "2,1" and done:
                ok_cov["done21"] = True
        ok_cov["full"] |= w["repair_q_peak"] == 20 and w["ext_wait_h_mean"] is not None
        ok_cov["so21"] |= w["stockouts"]["2,1"] > 0
        ok_cov["so34"] |= w["stockouts"]["3,4"] > 0
    out.append(line("V7", ok_i and all(ok_cov.values()), f"per-rep invariants {ok_i}; coverage {ok_cov}"))
    # WARM-CONV
    W = 10 * YEAR
    while True:
        a = replicate({}, "EQ-AGE", [YEAR], 500, 7, workers, warmup_h=W, weekly=False)[YEAR]
        b = replicate({}, "EQ-AGE", [YEAR], 500, 1007, workers, warmup_h=2 * W, weekly=False)[YEAR]
        fails = []
        for name in ("mean_age_h", "mean_stock", "A_pos"):
            for k in a[0][name]:
                va = [x[name][k] for x in a if x[name][k] is not None]
                vb = [x[name][k] for x in b if x[name][k] is not None]
                (m1, s1), (m2, s2) = ms(va), ms(vb)
                if abs(m1 - m2) > 3 * math.hypot(s1, s2):
                    fails.append(f"{name}[{k}]")
        for name in ("renew_q_mean", "repair_q_mean"):
            (m1, s1), (m2, s2) = ms([x[name] for x in a]), ms([x[name] for x in b])
            if abs(m1 - m2) > 3 * math.hypot(s1, s2):
                fails.append(name)
        if not fails or W >= 80 * YEAR:
            break
        W *= 2
    out.append(line("WARM-CONV", not fails, f"W = {W / YEAR:.0f} y; failing metrics: {fails if fails else 'none'}"))
    json.dump({"W_h": W, "converged": not fails}, open("des/claude/warm_W.json", "w"))
    # timing
    t1 = time.time()
    replicate({}, "NEW", [3 * YEAR], 50, 19, 1, weekly=False)
    t2 = time.time()
    replicate({}, "EQ-AGE", [3 * YEAR], 50, 20, 1, warmup_h=W, weekly=False)
    t3 = time.time()
    out.append(f"sec_per_rep_new_3y={(t2 - t1) / 50:.4f}  sec_per_rep_warm_W+3y={(t3 - t2) / 50:.4f}  "
               f"(single process; total validate {t3 - t0:.0f} s)")
    print(out[-1])
    open("des/claude/validation_habitat.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "cases":
        cases = json.load(open(sys.argv[2], encoding="utf-8"))
        json.dump(run_cases(cases), open(sys.argv[3], "w", encoding="utf-8"))
    elif sys.argv[1] == "validate":
        validate()
