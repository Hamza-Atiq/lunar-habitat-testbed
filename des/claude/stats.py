"""Aggregation of window dicts over replications (analysis layer, SPEC_HABITAT 6.2 notes; design spec 6.3-6.4)."""
import math

import numpy as np
from scipy import stats as st

POOLED_LISTS = {"waits_h_uv", "censored_elapsed_h"}
SKIP = {"snapshots", "meta"}


def _stat(vals):
    v = np.array([x for x in vals if x is not None], dtype=float)
    if len(v) == 0:
        return dict(mean=None, se=None, ci95=[None, None], n=0)
    m = float(v.mean())
    se = float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else 0.0
    return dict(mean=m, se=se, ci95=[m - 1.96 * se, m + 1.96 * se], n=len(v))


def _pct(vals, q, min_n=20):
    return float(np.percentile(vals, q)) if len(vals) >= min_n else None


def summarize(reps, T_h=None):
    out = {}
    first = reps[0]
    for key, val in first.items():
        if key in SKIP:
            continue
        if key == "weekly":
            out[key] = {k: (_bin_mean([r[key][k] for r in reps]) if not isinstance(v, dict)
                            else {u: _bin_mean([r[key][k][u] for r in reps]) for u in v})
                        for k, v in val.items()}
        elif key == "waits_h":
            pooled = [x for r in reps for x in r[key]]
            out["wait_mean"] = float(np.mean(pooled)) if pooled else None
            out["wait_p95"] = _pct(pooled, 95)
            out["wait_n"] = len(pooled)
        elif key in POOLED_LISTS:
            res = {}
            for k in val:
                pooled = [x for r in reps for x in r[key][k]]
                res[k] = dict(mean=float(np.mean(pooled)) if pooled else None,
                              p95=_pct(pooled, 95), max=float(max(pooled)) if pooled else None, n=len(pooled))
            out[key] = res
        elif key == "A_sub":
            out[key] = {u: _stat([float(np.mean(r[key][u])) for r in reps]) for u in val}
        elif isinstance(val, list):
            out[key] = [_stat([r[key][j] for r in reps]) for j in range(len(val))]
            out[key + "_mean"] = _stat([float(np.mean(r[key])) for r in reps])
        elif isinstance(val, dict) and val and all(isinstance(v, dict) for v in val.values()):
            out[key] = {k: {kk: _stat([r[key][k][kk] for r in reps]) for kk, vv in v.items()
                            if isinstance(vv, (int, float))} for k, v in val.items()}      # e.g. mass[reading]
        elif isinstance(val, dict):
            out[key] = {k: _stat([r[key][k] for r in reps]) for k in val}
        else:
            out[key] = _stat([None if r[key] is None else float(r[key]) for r in reps])
    if "stockouts" in first and "demands" in first:
        out["stockout_frac"] = {}
        for k in first["demands"]:
            dem = sum(r["demands"][k] for r in reps)
            out["stockout_frac"][k] = sum(r["stockouts"][k] for r in reps) / dem if dem else None
    if "A_hab" in first:
        U = [1 - float(np.mean(r["A_hab"])) for r in reps]
        s = _stat(U)
        out["U_hab"] = s
        out["outage_reps"] = int(sum(bool(r["any_outage"]) for r in reps))
        half = 1.96 * s["se"]
        out["resolution_ok"] = bool(out["outage_reps"] >= 30 and s["mean"] > 0 and half <= 0.2 * s["mean"])
        n_out = sum(r["hab_outages"] for r in reps)
        out["outage_mean_h"] = sum(r["hab_outage_h"] for r in reps) / n_out if n_out else None
    if T_h and "n_cm" in first:
        yrs = T_h / 8760.0
        out["realised_rate"], out["attempted_rate"] = {}, {}
        for k in first["n_cm"]:
            rr = float(np.mean([r["n_cm"][k] + r["n_pm"][k] for r in reps])) / yrs
            op = float(np.mean([r["op_frac"][k] for r in reps]))
            out["realised_rate"][k] = rr
            out["attempted_rate"][k] = rr / op if op > 0 else None
    out["R"] = len(reps)
    return out


def _bin_mean(lists):
    n = max(len(x) for x in lists)
    res = []
    for j in range(n):
        v = [x[j] for x in lists if j < len(x) and x[j] is not None]
        res.append(float(np.mean(v)) if v else None)
    return res


def classify(U_mean, U_se, R, outage_reps, target):
    """Spec 6.3: one-sided 95% t bounds on unavailability against 1 - target."""
    t = st.t.ppf(0.95, R - 1)
    limit = 1 - target
    if U_mean - t * U_se > limit:
        return "INFEASIBLE"
    if U_mean + t * U_se <= limit and outage_reps >= 30:
        return "FEASIBLE"
    return "UNDETERMINED"


def paired_diff(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    m = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else 0.0
    return dict(mean=m, se=se, ci95=[m - 1.96 * se, m + 1.96 * se])


def boot_ci_diff(a, b, stat="p95", n_boot=2000, seed=0):
    """Bootstrap 95% CI of stat(a) - stat(b) (independent resampling of each sample)."""
    f = (lambda x: np.percentile(x, 95)) if stat == "p95" else np.mean
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    ds = [f(rng.choice(a, len(a))) - f(rng.choice(b, len(b))) for _ in range(n_boot)]
    return float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))
