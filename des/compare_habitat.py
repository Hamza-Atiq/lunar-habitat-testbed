"""Statistical cross-check of two independent habitat DES outputs (plan Task 11). Reads ONLY the two output files.
Usage: PYTHONPATH=. python des/compare_habitat.py <claude_out.json> <codex_out.json> [<cases.json> [<metric_paths.json>]]
With cases.json (e.g. des/crosscheck_cases.json), every listed case id and horizon must be present in both outputs.
With metric_paths.json (e.g. des/required_metric_paths.json), every listed record path must be present in every replication.
"""
import json
import math
import sys

import numpy as np
from scipy.stats import norm

from des.claude.stats import summarize, boot_ci_diff

PEAKS = ("renew_q_peak", "repair_q_peak", "crew_h_peak7d")
SKIP = {"weekly", "R", "stockout_frac", "waits_h_uv", "censored_elapsed_h", "realised_rate", "attempted_rate",
        "outage_reps", "resolution_ok", "outage_mean_h", "wait_n", "wait_mean", "wait_p95", "mass"}


def _flatten(summ, prefix=""):
    """Yield (name, mean, se) for every {mean, se} leaf."""
    for k, v in summ.items():
        if k in SKIP or k in PEAKS:
            continue
        name = f"{prefix}{k}"
        if isinstance(v, dict) and "mean" in v and "se" in v:
            yield name, v["mean"], v["se"]
        elif isinstance(v, dict):
            yield from _flatten(v, name + ".")
        elif isinstance(v, list):
            for j, x in enumerate(v):
                if isinstance(x, dict) and "mean" in x:
                    yield f"{name}[{j}]", x["mean"], x["se"]


def _leaf_paths(x, prefix=""):
    """Dotted paths of every non-dict leaf in one replication record."""
    if isinstance(x, dict):
        out = set()
        for k, v in x.items():
            out |= _leaf_paths(v, f"{prefix}{k}.")
        return out
    return {prefix[:-1]}


def compare_case(ra, rb, family_alpha=0.01, required=None):
    """Schema first: an empty replication list, or a metric absent from any replication of either output, is a FAIL
    (and the case is not aggregated, since summarize() needs a uniform schema)."""
    if not ra or not rb:
        return [("(replications)", "FAIL", f"empty output: {len(ra)} vs {len(rb)} replications")], float("nan")
    paths = [_leaf_paths(r) for r in list(ra) + list(rb)]
    common, every = set.intersection(*paths), set.union(*paths)
    lost = sorted(set(required or ()) - every)                 # required but absent from BOTH outputs
    if lost:
        return [(p, "FAIL", "required metric missing from both outputs") for p in lost], float("nan")
    if every != common:
        return [(p, "FAIL", "missing in some replications") for p in sorted(every - common)], float("nan")
    sa, sb = summarize(ra), summarize(rb)
    fa = {n: (m, s) for n, m, s in _flatten(sa)}
    fb = {n: (m, s) for n, m, s in _flatten(sb)}
    names = sorted(set(fa) & set(fb))
    m_tests = max(1, len(names))
    z_crit = norm.ppf(1 - family_alpha / (2 * m_tests))          # Bonferroni over the case's mean metrics
    rows = [(n, "FAIL", "missing in " + ("second" if n in fa else "first") + " output") for n in sorted(set(fa) ^ set(fb))]
    for n in names:
        (m1, s1), (m2, s2) = fa[n], fb[n]
        if m1 is None or m2 is None:
            rows.append((n, "PASS" if m1 == m2 else "FAIL", "null mismatch" if m1 != m2 else "both null"))
            continue
        se = math.hypot(s1, s2)
        if se == 0:
            ok = abs(m1 - m2) < 1e-12
            rows.append((n, "PASS" if ok else "FAIL", f"{m1} vs {m2} (no variance)"))
            continue
        z = (m1 - m2) / se
        status = "PASS" if abs(z) <= z_crit else "FAIL"
        if status == "PASS" and abs(z) > 3:
            status = "WARN"
        rows.append((n, status, f"{m1:.6g} vs {m2:.6g}, z = {z:+.2f}"))
    for p in PEAKS:
        if not all(p in r for r in ra) or not all(p in r for r in rb):
            rows.append((p, "FAIL", "missing in an output"))
            continue
        a, b = [r[p] for r in ra], [r[p] for r in rb]
        lo, hi = boot_ci_diff(a, b, stat="mean")
        d, ref = np.mean(a) - np.mean(b), max(abs(np.mean(a)), 1e-12)
        ok = lo <= 0 <= hi or abs(d) <= 0.05 * ref
        rows.append((p, "PASS" if ok else "FAIL", f"diff {d:.4g}, CI [{lo:.4g}, {hi:.4g}]"))
    wa = [x for r in ra for x in r["waits_h"]]; wb = [x for r in rb for x in r["waits_h"]]
    if len(wa) >= 20 and len(wb) >= 20:
        lo, hi = boot_ci_diff(wa, wb, stat="p95")
        d = np.percentile(wa, 95) - np.percentile(wb, 95)
        ok = lo <= 0 <= hi or abs(d) <= 0.05 * max(abs(np.percentile(wa, 95)), 1e-12)
        rows.append(("wait_p95", "PASS" if ok else "FAIL", f"diff {d:.4g}, CI [{lo:.4g}, {hi:.4g}]"))
    return rows, z_crit


def main(pa, pb, cases=None, metrics=None):
    """Every (case, horizon) must exist in both outputs; a missing one, a missing metric or an empty comparison FAILs.
    WARN (|z| > 3 but within the Bonferroni bound) is counted separately and does not fail."""
    A, B = json.load(open(pa, encoding="utf-8")), json.load(open(pb, encoding="utf-8"))
    n = dict(PASS=0, WARN=0, FAIL=0)
    req = set(json.load(open(metrics, encoding="utf-8"))) if metrics else None
    missing = [f"case {c} only in {'first' if c in A else 'second'} output" for c in sorted(set(A) ^ set(B))]
    if cases:                                         # required list: catches a case missing from BOTH outputs
        for c in json.load(open(cases, encoding="utf-8")):
            for t in map(str, c["T_h_list"]):
                if t not in A.get(c["id"], {}) and t not in B.get(c["id"], {}):
                    missing.append(f"required case {c['id']} T={t} in neither output")
    for cid in sorted(set(A) & set(B)):
        missing += [f"case {cid} T={t} only in {'first' if t in A[cid] else 'second'} output"
                    for t in sorted(set(A[cid]) ^ set(B[cid]))]
        for Tk in sorted(set(A[cid]) & set(B[cid])):
            rows, zc = compare_case(A[cid][Tk], B[cid][Tk], required=req)
            for r in rows:
                n[r[1]] += 1
            print(f"\n== {cid} T={Tk}: {len(rows)} metrics, {sum(r[1] == 'FAIL' for r in rows)} FAIL (Bonferroni z_crit {zc:.2f})")
            for r in rows:
                if r[1] != "PASS":
                    print(f"  {r[1]}  {r[0]}: {r[2]}")
    for m in missing:
        print(f"  MISSING  {m}")
    ok = n["FAIL"] == 0 and not missing and sum(n.values()) > 0
    print(f"\nOVERALL: {n['PASS']} PASS, {n['WARN']} WARN, {n['FAIL']} FAIL, {len(missing)} missing case/horizon"
          f" -> {'PASS' if ok else 'FAIL'}")
    print("Thresholds: mean metrics |z| <= Bonferroni z_crit per case (family alpha 0.01), WARN if |z| > 3; "
          "peaks and wait p95: bootstrap CI of the difference contains 0, or |difference| <= 5%.")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(*sys.argv[1:5]) else 1)
