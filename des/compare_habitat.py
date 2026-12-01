"""Statistical cross-check of two independent habitat DES outputs (plan Task 11). Reads ONLY the two output files.
Usage: PYTHONPATH=. python des/compare_habitat.py <claude_out.json> <codex_out.json>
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


def compare_case(ra, rb, family_alpha=0.01):
    sa, sb = summarize(ra), summarize(rb)
    fa = {n: (m, s) for n, m, s in _flatten(sa)}
    fb = {n: (m, s) for n, m, s in _flatten(sb)}
    names = sorted(set(fa) & set(fb))
    m_tests = max(1, len(names))
    z_crit = norm.ppf(1 - family_alpha / (2 * m_tests))          # Bonferroni over the case's mean metrics
    rows = []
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


def main(pa, pb):
    A, B = json.load(open(pa, encoding="utf-8")), json.load(open(pb, encoding="utf-8"))
    total = fails = 0
    for cid in sorted(set(A) & set(B)):
        for Tk in sorted(set(A[cid]) & set(B[cid])):
            rows, zc = compare_case(A[cid][Tk], B[cid][Tk])
            nf = sum(r[1] == "FAIL" for r in rows)
            total += len(rows); fails += nf
            print(f"\n== {cid} T={Tk}: {len(rows)} metrics, {nf} FAIL (Bonferroni z_crit {zc:.2f})")
            for r in rows:
                if r[1] != "PASS":
                    print(f"  {r[1]}  {r[0]}: {r[2]}")
    print(f"\nOVERALL: {total - fails}/{total} PASS -> {'PASS' if fails == 0 else 'FAIL'}")
    return fails == 0


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1], sys.argv[2]) else 1)
