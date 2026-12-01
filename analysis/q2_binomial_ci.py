"""Exact (Clopper-Pearson) 95% intervals for the share of replays with any habitat outage.

q2.table() gives every metric mean +/- 1.96 SE. For a yes/no metric that is wrong at the edges: when every replay (or none) had an
outage the interval has zero width. any_outage is a 0/1 value per replay, so the count is k = mean * R exactly, and the exact interval
follows from k and R alone. Usage: PYTHONPATH=. python analysis/q2_binomial_ci.py [results/q2/q2_table_g9.json]
"""
import json
import pathlib
import sys

from scipy.stats import beta

from experiments import manifest


def exact_ci(k, n, level=0.95):
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))
    return lo, hi


def outage_rows(rows):
    out = []
    for r in rows:
        n = int(r["R"]); k = int(round(r["any_outage"]["mean"] * n))
        assert abs(k / n - r["any_outage"]["mean"]) < 1e-9, "any_outage is not a 0/1 share"
        out.append(dict(policy=r["policy"], T_h=r["T_h"], k=k, n=n, p=k / n, ci95_exact=list(exact_ci(k, n))))
    return out


if __name__ == "__main__":
    src = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "results/q2/q2_table_g9.json")
    dst = src.with_name(src.stem + "_any_outage_exact_ci.json")
    dst.write_text(json.dumps(dict(source=str(src), method="Clopper-Pearson, 95%", rows=outage_rows(json.loads(src.read_text()))), indent=1))
    manifest.record(str(dst), dict(method="clopper-pearson", level=0.95), ["analysis/q2_binomial_ci.py"], [str(src)], [], 0,
                    manifest_path="results/manifest_q2_head2.json")
    print("wrote", dst)
