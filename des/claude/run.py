"""Validation tests V1-V4 and the 18-case grid (des/SPEC.md). Writes results.csv, analytic.csv, run_output.txt."""
import csv
import heapq
import math
import sys
import time

import numpy as np
from scipy.integrate import quad

from analytic import analytic
from sim import HPY, P, run_case, run_one, EquilibriumAge

R = int(sys.argv[1]) if len(sys.argv) > 1 else 2000


def check(name, got, want, tol):
    ok = abs(got - want) <= tol
    print(f"  {'PASS' if ok else 'FAIL'} {name}: sim {got:.6g} vs expected {want:.6g} (tol {tol:.2g})")
    return ok


print("== Validation ==")
# V1: exponential, no PM, unlimited spares
rng = np.random.default_rng(11)
T = 20 * HPY
r = [run_one(rng, 1000, T, "new", beta=1.0, tau=math.inf) for _ in range(400)]
ncm = np.mean([x["n_cm"] for x in r]); A = np.mean([x["A"] for x in r])
mtbf = 1 / P["alpha"]
check("V1 n_cm = N*alpha*T", ncm, P["N"] * P["alpha"] * T, 3 * math.sqrt(P["N"] * P["alpha"] * T / 400))
check("V1 A = MTBF/(MTBF+t_HR)", A, mtbf / (mtbf + P["t_hr"]), 2e-5)

# V2: M/M/1 renewal shop alone (Poisson arrivals 200/yr, mu 365/yr): mean sojourn 1/(mu-lambda)
rng = np.random.default_rng(12)
lam, mu = 200 / HPY, 365 / HPY
t = 0.0; free_at = 0.0; soj = []
for _ in range(400_000):
    t += rng.exponential(1 / lam)
    start = max(t, free_at); free_at = start + rng.exponential(1 / mu); soj.append(free_at - t)
check("V2 M/M/1 sojourn (h)", np.mean(soj[20000:]), 1 / (mu - lam), 0.02 / (mu - lam))

# V3: Weibull + PM, unlimited spares, equilibrium start, long horizon -> steady-state rates eqs (5)-(6)
a = analytic(0, 1.0)
rng = np.random.default_rng(13); eq = EquilibriumAge(P["alpha"], P["beta"], P["tau"])
r = [run_one(rng, 1000, 20 * HPY, "equilibrium", eq_sampler=eq) for _ in range(100)]
check("V3 CM rate /yr", np.mean([x["n_cm"] for x in r]) / 20, a["lam_r"], 0.02 * a["lam_r"])
check("V3 PM rate /yr", np.mean([x["n_pm"] for x in r]) / 20, a["lam_p"], 0.01 * a["lam_p"])

# V4: s = 0 -> every demand finds stock empty
rng = np.random.default_rng(14)
r = [run_one(rng, 0, HPY, "new") for _ in range(50)]
check("V4 frac_stockout (s=0)", min(x["frac_stockout"] for x in r), 1.0, 0.0)

print(f"\n== Grid: 18 cases x R={R} ==")
rows, arows = [], []
t0 = time.time()
for s in (0, 1, 2):
    for Ty in (0.5, 1.0, 1.5):
        an = analytic(s, Ty)
        arows.append(dict(s=s, T_years=Ty, n_cm=an["n_cm"], n_pm=an["n_pm"], A_paper=an["A_paper"],
                          A_geq=an["A_geq"], P_stockout_paper=an["P_stockout_paper"],
                          P_stockout_geq=an["P_stockout_geq"], t_att_h=an["t_att_h"]))
        for start in ("new", "equilibrium"):
            o = run_case(s, Ty, start, R=R, seed=1000 + 100 * s + int(10 * Ty) + (start == "new"))
            rows.append(dict(s=s, T_years=Ty, start=start,
                             n_cm_mean=o["n_cm"][0], n_cm_ci=o["n_cm"][1], n_pm_mean=o["n_pm"][0],
                             n_pm_ci=o["n_pm"][1], A_mean=o["A"][0], A_ci=o["A"][1],
                             frac_stockout_mean=o["frac_stockout"][0], mean_wait_h_mean=o["mean_wait_h"][0]))
            print(f"  s={s} T={Ty} {start:11s} n_cm {o['n_cm'][0]:6.2f}±{o['n_cm'][1]:.2f} "
                  f"n_pm {o['n_pm'][0]:6.1f}±{o['n_pm'][1]:.1f} A {o['A'][0]:.5f}±{o['A'][1]:.5f} "
                  f"stockout {o['frac_stockout'][0]:.3f} wait {o['mean_wait_h'][0]:6.1f} h")
print(f"  ({time.time()-t0:.0f} s)")
print("\n== Analytic (paper eqs 4-21, this part alone) ==")
an = analytic(0, 1.0)
print(f"  lambda_p {an['lam_p']:.2f}/yr, lambda_r {an['lam_r']:.2f}/yr, t_p {an['t_p_h']:.1f} h, t_r {an['t_r_h']:.1f} h, "
      f"t_ATT {an['t_att_h']:.1f} h, Poisson mean {an['pois_mean']:.3f}")
for a in arows:
    print(f"  s={a['s']} T={a['T_years']}: n_cm {a['n_cm']:.2f} n_pm {a['n_pm']:.1f} "
          f"P(D>s) {a['P_stockout_paper']:.3f} A_paper {a['A_paper']:.5f} | P(D>=s) {a['P_stockout_geq']:.3f} A_geq {a['A_geq']:.5f}")
for name, data in (("results.csv", rows), ("analytic.csv", arows)):
    with open(name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
