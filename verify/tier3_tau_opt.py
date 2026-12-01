"""Tier 3: optimise PM intervals tau_uv (s=0, n=(2,9,3,2), r=p=1) to maximise A_LH (eq 23).
Compare optimal tau/MTBF with Fig. 7 (GA) and min tau with Table VI case 1 (1,540 h)."""
import numpy as np
from scipy.optimize import minimize
from data import TABLE_I
from tier3_availability import availability, mtbf

PM = [uv for uv, r in TABLE_I.items() if r[5] == "PM"]
n = (2, 9, 3, 2)

def neg_logU(z, mode):
    tau = {uv: float(np.clip(x, 0.02, 0.999)) * mtbf(uv) for uv, x in zip(PM, z)}
    A, _ = availability(n, {}, None, tau=tau, stockout=mode)
    return 10.0 if A is None else np.log(1 - A)

for mode in ("paper", "corrected"):
    best = None
    for x0 in (0.3, 0.5, 0.8):
        res = minimize(neg_logU, np.full(len(PM), x0), args=(mode,), method="Nelder-Mead",
                       options=dict(maxiter=6000, xatol=1e-4, fatol=1e-6))
        if best is None or res.fun < best.fun:
            best = res
    x = np.clip(best.x, 0.02, 0.999)
    A = 1 - np.exp(best.fun)
    taus_h = {uv: xi * mtbf(uv) * 8760 for uv, xi in zip(PM, x)}
    print(f"\n[{mode} stockout] max A_LH with s=0: {A:.7f}  (needs >=0.9999 for Table VI, >=0.99999 for Table VII)")
    print("   optimal tau/MTBF: " + ", ".join(f"{uv}:{xi:.2f}" for uv, xi in zip(PM, x)))
    print(f"   min tau = {min(taus_h.values()):,.0f} h at part {min(taus_h, key=taus_h.get)} (paper Table VI case 1: 1,540 h; VII: 2,093 h)")
