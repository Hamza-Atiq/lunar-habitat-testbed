"""Research probe: steady-state CM demand (eq 6 with tau=inf: b n_u / MTBF) vs the expected number of failures
in the FIRST t_MS years for components that start new (renewal function, Monte Carlo)."""
import numpy as np
from scipy.special import gamma
from data import TABLE_I
rng = np.random.default_rng(1)
b, n, T, N = 5, (2, 9, 3, 2), 1.0, 200_000
tot_ss = tot_tr = 0
print(f"{'part':7s} {'beta':>5s} {'MTBF':>6s} {'steady b*n/MTBF':>16s} {'actual E[N(1y)]':>16s} {'ratio':>6s}")
for uv, (m, thr, a, be, mtbf, pol) in TABLE_I.items():
    if pol != "CM": continue
    units = b * n[uv[0]-1]
    ss = units * a / gamma(1 + 1/be) * T
    # renewal process with replacement-on-failure: count failures in [0,T]
    cnt = np.zeros(N); t = np.zeros(N); alive = np.ones(N, bool)
    while alive.any():
        t[alive] += rng.weibull(be, alive.sum()) / a
        hit = alive & (t <= T); cnt[hit] += 1; alive = hit
    tr = units * cnt.mean()
    tot_ss += ss; tot_tr += tr
    print(f"{str(uv):7s} {be:5.2f} {mtbf:6.2f} {ss:16.3f} {tr:16.3f} {tr/ss:6.2f}")
print(f"\nTotal CM failures in year 1: steady-state {tot_ss:.2f}  vs  from-new {tot_tr:.2f}  (ratio {tot_tr/tot_ss:.2f})")
