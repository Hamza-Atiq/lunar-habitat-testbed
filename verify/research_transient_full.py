"""Finite-horizon (from new) vs steady-state demand for ALL parts, incl. PM parts with age replacement at tau.
tau vector: Codex round-3 'PM35 min_CM A>=0.9999' solution (12 PM parts incl. (3,5)), which reproduces the
paper's min tau of 1,540 h. Steady-state per unit: lambda_r = F(tau)/int_0^tau R, lambda_p = R(tau)/int_0^tau R
(eqs 5-6). From new: Monte Carlo of the age-replacement renewal process over t_MS = 1 year."""
import json, math
import numpy as np
from scipy.integrate import quad
from scipy.special import gamma
from data import TABLE_I

rng = np.random.default_rng(2026)
b, n, T, N = 5, (2, 9, 3, 2), 1.0, 200_000
d = json.load(open("../codex_verify/round3/results3.json", encoding="utf-8"))
opt = [o for o in d["optimizations"] if o["label"] == "PM35" and o["kind"] == "min_CM" and o["target"] == 0.9999][0]
x = opt["result"]["x"]
pm_parts = [uv for uv, r in TABLE_I.items() if r[5] == "PM" or uv == (3, 5)]
assert len(x) == len(pm_parts) == 12
tau = {uv: xi * gamma(1 + 1 / TABLE_I[uv][3]) / TABLE_I[uv][2] for uv, xi in zip(pm_parts, x)}
print(f"check: tau(2,1) = {tau[(2,1)]*8760:.1f} h (Codex 1540.56)\n")

def simulate(a, be, tu):
    """counts of CM (failure) and PM events in [0,T] per unit, from new, age replacement at tu (inf = CM only)."""
    t = np.zeros(N); cm = np.zeros(N); pm = np.zeros(N); alive = np.ones(N, bool)
    while alive.any():
        life = rng.weibull(be, alive.sum()) / a
        step = np.minimum(life, tu)
        t[alive] += step
        inside = t[alive] <= T
        idx = np.flatnonzero(alive)
        fail = life < tu
        cm[idx[inside & fail]] += 1; pm[idx[inside & ~fail]] += 1
        alive[idx[~inside]] = False
    return cm.mean(), pm.mean()

rows = []; tot = dict(ss_cm=0, ss_pm=0, new_cm=0, new_pm=0)
for uv, r in TABLE_I.items():
    a, be = r[2], r[3]; units = b * n[uv[0] - 1]
    tu = tau.get(uv, math.inf)
    if math.isinf(tu):
        ss_cm, ss_pm = units * a / gamma(1 + 1 / be), 0.0
    else:
        M = quad(lambda z: math.exp(-(a * z) ** be), 0, tu)[0]; R = math.exp(-(a * tu) ** be)
        ss_cm, ss_pm = units * (1 - R) / M, units * R / M
    c, p = simulate(a, be, tu)
    new_cm, new_pm = units * c, units * p
    for k, v in zip(("ss_cm", "ss_pm", "new_cm", "new_pm"), (ss_cm, ss_pm, new_cm, new_pm)): tot[k] += v
    rows.append((uv, "PM" if uv in tau else "CM", tu * 8760 if uv in tau else None, ss_cm, new_cm, ss_pm, new_pm))

print(f"{'part':7s} pol {'tau(h)':>7s} {'CM ss':>7s} {'CM new':>7s} {'PM ss':>7s} {'PM new':>7s}")
for uv, pol, th, a1, a2, b1, b2 in rows:
    print(f"{str(uv):7s} {pol}  {('%7.0f' % th) if th else '      -'} {a1:7.2f} {a2:7.2f} {b1:7.2f} {b2:7.2f}")
print(f"\nTOTAL year-1  CM failures (-> LEO repair, SCV trips): steady {tot['ss_cm']:.2f}  from-new {tot['new_cm']:.2f}  ratio {tot['ss_cm']/tot['new_cm']:.2f}x")
print(f"TOTAL year-1  PM renewals (-> lunar renewal shop)    : steady {tot['ss_pm']:.2f}  from-new {tot['new_pm']:.2f}  ratio {tot['ss_pm']/tot['new_pm']:.2f}x")
print(f"(Codex steady-state queue inputs for this solution: lambda_r={opt['result']['lr']:.2f}, lambda_p={opt['result']['lp']:.2f})")

# Mass-weighted: CM logistics mass ~ sum lambda_r,uv * 2 (m_uv + 150) * G (eq 43). G is a common factor, so compare
# sum lambda_r,uv * (m_uv + 150) under both demand models. Also count PM parts whose tau exceeds the mission.
w_ss = sum(a1 * (TABLE_I[uv][0] + 150) for uv, pol, th, a1, a2, b1, b2 in rows)
w_new = sum(a2 * (TABLE_I[uv][0] + 150) for uv, pol, th, a1, a2, b1, b2 in rows)
print(f"\nCM-logistics mass (relative, eq 43 weights): steady {w_ss:,.0f}  from-new {w_new:,.0f}  ratio {w_ss/w_new:.2f}x")
G = math.exp(6.14 / (450 * 9.81 / 1000))
print(f"  -> with LH2 SCV, dV LEO->LSP 6.14 km/s: steady {2*w_ss*G/1000:.2f} t vs from-new {2*w_new*G/1000:.2f} t")
long_tau = [uv for uv in tau if tau[uv] > T]
print(f"PM parts with tau > t_MS (PM never happens in a 1-year mission if installed new): {len(long_tau)}/12 -> {long_tau}")
