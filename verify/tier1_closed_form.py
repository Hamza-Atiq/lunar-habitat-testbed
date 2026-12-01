"""Tier 1: closed-form checks (Table I MTBF, eqs 9-14 queues, eq 17/26 R_LH, text arithmetic)."""
import itertools
import math

import numpy as np
from scipy.special import comb, gamma

from data import BASE, TABLE_I

rows = []


def rep(item, ours, paper, tol_rel=0.01, tol_abs=None):
    if paper is None:
        verdict = "INFO"
    else:
        err = abs(ours - paper)
        ok = err <= (tol_abs if tol_abs is not None else tol_rel * max(abs(paper), 1e-12))
        verdict = "MATCH" if ok else "MISMATCH"
    rows.append((item, ours, paper, verdict))
    print(f"{verdict:9s} {item:55s} ours={ours:<14.6g} paper={paper}")


# ---------------------------------------------------------------- Table I MTBF
print("\n== Table I: MTBF = Gamma(1+1/beta)/alpha ==")
for (u, v), (m, thr, a, b, mtbf, pol) in TABLE_I.items():
    rep(f"Table I MTBF ({u},{v})", gamma(1 + 1 / b) / a, mtbf, tol_abs=0.006)


# ---------------------------------------------------------------- Queues
def erlang_c(lam, mu, p):
    """Eq (9) as printed."""
    rho = lam / (p * mu)
    a = p * rho
    top = a**p / (math.factorial(p) * (1 - rho))
    return top / (sum(a**j / math.factorial(j) for j in range(p)) + top)


def mmrq_paper(lam, mu, r, q):
    """Eqs (11)-(13) as printed."""
    rho = lam / (r * mu)
    pi0 = 1 / (sum((r * rho) ** j / math.factorial(j) for j in range(r + 1))
               + (r * rho) ** r / math.factorial(r) * sum(rho ** (j - r) for j in range(r + 1, q + 1)))
    piq = (r * rho) ** q / (math.factorial(r) * r ** (q - r)) * pi0
    NR = pi0 * (sum(j * (r * rho) ** j / math.factorial(j) for j in range(r + 1))
                + sum(j * (r * rho) ** j / (math.factorial(r) * r ** (j - r)) for j in range(r + 1, q + 1)))
    return pi0, piq, NR


def mmrq_ctmc(lam, mu, r, q):
    """Birth-death CTMC solved numerically (independent check)."""
    n = q + 1
    Q = np.zeros((n, n))
    for j in range(n):
        if j < q:
            Q[j, j + 1] = lam
        if j > 0:
            Q[j, j - 1] = min(j, r) * mu
        Q[j, j] = -Q[j].sum()
    A = np.vstack([Q.T, np.ones(n)])
    pi = np.linalg.lstsq(A, np.r_[np.zeros(n), 1], rcond=None)[0]
    return pi[0], pi[q], (np.arange(n) * pi).sum()


def mmp_ctmc_wait_prob(lam, mu, p, N=400):
    n = N + 1
    Q = np.zeros((n, n))
    for j in range(n):
        if j < N:
            Q[j, j + 1] = lam
        if j > 0:
            Q[j, j - 1] = min(j, p) * mu
        Q[j, j] = -Q[j].sum()
    A = np.vstack([Q.T, np.ones(n)])
    pi = np.linalg.lstsq(A, np.r_[np.zeros(n), 1], rcond=None)[0]
    return pi[p:].sum(), (np.maximum(np.arange(n) - p, 0) * pi).sum()


print("\n== Eqs (9)-(10) Erlang-C vs CTMC ==")
for lam, mu, p in [(200, 365, 1), (500, 365, 2), (900, 365, 3)]:
    pw, Lq = mmp_ctmc_wait_prob(lam, mu, p)
    rep(f"eq(9) pi_p lam={lam},mu={mu},p={p}", erlang_c(lam, mu, p), pw, tol_rel=1e-6)
    tp_formula = erlang_c(lam, mu, p) / (p * mu - lam) + 1 / mu
    rep(f"eq(10) t_p (Little) lam={lam},p={p}", tp_formula, Lq / lam + 1 / mu, tol_rel=1e-6)

print("\n== Eqs (11)-(13) M/M/r/q vs CTMC ==")
for lam, mu, r, q in [(30, 121.5, 1, 20), (100, 121.5, 1, 20), (150, 121.5, 2, 20), (300, 121.5, 2, 5)]:
    p0, pq, NR = mmrq_paper(lam, mu, r, q)
    c0, cq, cN = mmrq_ctmc(lam, mu, r, q)
    rep(f"eq(11) pi0 lam={lam},r={r},q={q}", p0, c0, tol_rel=1e-6)
    rep(f"eq(12) piq lam={lam},r={r},q={q}", pq, cq, tol_rel=1e-6)
    rep(f"eq(13) N_R lam={lam},r={r},q={q}", NR, cN, tol_rel=1e-6)
    # eq (14) uses N_R/lambda_r; Little's law with blocking needs lambda_r*(1-pi_q)
    rep(f"eq(14) sojourn N_R/lam vs N_R/(lam(1-piq)) lam={lam},q={q}", NR / lam, NR / (lam * (1 - pq)), tol_rel=1e-3)


# ---------------------------------------------------------------- Reliability (eq 15-17, 26)
def R_part(uv, t):
    m, thr, a, b, *_ = TABLE_I[uv]
    return math.exp(-((a * t) ** b))


def R_module(u, t, alpha_override=None):
    out = 1.0
    for (uu, v), rec in TABLE_I.items():
        if uu != u:
            continue
        a, b = rec[2], rec[3]
        if alpha_override and (uu, v) in alpha_override:
            a = alpha_override[(uu, v)]
        out *= math.exp(-((a * t) ** b))
    return out


def k_of_n(p, k, n):
    return sum(comb(n, l) * p**l * (1 - p) ** (n - l) for l in range(k, n + 1))


def R_LH(nvec, t, alpha_override=None, k=(1, 1, 1, 1)):
    return math.prod(k_of_n(R_module(u, t, alpha_override), k[u - 1], nvec[u - 1]) for u in range(1, 5))


print("\n== Module reliability at t=1 year ==")
for u in range(1, 5):
    print(f"   R_M,{u}(1y) = {R_module(u, 1.0):.5f}")

# Table VI / VII redundancy and R_LH columns, with t_MS and R_min of each case (Table V)
CASES = {  # case: (t_MS, alpha override, tableVI (n, R), tableVII (n, R))
    1: (1.0, None, ((2, 9, 3, 2), 0.951), ((2, 9, 3, 2), 0.951)),
    2: (1.0, None, ((2, 7, 2, 2), 0.910), ((2, 7, 2, 2), 0.910)),
    3: (1.0, None, ((3, 9, 3, 2), 0.975), ((3, 9, 3, 2), 0.975)),
    4: (0.5, None, ((2, 3, 2, 2), 0.980), ((2, 3, 2, 2), 0.980)),
    5: (1.5, None, ((5, 25, 4, 3), 0.952), ((5, 25, 4, 3), 0.952)),
    6: (1.0, None, ((2, 9, 3, 2), 0.951), ((3, 7, 3, 2), 0.953)),
    8: (1.0, None, ((2, 9, 3, 2), 0.951), ((3, 7, 3, 2), 0.953)),
    9: (1.0, None, ((3, 7, 3, 2), 0.953), ((4, 7, 3, 2), 0.957)),
    18: (1.0, {(2, 1): 0.095}, ((2, 2, 3, 2), 0.959), ((3, 2, 2, 2), 0.962)),
}
print("\n== R_LH(t_MS) eq (26) for the Table VI/VII redundancy vectors ==")
for c, (tms, ovr, t6, t7) in CASES.items():
    for tab, (n, Rp) in (("VI", t6), ("VII", t7)):
        rep(f"Table {tab} case {c} R_LH n={n} tMS={tms}", R_LH(n, tms, ovr), Rp, tol_abs=0.0015)


# ---------------------------------------------------------------- Minimum-mass redundancy
def min_mass_n(Rmin, tms, ovr=None, nmax=(8, 30, 8, 8)):
    Mu = [sum(rec[0] for (uu, v), rec in TABLE_I.items() if uu == u) for u in range(1, 5)]
    best = None
    for n in itertools.product(*[range(1, m + 1) for m in nmax]):
        if R_LH(n, tms, ovr) >= Rmin:
            mass = sum(n[i] * Mu[i] for i in range(4))
            if best is None or mass < best[0]:
                best = (mass, n, R_LH(n, tms, ovr))
    return best, Mu


print("\n== Is n=(2,9,3,2) the lightest redundancy meeting R_LH>=0.95? ==")
for label, Rmin, tms, ovr in [("case1", 0.95, 1.0, None), ("case2", 0.90, 1.0, None),
                              ("case3", 0.97, 1.0, None), ("case4", 0.95, 0.5, None),
                              ("case5", 0.95, 1.5, None), ("case18", 0.95, 1.0, {(2, 1): 0.095})]:
    (mass, n, R), Mu = min_mass_n(Rmin, tms, ovr)
    print(f"   {label}: lightest n={n}  R_LH={R:.4f}  module mass/hab={mass:.1f} kg")
print(f"   module masses per subsystem (kg): {[round(x, 1) for x in Mu]}")

# ---------------------------------------------------------------- Text arithmetic
print("\n== Arithmetic claims in the text ==")
rep("Downtime GA2 (1-0.999903)*8760 h", (1 - 0.999903) * 8760, 0.85, tol_abs=0.005)
rep("Downtime GA6 (1-0.999982)*8760 h", (1 - 0.999982) * 8760, 0.16, tol_abs=0.005)
rep("Cost 11 t * $3000/kg ($M)", 11000 * 3000 / 1e6, 33)
rep("Share (1499.95+55.33+24.68)/1586.97 %", (1499.95 + 55.33 + 24.68) / 1586.97 * 100, 98.9, tol_abs=0.05)
rep("Downtime A=0.9999 (h/yr)", (1 - 0.9999) * 8760, 0.9, tol_abs=0.05)
rep("Downtime A=0.99999 (min/yr)", (1 - 0.99999) * 8760 * 60, 5, tol_abs=0.5)
rep("Mass increase 0.9999->0.99999 (case 1) %", (1613573 / 1594997 - 1) * 100, 1.2, tol_abs=0.05)
rep("Case 18 n2 9->2 'saving' (9-2)/2 %", (9 - 2) / 2 * 100, 350)
rep("Case 18 n2 9->2 saving relative to 9: (9-2)/9 %", (9 - 2) / 9 * 100, 350)

T6 = {1: 1594997, 2: 1310133, 3: 1781946, 4: 1018546, 5: 3558987, 6: 1585260, 7: 1605671, 8: 1601680,
      9: 1690976, 10: 1617684, 11: 1595131, 12: 1595343, 13: 1652894, 14: 1576930, 15: 1582662,
      16: 3153655, 17: 1596100, 18: 1108362}
P6 = {1: 0.0, 2: -17.9, 3: 11.7, 4: -36.1, 5: 123.1, 6: -0.6, 7: 0.7, 8: 0.4, 9: 6.0, 10: 1.4, 11: 0.0,
      12: 0.0, 13: 3.6, 14: -1.1, 15: -0.8, 16: 97.7, 17: 0.1, 18: -30.5}
T7 = {1: 1613573, 2: 1346098, 3: 1782939, 4: 1054637, 5: 3559901, 6: 1633714, 7: 1683725, 8: 1703196,
      9: 1916227, 10: 1703799, 11: 1609554, 12: 1643430, 13: 1678445, 14: 1624749, 15: 1630524,
      16: 3199513, 17: 1644303, 18: 1156220}
P7 = {1: 0.0, 2: -16.6, 3: 10.5, 4: -34.6, 5: 120.6, 6: 1.2, 7: 4.3, 8: 5.6, 9: 18.8, 10: 5.6, 11: -0.2,
      12: 1.9, 13: 4.0, 14: 0.7, 15: 1.1, 16: 98.3, 17: 1.9, 18: -28.3}
print("\n== Table VI / VII Mass(%) column ==")
for T, P, name in ((T6, P6, "VI"), (T7, P7, "VII")):
    for c in T:
        rep(f"Table {name} case {c} mass %", (T[c] / T[1] - 1) * 100, P[c], tol_abs=0.051)
# Monotonicity: A=0.99999 solution must not be lighter than the A=0.9999 one for the same case
print("\n== Table VII mass >= Table VI mass for every case (higher availability target) ==")
for c in T6:
    flag = "OK" if T7[c] >= T6[c] else "VIOLATION"
    print(f"   case {c:2d}: VI={T6[c]:>9,}  VII={T7[c]:>9,}  diff={T7[c]-T6[c]:>8,}  {flag}")

if __name__ == "__main__":
    import json
    with open("tier1_results.json", "w") as fh:
        json.dump([dict(item=i, ours=float(o), paper=p, verdict=v) for i, o, p, v in rows], fh, indent=1)
    print(f"\n{sum(r[3]=='MATCH' for r in rows)} match, {sum(r[3]=='MISMATCH' for r in rows)} mismatch")
