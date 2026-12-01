"""Tier 3: habitat availability model, eqs (4)-(23), for the baseline design.

Units: years. ASSUMED (not given numerically in the paper): PM intervals tau_uv. We scan a common
normalised interval x = tau/MTBF for all PM parts (Fig. 7 shows x between ~0.15 and ~0.97).
"""
import math

from scipy.integrate import quad
from scipy.special import comb, gamma
from scipy.stats import poisson

from data import BASE, TABLE_I

HOURS = 8760.0


def mtbf(uv):
    a, b = TABLE_I[uv][2], TABLE_I[uv][3]
    return gamma(1 + 1 / b) / a


def R(uv, t):
    a, b = TABLE_I[uv][2], TABLE_I[uv][3]
    return math.exp(-((a * t) ** b))


def erlang_c(lam, mu, p):
    rho = lam / (p * mu)
    if rho >= 1:
        return None
    a = p * rho
    top = a**p / (math.factorial(p) * (1 - rho))
    return top / (sum(a**j / math.factorial(j) for j in range(p)) + top)


def mmrq(lam, mu, r, q):
    rho = lam / (r * mu)
    pi0 = 1 / (sum((r * rho) ** j / math.factorial(j) for j in range(r + 1))
               + (r * rho) ** r / math.factorial(r) * sum(rho ** (j - r) for j in range(r + 1, q + 1)))
    piq = (r * rho) ** q / (math.factorial(r) * r ** (q - r)) * pi0
    NR = pi0 * (sum(j * (r * rho) ** j / math.factorial(j) for j in range(r + 1))
                + sum(j * (r * rho) ** j / (math.factorial(r) * r ** (j - r)) for j in range(r + 1, q + 1)))
    return pi0, piq, NR


def availability(n, s, x_pm, r=1, p=1, b=BASE["b"], P=BASE, stockout="paper", tau=None):
    """Return A_LH (eq 23) and diagnostics. stockout='paper' uses P{D>s} (eq 19);
    'corrected' uses P{D>=s} (PASTA fill rate for an (s-1,s) Poisson base-stock)."""
    info = {}
    taus, lp, lr, MTBR = {}, {}, {}, {}
    for uv, rec in TABLE_I.items():
        nu = n[uv[0] - 1]
        if rec[5] == "PM":
            t = tau[uv] if tau else x_pm * mtbf(uv)
            M = quad(lambda z: R(uv, z), 0, t)[0]
            lp[uv] = b * nu * R(uv, t) / M          # eq (5)
            lr[uv] = b * nu * (1 - R(uv, t)) / M    # eq (6)
        else:                                        # CM: tau = B (infinite), eq (28)
            t, M = math.inf, mtbf(uv)
            lp[uv], lr[uv] = 0.0, b * nu / M
        taus[uv], MTBR[uv] = t, M                    # eq (4)
    lam_p, lam_r = sum(lp.values()), sum(lr.values())          # eqs (7)-(8)
    pi_p = erlang_c(lam_p, P["mu_p"], p) if lam_p > 0 else 0.0  # eq (9)
    if pi_p is None or lam_r >= r * P["mu_r"]:
        return None, {"unstable": True}
    t_p = pi_p / (p * P["mu_p"] - lam_p) + 1 / P["mu_p"]         # eq (10)
    _, piq, NR = mmrq(lam_r, P["mu_r"], r, P["q"])               # eqs (11)-(13)
    t_r = NR / lam_r + 2 * P["t_ML"]                              # eq (14)
    A_mod = {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}
    for uv, rec in TABLE_I.items():
        # CM part: tau = inf so R(tau) = 0 and t_ATT = t_r (bug found by Codex round 3; was 1.0 before)
        Rt = 0.0 if rec[5] == "CM" else R(uv, taus[uv])
        t_att = Rt * t_p + (1 - Rt) * t_r                         # eq (18)
        mean = (lr[uv] + lp[uv]) * t_att
        suv = s.get(uv, 0)
        if stockout == "paper":
            pst = 1 - poisson.cdf(suv, mean)                      # eq (19): P{D > s}
        else:
            pst = 1 - poisson.cdf(suv - 1, mean) if suv > 0 else 1.0  # P{D >= s}
        t_dt = rec[1] / HOURS + t_att * pst                       # eq (20)
        A_uv = MTBR[uv] / (MTBR[uv] + t_dt)                       # eq (21)
        A_mod[uv[0]] *= A_uv                                      # eq (22)
    A = 1.0
    for u in range(1, 5):
        Am, nu, ku = A_mod[u], n[u - 1], BASE["k"][u - 1]
        A *= sum(comb(nu, l) * Am**l * (1 - Am) ** (nu - l) for l in range(ku, nu + 1))  # eq (23)
    info.update(lam_p=lam_p, lam_r=lam_r, t_p_h=t_p * HOURS, t_r_days=t_r * 365, pi_q=piq,
                rho_p=lam_p / (p * P["mu_p"]), rho_r=lam_r / (r * P["mu_r"]), A_mod=A_mod)
    return A, info


if __name__ == "__main__":
    n = (2, 9, 3, 2)
    print("Baseline n=(2,9,3,2), r=p=1, b=5, s=0 everywhere (Table VI case 1 has total s=0)\n")
    print(f"{'x=tau/MTBF':>10s} {'lam_p':>7s} {'lam_r':>6s} {'rho_p':>6s} {'rho_r':>6s} {'t_p(h)':>7s} "
          f"{'t_r(d)':>7s} {'A_LH paper eq19':>16s} {'A_LH corrected':>15s}")
    for x in (0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 0.9):
        A, i = availability(n, {}, x)
        Ac, _ = availability(n, {}, x, stockout="corrected")
        if A is None:
            print(f"{x:10.2f}  unstable queue")
            continue
        print(f"{x:10.2f} {i['lam_p']:7.1f} {i['lam_r']:6.1f} {i['rho_p']:6.3f} {i['rho_r']:6.3f} "
              f"{i['t_p_h']:7.2f} {i['t_r_days']:7.2f} {A:16.6f} {Ac:15.6f}")
    print("\nPaper: Pareto f1 in [0.99988, 1.0]; Table VI design must reach A_LH = 0.9999 with total s = 0.")
