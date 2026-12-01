"""Paper eqs (4)-(23): habitat availability with shared renewal (Moon) and repair (LEO) shops.

Follows verify/tier3_availability.py line for line, with every input explicit (policy, k, alpha/beta per part,
t_HR override, part subset). Time unit: years.
"""
import math

from scipy.integrate import quad
from scipy.special import comb, gamma
from scipy.stats import poisson

from .data import BASE, HOURS, POLICY_R12, TABLE_I

DEFAULTS = dict(t_MS=1.0, n=(2, 9, 3, 2), k=(1, 1, 1, 1), b=5, policy=None, tau=None, s=None,
                r=1, p=1, stockout="paper", alpha_scale=1.0, alpha_uv=None, beta_uv=None,
                t_HR_override=None, parts=None)


def _norm(design):
    d = dict(DEFAULTS)
    d.update(design)
    from .reference import load_reference          # BASELINE tau (reconstructed) as the default
    d["policy"] = {**POLICY_R12, **(d["policy"] or {})}
    d["tau"] = {**load_reference("BASELINE")["tau"], **(d["tau"] or {})}
    d["s"] = d["s"] or {}
    d["alpha_uv"] = d["alpha_uv"] or {}
    d["beta_uv"] = d["beta_uv"] or {}
    d["parts"] = list(TABLE_I) if d["parts"] is None else [tuple(uv) for uv in d["parts"]]
    return d


def part_params(d, uv):
    """(alpha /year, beta, t_HR hours) after per-part overrides and alpha_scale."""
    a = d["alpha_uv"].get(uv, TABLE_I[uv][2]) * d["alpha_scale"]
    be = d["beta_uv"].get(uv, TABLE_I[uv][3])
    thr = TABLE_I[uv][1] if d["t_HR_override"] is None else d["t_HR_override"]
    return a, be, thr


def erlang_c(lam, mu, p):
    rho = lam / (p * mu)
    if rho >= 1:
        return None
    a = p * rho
    top = a ** p / (math.factorial(p) * (1 - rho))
    return top / (sum(a ** j / math.factorial(j) for j in range(p)) + top)


def mmrq(lam, mu, r, q):
    rho = lam / (r * mu)
    pi0 = 1 / (sum((r * rho) ** j / math.factorial(j) for j in range(r + 1))
               + (r * rho) ** r / math.factorial(r) * sum(rho ** (j - r) for j in range(r + 1, q + 1)))
    piq = (r * rho) ** q / (math.factorial(r) * r ** (q - r)) * pi0
    NR = pi0 * (sum(j * (r * rho) ** j / math.factorial(j) for j in range(r + 1))
                + sum(j * (r * rho) ** j / (math.factorial(r) * r ** (j - r)) for j in range(r + 1, q + 1)))
    return pi0, piq, NR


def evaluate(design):
    d = _norm(design)
    n, k, b, P = d["n"], d["k"], d["b"], BASE
    lp, lr, MTBR, Rt = {}, {}, {}, {}
    for uv in d["parts"]:
        a, be, _ = part_params(d, uv)
        nu = n[uv[0] - 1]
        if d["policy"][uv] == "PM":
            t = d["tau"][uv]
            Rf = lambda z, a=a, be=be: math.exp(-((a * z) ** be))
            M = quad(Rf, 0, t)[0]
            Rt[uv] = Rf(t)
            lp[uv] = b * nu * Rt[uv] / M                 # eq (5)
            lr[uv] = b * nu * (1 - Rt[uv]) / M           # eq (6)
        else:                                            # CM: tau = infinity, R(tau) = 0
            M = gamma(1 + 1 / be) / a
            Rt[uv], lp[uv], lr[uv] = 0.0, 0.0, b * nu / M
        MTBR[uv] = M                                     # eq (4)
    lam_p, lam_r = sum(lp.values()), sum(lr.values())    # eqs (7)-(8)
    out = dict(lam_p=lam_p, lam_r=lam_r, lam_p_uv=lp, lam_r_uv=lr,
               rho_p=lam_p / (d["p"] * P["mu_p"]), rho_r=lam_r / (d["r"] * P["mu_r"]),
               exp_cm={uv: lr[uv] * d["t_MS"] for uv in lr}, exp_pm={uv: lp[uv] * d["t_MS"] for uv in lp},
               A_LH=None, A_mod=None, A_part=None, t_p_h=None, t_r_days=None, pi_q=None,
               unstable=False, overloaded=[])
    pi_p = erlang_c(lam_p, P["mu_p"], d["p"]) if lam_p > 0 else 0.0     # eq (9)
    if pi_p is None:
        out["overloaded"].append("renewal")
    if lam_r >= d["r"] * P["mu_r"]:
        out["overloaded"].append("repair")
    if out["overloaded"]:
        out["unstable"] = True
        return out
    t_p = pi_p / (d["p"] * P["mu_p"] - lam_p) + 1 / P["mu_p"]           # eq (10)
    _, piq, NR = mmrq(lam_r, P["mu_r"], d["r"], P["q"])                 # eqs (11)-(13)
    t_r = NR / lam_r + 2 * P["t_ML"]                                    # eq (14)
    A_mod, A_part = {u: 1.0 for u in range(1, 5)}, {}
    for uv in d["parts"]:
        _, _, thr = part_params(d, uv)
        t_att = Rt[uv] * t_p + (1 - Rt[uv]) * t_r                       # eq (18)
        mean = (lr[uv] + lp[uv]) * t_att
        s = d["s"].get(uv, 0)
        if d["stockout"] == "paper":
            pst = 1 - poisson.cdf(s, mean)                              # eq (19): P{D > s}
        else:
            pst = 1 - poisson.cdf(s - 1, mean) if s > 0 else 1.0        # P{D >= s}
        t_dt = thr / HOURS + t_att * pst                                # eq (20)
        A_part[uv] = MTBR[uv] / (MTBR[uv] + t_dt)                       # eq (21)
        A_mod[uv[0]] *= A_part[uv]                                      # eq (22)
    A = 1.0
    for u in range(1, 5):
        Am, nu, ku = A_mod[u], n[u - 1], k[u - 1]
        A *= sum(comb(nu, l) * Am ** l * (1 - Am) ** (nu - l) for l in range(ku, nu + 1))  # eq (23)
    out.update(A_LH=A, A_mod=A_mod, A_part=A_part, t_p_h=t_p * HOURS, t_r_days=t_r * 365, pi_q=piq)
    return out
