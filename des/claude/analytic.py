"""Paper eqs (4)-(21) applied to part (2,1) alone, with only its own load on both shops (des/SPEC.md §6)."""
import math

from scipy.integrate import quad
from scipy.stats import poisson

HPY = 8760.0
N, ALPHA, BETA, TAU_H, T_HR = 45, 0.950, 1.90, 1540.0, 4.8
MU_P, MU_R, Q, T_ML = 365.0, 0.333 * 365, 20, 5 / 365  # per year / years


def analytic(s, T_years, tau_h=TAU_H):
    tau = tau_h / HPY
    R = lambda t: math.exp(-(ALPHA * t) ** BETA)
    M = quad(R, 0, tau)[0]                                   # eq (4) MTBR, years
    Rt = R(tau)
    lam_p, lam_r = N * Rt / M, N * (1 - Rt) / M              # eqs (5)-(6), per year (fleet of N)
    rho_p = lam_p / MU_P                                     # eq (9) with p = 1: Erlang-C = rho
    t_p = rho_p / (MU_P - lam_p) + 1 / MU_P                  # eq (10)
    rho = lam_r / MU_R                                       # eqs (11)-(13), r = 1
    pi0 = 1 / (sum(rho ** j for j in range(Q + 1)))
    NR = pi0 * sum(j * rho ** j for j in range(Q + 1))
    piq = rho ** Q * pi0
    t_r = NR / lam_r + 2 * T_ML                              # eq (14) as printed
    t_att = Rt * t_p + (1 - Rt) * t_r                        # eq (18)
    mean = (lam_r + lam_p) * t_att                           # eq (19) Poisson mean (fleet), primary reading
    out = dict(lam_p=lam_p, lam_r=lam_r, n_cm=lam_r * T_years, n_pm=lam_p * T_years,
               t_p_h=t_p * HPY, t_r_h=t_r * HPY, t_att_h=t_att * HPY, pois_mean=mean, pi_q=piq)
    for tag, pst in (("paper", poisson.sf(s, mean)),                         # P{D > s}
                     ("geq", 1.0 if s == 0 else poisson.sf(s - 1, mean))):   # P{D >= s}
        t_dt = T_HR / HPY + t_att * pst                      # eq (20)
        out[f"P_stockout_{tag}"] = pst
        out[f"A_{tag}"] = M / (M + t_dt)                     # eq (21)
    return out
