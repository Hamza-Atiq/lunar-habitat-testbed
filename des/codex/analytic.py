"""Paper equations (4)-(21), specialized to part (2,1) and p=r=1.

Equations (15)-(17) concern full-system reliability and are not used in this
single-part availability comparison. No other part contributes queue load.
Rates use years; reported durations use hours. Eq (14) is retained literally,
NR/lambda_r, not corrected for admission probability in the finite queue.
"""
import csv
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.stats import poisson


def calculate(s, T_years):
    tau = 1540 / 8760
    survival = np.exp(-(.950 * tau) ** 1.90)
    M = quad(lambda t: np.exp(-(.950 * t) ** 1.90), 0, tau,
             epsabs=1e-13)[0]  # (4)
    lp, lr = 45 * survival / M, 45 * (1 - survival) / M  # (5)-(8)
    rho_p = lp / 365
    pi_p = rho_p  # Erlang C (9), p=1
    tp = pi_p / (365 - lp) + 1 / 365  # (10)
    rho_r = lr / (.333 * 365)
    weights = rho_r ** np.arange(21)
    probs = weights / weights.sum()  # (11)-(12), r=1
    nr = float(np.dot(np.arange(21), probs))  # (13)
    tr = nr / lr + 2 * 5 / 365  # (14)
    att = survival * tp + (1 - survival) * tr  # (18)
    result = dict(s=s, T_years=T_years, M_h=M * 8760, R_tau=survival,
                  lambda_p_year=lp, lambda_r_year=lr, rho_p=rho_p, rho_r=rho_r,
                  pi_p=pi_p, pi_0=probs[0], pi_q=probs[-1], NR=nr,
                  t_p_h=tp * 8760, t_r_h=tr * 8760, t_ATT_h=att * 8760,
                  n_cm=lr * T_years, n_pm=lp * T_years)
    for reading, mean in [('fleet', (lp + lr) * att),
                          ('position', (lp + lr) / 45 * att)]:
        result['poisson_mean_' + reading] = mean
        for tail, cutoff in [('gt', s), ('ge', s - 1)]:
            probability = poisson.sf(cutoff, mean)  # (19), both boundaries
            dt = 4.8 / 8760 + att * probability  # (20)
            result[f'p_{tail}_{reading}'] = probability
            result[f't_DT_{tail}_{reading}_h'] = dt * 8760
            result[f'A_{tail}_{reading}'] = M / (M + dt)  # (21)
    return result


def write_csv(path=None):
    path = Path(path) if path else Path(__file__).with_name('analytic.csv')
    rows = [calculate(s, t) for s in (0, 1, 2) for t in (.5, 1., 1.5)]
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == '__main__':
    write_csv()
