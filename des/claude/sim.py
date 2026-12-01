"""Event-driven simulation of part (2,1) per des/SPEC.md (Claude's independent implementation).

Time unit: hours. One removed unit = one spare demand. Units are interchangeable, so shop queues are counters.
"""
import heapq
import math
from collections import deque

import numpy as np
from scipy.integrate import cumulative_trapezoid

HPY = 8760.0
P = dict(N=45, alpha=0.950 / HPY, beta=1.90, tau=1540.0, t_hr=4.8,
         mu_p=1 / 24.0, mu_r=0.333 / 24.0, q=20, t_ml=120.0)


class EquilibriumAge:
    """Sampler for initial age a ~ R(a)/int_0^tau R on [0, tau] (inverse CDF on a fine grid)."""

    def __init__(self, alpha, beta, tau, n=20001):
        self.a = np.linspace(0, tau, n)
        R = np.exp(-(alpha * self.a) ** beta)
        c = cumulative_trapezoid(R, self.a, initial=0)
        self.cdf = c / c[-1]

    def __call__(self, rng):
        return float(np.interp(rng.random(), self.cdf, self.a))


def residual_life(rng, alpha, beta, age):
    """Remaining life of a Weibull unit that has survived to `age` (exact conditional inversion)."""
    return ((alpha * age) ** beta + rng.exponential()) ** (1 / beta) / alpha - age


def run_one(rng, s, T, start, p=P, eq_sampler=None, tau=None, beta=None, alpha=None, track_rates=False):
    N = p["N"]; tau = p["tau"] if tau is None else tau
    beta = p["beta"] if beta is None else beta; alpha = p["alpha"] if alpha is None else alpha
    ev, seq = [], 0

    def push(t, kind, data=None):
        nonlocal seq
        heapq.heappush(ev, (t, seq, kind, data)); seq += 1

    def schedule_unit(pos, t0, age=0.0):
        life = residual_life(rng, alpha, beta, age)
        left = tau - age
        if life < left:
            push(t0 + life, "remove", (pos, "CM"))
        else:
            push(t0 + left, "remove", (pos, "PM"))

    for i in range(N):
        a0 = eq_sampler(rng) if start == "equilibrium" else 0.0
        schedule_unit(i, 0.0, a0)

    stock = s
    backorder = deque()
    down_since = [None] * N
    down_hours = 0.0
    n_cm = n_pm = demands = stockouts = 0
    waits = []
    ren_busy, ren_q = False, 0
    rep_busy, rep_q, in_shop, hold = False, 0, 0, 0

    def supply(t):
        nonlocal stock
        if backorder:
            pos, td = backorder.popleft()
            waits.append(t - td)
            push(t + p["t_hr"], "installed", pos)
        else:
            stock += 1

    def leo_admit(t):
        nonlocal rep_busy, rep_q, in_shop
        in_shop += 1
        if not rep_busy:
            rep_busy = True
            push(t + rng.exponential(1 / p["mu_r"]), "repaired")
        else:
            rep_q += 1

    while ev:
        t, _, kind, data = heapq.heappop(ev)
        if t > T:
            break
        if kind == "remove":
            pos, pol = data
            if pol == "CM":
                n_cm += 1
            else:
                n_pm += 1
            down_since[pos] = t
            demands += 1
            if stock > 0:
                stock -= 1
                waits.append(0.0)
                push(t + p["t_hr"], "installed", pos)
            else:
                stockouts += 1
                backorder.append((pos, t))
            if pol == "PM":
                if not ren_busy:
                    ren_busy = True
                    push(t + rng.exponential(1 / p["mu_p"]), "renewed")
                else:
                    ren_q += 1
            else:
                push(t + p["t_ml"], "at_leo")
        elif kind == "installed":
            pos = data
            down_hours += t - down_since[pos]
            down_since[pos] = None
            schedule_unit(pos, t, 0.0)
        elif kind == "renewed":
            supply(t)
            if ren_q > 0:
                ren_q -= 1
                push(t + rng.exponential(1 / p["mu_p"]), "renewed")
            else:
                ren_busy = False
        elif kind == "at_leo":
            if in_shop < p["q"]:
                leo_admit(t)
            else:
                hold += 1
        elif kind == "repaired":
            in_shop -= 1
            push(t + p["t_ml"], "at_moon")
            if rep_q > 0:
                rep_q -= 1
                push(t + rng.exponential(1 / p["mu_r"]), "repaired")
            else:
                rep_busy = False
            if hold > 0 and in_shop < p["q"]:
                hold -= 1
                leo_admit(t)
        elif kind == "at_moon":
            supply(t)

    for ds in down_since:
        if ds is not None:
            down_hours += T - ds
    filled = [w for w in waits]
    return dict(n_cm=n_cm, n_pm=n_pm, A=1 - down_hours / (N * T),
                frac_stockout=stockouts / demands if demands else float("nan"),
                mean_wait_h=float(np.mean(filled)) if filled else 0.0, demands=demands)


def run_case(s, T_years, start, R=2000, seed=0, **kw):
    rng = np.random.default_rng(seed)
    eq = EquilibriumAge(kw.get("alpha", P["alpha"]), kw.get("beta", P["beta"]), kw.get("tau", P["tau"])) \
        if start == "equilibrium" else None
    rows = [run_one(rng, s, T_years * HPY, start, eq_sampler=eq, **kw) for _ in range(R)]
    out = {}
    for k in ("n_cm", "n_pm", "A", "frac_stockout", "mean_wait_h"):
        x = np.array([r[k] for r in rows], float)
        x = x[~np.isnan(x)]
        out[k] = (x.mean(), 1.96 * x.std(ddof=1) / math.sqrt(len(x)))
    return out
