"""Independent heap-based closed-fleet DES. All internal times are hours."""
from collections import deque
from dataclasses import dataclass
import heapq
import math
import numpy as np


@dataclass(frozen=True)
class Config:
    n: int = 45
    alpha: float = 0.950  # per year
    beta: float = 1.90
    tau: float = 1540.0
    hr: float = 4.8
    mu_p: float = 1 / 24
    mu_r: float = .333 / 24
    transit: float = 120.0
    q: int = 20


def simulate(s, horizon, start, seed, c=Config(), audit=False):
    """Return one replication; waits include only demands allocated a spare by T.

    A serial insertion counter breaks event-time ties. Each service starts when
    its server becomes free. Unlimited parallel hands-on replacements/transports.
    Parts are interchangeable, so queues track positions only for backorders.
    """
    if s < 0 or horizon <= 0 or start not in ('new', 'equilibrium') or c.q < 1:
        raise ValueError('Invalid initial state, horizon, or repair capacity')
    rng = np.random.default_rng(seed)
    events, backorders = [], deque()
    stock, serial = s, 0
    pm_count = cm_count = stockouts = filled = 0
    down = np.full(c.n, np.nan)
    downtime = wait_sum = 0.0
    renewal = repair = external = transport = installing = 0
    max_external = max_repair = 0

    def schedule(t, kind, pos=-1):
        nonlocal serial
        serial += 1
        heapq.heappush(events, (t, serial, kind, pos))

    def operating(t, pos, age=0.0):
        # Inversion of cumulative hazard conditional on surviving initial age.
        alpha = c.alpha / 8760
        life = ((alpha * age) ** c.beta + rng.exponential()) ** (1 / c.beta) / alpha
        schedule(t + min(life, c.tau) - age,
                 'cm' if life < c.tau else 'pm', pos)

    def allocate(t, pos, requested):
        nonlocal wait_sum, filled, installing
        wait_sum += t - requested
        filled += 1
        installing += 1
        schedule(t + c.hr, 'up', pos)

    def return_part(t):
        nonlocal stock
        if backorders:
            pos, requested = backorders.popleft()
            allocate(t, pos, requested)
        else:
            stock += 1

    for pos in range(c.n):
        age = 0.0
        if start == 'equilibrium':
            if not math.isfinite(c.tau):
                raise ValueError('Equilibrium initialization requires finite tau')
            # Exact rejection sampling: uniform envelope for g(a) proportional R(a).
            while True:
                age = rng.uniform(0, c.tau)
                if rng.random() < math.exp(-(c.alpha * age / 8760) ** c.beta):
                    break
        operating(0, pos, age)

    while events and events[0][0] <= horizon:
        t, _, kind, pos = heapq.heappop(events)
        if kind in ('cm', 'pm'):
            assert math.isnan(down[pos])
            down[pos] = t
            if stock:
                stock -= 1
                allocate(t, pos, t)
            else:
                stockouts += 1
                backorders.append((pos, t))
            if kind == 'pm':
                pm_count += 1
                renewal += 1
                if renewal == 1:
                    schedule(t + rng.exponential(1 / c.mu_p), 'renewed')
            else:
                cm_count += 1
                transport += 1
                schedule(t + c.transit, 'leo')
        elif kind == 'up':
            downtime += t - down[pos]
            down[pos] = np.nan
            installing -= 1
            operating(t, pos)
        elif kind == 'renewed':
            renewal -= 1
            return_part(t)
            if renewal:
                schedule(t + rng.exponential(1 / c.mu_p), 'renewed')
        elif kind == 'leo':
            transport -= 1
            if repair == c.q:
                external += 1
            else:
                repair += 1
                if repair == 1:
                    schedule(t + rng.exponential(1 / c.mu_r), 'repaired')
        elif kind == 'repaired':
            repair -= 1
            if external:
                external -= 1
                repair += 1
            if repair:
                schedule(t + rng.exponential(1 / c.mu_r), 'repaired')
            transport += 1
            schedule(t + c.transit, 'returned')
        elif kind == 'returned':
            transport -= 1
            return_part(t)
        max_external = max(max_external, external)
        max_repair = max(max_repair, repair)
        if audit:
            up = int(np.isnan(down).sum())
            assert up + installing + stock + renewal + repair + external + transport == c.n + s
            assert len(backorders) + installing + up == c.n
            assert 0 <= repair <= c.q and stock >= 0
            assert not (stock and backorders)

    downtime += float(np.nansum(horizon - down))
    demands = cm_count + pm_count
    return dict(n_cm=cm_count, n_pm=pm_count, A=1 - downtime / (c.n * horizon),
                frac_stockout=stockouts / demands if demands else 0.0,
                mean_wait_h=wait_sum / filled if filled else 0.0,
                filled=filled, unfilled=len(backorders), max_external=max_external,
                max_repair=max_repair)


def mm1_sojourn(seed, arrivals=200000, warmup=10000, lam=200., mu=365.):
    """Standalone event-driven FCFS queue, with times in years (V2).

    Recursion jumps between arrival/departure events, never time steps.
    """
    rng = np.random.default_rng(seed)
    t = departure = total = 0.0
    for i in range(arrivals + warmup):
        t += rng.exponential(1 / lam)
        departure = max(t, departure) + rng.exponential(1 / mu)
        if i >= warmup:
            total += departure - t
    return total / arrivals
