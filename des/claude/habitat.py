"""Whole-habitat discrete-event simulation per des/SPEC_HABITAT.md (Claude's implementation).

Time unit: hours. Event heap ordered by (time, insertion seq). States are evaluated once per same-time batch.
"""
import heapq
import math
from collections import deque

import numpy as np
from scipy.integrate import cumulative_trapezoid

from engine1.data import HOURS, TABLE_I, parse_uv, uv_key
from engine1.model import _norm, part_params
from des.claude.shops import Shop

MU_P, MU_R, Q_CAP, T_ML, BIN = 1 / 24.0, 0.333 / 24.0, 20, 120.0, 168.0
ISO = {(2, 1), (3, 4)}
STAGGERS = ("SYNC", "STAG-U", "STAG-H", "STAG-R")


def _tuple_keys(design):
    d = dict(design)
    for f in ("policy", "tau", "s", "alpha_uv", "beta_uv"):
        if d.get(f):
            d[f] = {(parse_uv(k) if isinstance(k, str) else tuple(k)): v for k, v in d[f].items()}
    if d.get("parts") is not None:
        d["parts"] = [parse_uv(k) if isinstance(k, str) else tuple(k) for k in d["parts"]]
    for f in ("n", "k"):
        if d.get(f) is not None:
            d[f] = tuple(d[f])
    return _norm({k: v for k, v in d.items() if not k.startswith("_")})


_EQ_CACHE = {}


def _eq_sampler(a_h, be, tau_h):
    """Cached: the inverse-CDF grid depends only on (alpha, beta, tau), not on the replication."""
    key = (a_h, be, tau_h)
    if key not in _EQ_CACHE:
        _EQ_CACHE[key] = _EqAge(a_h, be, tau_h)
    return _EQ_CACHE[key]


class _EqAge:
    """Inverse-CDF sampler of the stationary age density R(a)/int R on [0, tau] (tau = inf: up to R ~ e^-30)."""

    def __init__(self, a_h, be, tau_h):
        top = tau_h if math.isfinite(tau_h) else (30.0 ** (1 / be)) / a_h
        self.x = np.linspace(0.0, top, 20001)
        c = cumulative_trapezoid(np.exp(-(a_h * self.x) ** be), self.x, initial=0.0)
        self.cdf = c / c[-1]

    def __call__(self, rng):
        return float(np.interp(rng.random(), self.cdf, self.x))


def run_habitat(design, start, T_h_list, rng, *, stagger_policy="SYNC", stagger_scope="all", warmup_h=0.0,
                aging="calendar", weekly=True, trace=None, life_override=None, snapshot_h=None):
    if stagger_policy not in STAGGERS or stagger_scope not in ("all", "iso") or start not in ("NEW", "EQ-AGE"):
        raise ValueError("bad start/stagger_policy/stagger_scope")
    if start == "EQ-AGE" and stagger_policy != "SYNC":
        raise ValueError("EQ-AGE is only defined with stagger_policy='SYNC'")
    if any(float(T) != int(T) for T in T_h_list):
        raise ValueError("T_h must be integral hours")
    sim = _Sim(_tuple_keys(design), start, sorted(int(T) for T in T_h_list), rng, stagger_policy,
               stagger_scope, float(warmup_h), aging, weekly, trace, life_override, snapshot_h)
    sim.run()
    return {"by_T": sim.windows, "meta": dict(start=start, stagger_policy=stagger_policy,
                                              stagger_scope=stagger_scope, warmup_h=warmup_h, aging=aging,
                                              T_h_list=list(T_h_list))}


class _Sim:
    def __init__(self, d, start, Ts, rng, stag, scope, W, aging, weekly, trace, life_override, snap):
        self.d, self.rng, self.W, self.Ts, self.aging = d, rng, W, Ts, aging
        self.weekly_on, self.trace, self.life_override, self.snap = weekly, trace, life_override, snap
        self.b, self.n, self.k = d["b"], d["n"], d["k"]
        self.parts = [uv for uv in TABLE_I if uv in set(d["parts"])]
        self.keys = [uv_key(uv) for uv in self.parts]
        # per-part parameters (per hour)
        self.par = {}
        for uv in self.parts:
            a, be, thr = part_params(d, uv)
            tau = d["tau"][uv] * HOURS if d["policy"][uv] == "PM" else math.inf
            self.par[uv] = (a / HOURS, be, thr, tau)
        # structure: positions in (h, u, m, v) order; modules indexed by (h, u, m)
        self.pos_uv, self.pos_mod, self.pos_hm = [], [], []
        self.mod_of = {}
        self.mod_u, self.mod_h, self.mod_pos = [], [], []
        for h in range(self.b):
            for u in range(1, 5):
                for m in range(self.n[u - 1]):
                    mid = len(self.mod_u)
                    self.mod_of[(h, u, m)] = mid
                    self.mod_u.append(u); self.mod_h.append(h); self.mod_pos.append([])
                    for uv in self.parts:
                        if uv[0] == u:
                            self.mod_pos[mid].append(len(self.pos_uv))
                            self.pos_uv.append(uv); self.pos_mod.append(mid); self.pos_hm.append((h, m))
        NP, NM = len(self.pos_uv), len(self.mod_u)
        self.N_uv = {uv: sum(1 for x in self.pos_uv if x == uv) for uv in self.parts}
        self.n_mod_u = {u: self.b * self.n[u - 1] for u in range(1, 5)}
        # dynamic state
        self.up = [True] * NP
        self.gen = [0] * NP
        self.inst_t = [0.0] * NP
        self.paused_total = [0.0] * NP
        self.pause_start = [None] * NP
        self.remaining = [None] * NP
        self.removal = [None] * NP          # (time, kind, adv) of the pending removal
        self.mod_down = [0] * NM
        self.mod_up = [True] * NM
        self.sub_up_n = {(h, u): self.n[u - 1] for h in range(self.b) for u in range(1, 5)}
        self.hab_up = [True] * self.b
        self.sub_up = {(h, u): True for h in range(self.b) for u in range(1, 5)}
        self.mod_up_n = dict(self.n_mod_u)
        self.pos_down_n = {uv: 0 for uv in self.parts}
        self.stock = {uv: int(d["s"].get(uv, 0)) for uv in self.parts}
        self.backorders = {uv: deque() for uv in self.parts}
        self.renew = Shop(d["p"], MU_P)
        self.repair = Shop(d["r"], MU_R, Q_CAP)
        self.ext = deque()
        self.ev, self.seq = [], 0
        self.touched = set()
        # stagger thresholds for original units
        self.theta0 = [None] * NP
        if stag != "SYNC":
            for uv in self.parts:
                tau = self.par[uv][3]
                if not math.isfinite(tau) or (scope == "iso" and uv not in ISO):
                    continue
                idx = [i for i in range(NP) if self.pos_uv[i] == uv]
                if stag == "STAG-U":
                    order = sorted(idx, key=lambda i: (self.pos_hm[i][1], self.pos_hm[i][0]))
                    for j, i in enumerate(order, 1):
                        self.theta0[i] = tau * j / len(order)
                elif stag == "STAG-H":
                    for i in idx:
                        self.theta0[i] = tau * (self.pos_hm[i][0] + 1) / self.b
        self.stag = stag
        self.scope = scope
        self._init_accumulators()
        # initial units, storage order: age, STAG-R threshold, lifetime
        eq = {}
        for i in range(NP):
            uv = self.pos_uv[i]
            a_h, be, thr, tau = self.par[uv]
            age = 0.0
            if start == "EQ-AGE":
                if uv not in eq:
                    eq[uv] = _eq_sampler(a_h, be, tau)
                age = eq[uv](rng)
            if stag == "STAG-R" and math.isfinite(tau) and (scope == "all" or uv in ISO):
                self.theta0[i] = tau * (1.0 - rng.random())
            self.inst_t[i] = -age
            theta = self.theta0[i] if self.theta0[i] is not None else tau
            if self.life_override is not None:
                rest = self.life_override(uv, rng)
            else:
                rest = ((a_h * age) ** be + rng.exponential()) ** (1 / be) / a_h - age
            to_theta = theta - age
            adv = self.theta0[i] is not None and theta < tau
            if rest < to_theta:
                self._sched_removal(i, rest, "CM", False)
            else:
                self._sched_removal(i, max(to_theta, 0.0), "PM", adv)

    # ------------------------------------------------------------------ helpers
    def push(self, t, kind, data):
        heapq.heappush(self.ev, (t, self.seq, kind, data)); self.seq += 1

    def _sched_removal(self, i, t, kind, adv):
        self.gen[i] += 1
        self.removal[i] = (t, kind, adv)
        self.push(t, "remove", (i, self.gen[i]))

    def _tr(self, t, kind, uv=None, pos=None, stock=None, hab=None):
        if self.trace is not None:
            self.trace.append((t, kind, uv_key(uv) if uv else None, pos, stock, hab))

    def _in(self, t):
        return t >= self.W

    def _new_life(self, uv):
        a_h, be, _, _ = self.par[uv]
        if self.life_override is not None:
            return self.life_override(uv, self.rng)
        return self.rng.exponential() ** (1 / be) / a_h

    # ------------------------------------------------------------------ accumulators
    def _init_accumulators(self):
        z = {uv: 0 for uv in self.parts}
        self.t_int = 0.0
        self.started = self.W == 0.0
        self.acc = dict(hab_up=[0.0] * self.b, all_up=0.0, hab_down=0.0,
                        sub_up={(h, u): 0.0 for h in range(self.b) for u in range(1, 5)},
                        mod_up={u: 0.0 for u in range(1, 5)}, pos_down={uv: 0.0 for uv in self.parts},
                        stock={uv: 0.0 for uv in self.parts})
        self.cnt = dict(n_cm=dict(z), n_pm=dict(z), adv=dict(z), demands=dict(z), stockouts=dict(z))
        self.hab_outages = 0
        self.renew_peak = self.repair_peak = 0
        self.waits = []          # (fill_t, dem_t, uv, wait)
        self.crew = []           # (start_t, thr)
        self.ext_exits = []      # (exit_t, wait)
        self.bins = []           # per bin: [width, hab_mean_area, {u: area}, renew_area, repair_area]
        self.windows = {}
        self.snaps = []          # (t, hab_up list, {u: frac})
        self.next_snap = self.W if self.snap else math.inf

    def _start_measure(self):
        self.started = True
        self.renew.reset_accumulators(self.W)
        self.repair.reset_accumulators(self.W)
        self.renew_peak, self.repair_peak = self.renew.n_in_system, self.repair.n_in_system

    def _integrate(self, t):
        if t <= self.t_int:
            return
        if not self.started:
            if t < self.W:
                self.t_int = t
                return
            self.t_int = self.W
            self._start_measure()
        while self.t_int < t:
            rel = self.t_int - self.W
            bi = int(rel // BIN)
            edge = self.W + (bi + 1) * BIN
            t1 = min(t, edge)
            dt = t1 - self.t_int
            a = self.acc
            nup = 0
            for h in range(self.b):
                if self.hab_up[h]:
                    a["hab_up"][h] += dt; nup += 1
                else:
                    a["hab_down"] += dt
            if nup == self.b:
                a["all_up"] += dt
            for key, v in self.sub_up.items():
                if v:
                    a["sub_up"][key] += dt
            for u in range(1, 5):
                a["mod_up"][u] += dt * self.mod_up_n[u]
            for uv in self.parts:
                a["pos_down"][uv] += dt * self.pos_down_n[uv]
                a["stock"][uv] += dt * self.stock[uv]
            if self.weekly_on:
                while len(self.bins) <= bi:
                    self.bins.append([0.0, 0.0, {u: 0.0 for u in range(1, 5)}, 0.0, 0.0])
                B = self.bins[bi]
                B[0] += dt
                B[1] += dt * nup / self.b
                for u in range(1, 5):
                    B[2][u] += dt * self.mod_up_n[u] / self.n_mod_u[u]
                B[3] += dt * self.renew.n_in_system
                B[4] += dt * self.repair.n_in_system
            self.t_int = t1

    # ------------------------------------------------------------------ events
    def _remove(self, t, i):
        uv = self.pos_uv[i]
        _, kind, adv = self.removal[i]
        self.removal[i] = None
        self.up[i] = False
        self.pos_down_n[uv] += 1
        self.mod_down[self.pos_mod[i]] += 1
        self.touched.add(self.pos_mod[i])
        if self.pause_start[i] is not None:       # operating aging: close an open pause
            self.paused_total[i] += t - self.pause_start[i]; self.pause_start[i] = None
        c = self.cnt
        if self._in(t):
            c["n_cm" if kind == "CM" else "n_pm"][uv] += 1
            if adv and kind == "PM":
                c["adv"][uv] += 1
            c["demands"][uv] += 1
        self._tr(t, "remove_" + kind, uv, i, self.stock[uv])
        if self.stock[uv] > 0:
            self.stock[uv] -= 1
            self._fill(t, t, uv, i)
        else:
            if self._in(t):
                c["stockouts"][uv] += 1
            self.backorders[uv].append((t, i))
            self._tr(t, "backorder", uv, i, self.stock[uv])
        if kind == "PM":
            r = self.renew.arrive(t, uv, self.rng)
            if r:
                self.push(r[0], "renew_done", r[1])
        else:
            self.push(t + T_ML, "arrive_leo", uv)

    def _fill(self, t, dem_t, uv, i):
        thr = self.par[uv][2]
        self.waits.append((t, dem_t, uv, t - dem_t))
        self.crew.append((t, thr))
        self.push(t + thr, "install", i)

    def _stock_arrival(self, t, uv):
        if self.backorders[uv]:
            dem_t, i = self.backorders[uv].popleft()
            self._tr(t, "stock_in", uv, None, self.stock[uv])
            self._fill(t, dem_t, uv, i)
        else:
            self.stock[uv] += 1
            self._tr(t, "stock_in", uv, None, self.stock[uv])

    def _install(self, t, i):
        uv = self.pos_uv[i]
        self.up[i] = True
        self.pos_down_n[uv] -= 1
        self.mod_down[self.pos_mod[i]] -= 1
        self.touched.add(self.pos_mod[i])
        self.inst_t[i] = t
        self.paused_total[i] = 0.0
        self.theta0[i] = None
        tau = self.par[uv][3]
        L = self._new_life(uv)
        if L < tau:
            self._sched_removal(i, t + L, "CM", False)
        else:
            self._sched_removal(i, t + tau, "PM", False)
        self._tr(t, "install", uv, i, self.stock[uv])

    def _enter_repair(self, t, uv):
        r = self.repair.arrive(t, uv, self.rng)
        if r:
            self.push(r[0], "repair_done", r[1])

    def _handle(self, t, kind, data):
        if kind == "remove":
            i, g = data
            if g == self.gen[i] and self.up[i] and self.removal[i] is not None:
                self._remove(t, i)
        elif kind == "install":
            self._install(t, data)
        elif kind == "renew_done":
            r = self.renew.complete(t, self.rng)
            if r:
                self.push(r[0], "renew_done", r[1])
            self._stock_arrival(t, data)
        elif kind == "arrive_leo":
            if self.repair.has_space():
                self._enter_repair(t, data)
            else:
                self.ext.append((data, t))
        elif kind == "repair_done":
            r = self.repair.complete(t, self.rng)
            if r:
                self.push(r[0], "repair_done", r[1])
            self.push(t + T_ML, "arrive_stock", data)
            if self.ext and self.repair.has_space():
                uv, t0 = self.ext.popleft()
                self.ext_exits.append((t, t - t0))
                self._enter_repair(t, uv)
        elif kind == "arrive_stock":
            self._stock_arrival(t, data)

    def _after_batch(self, t):
        hab_touched = set()
        for mid in self.touched:
            new = self.mod_down[mid] == 0
            if new != self.mod_up[mid]:
                self.mod_up[mid] = new
                u, h = self.mod_u[mid], self.mod_h[mid]
                self.mod_up_n[u] += 1 if new else -1
                self.sub_up_n[(h, u)] += 1 if new else -1
                hab_touched.add(h)
                if self.aging == "operating":
                    self._pause_resume(t, mid, running=new)
        self.touched.clear()
        for h in hab_touched:
            for u in range(1, 5):
                self.sub_up[(h, u)] = self.sub_up_n[(h, u)] >= self.k[u - 1]
            new = all(self.sub_up[(h, u)] for u in range(1, 5))
            if new != self.hab_up[h]:
                self.hab_up[h] = new
                if not new and self._in(t):
                    self.hab_outages += 1
                self._tr(t, "hab_up" if new else "hab_down", hab=h)
        if self.started or t >= self.W:
            self.renew_peak = max(self.renew_peak, self.renew.n_in_system)
            self.repair_peak = max(self.repair_peak, self.repair.n_in_system)

    def _pause_resume(self, t, mid, running):
        for i in self.mod_pos[mid]:
            if not self.up[i] or self.removal[i] is None and self.remaining[i] is None:
                continue
            if not running and self.pause_start[i] is None:
                rt, kind, adv = self.removal[i]
                self.remaining[i] = (rt - t, kind, adv)
                self.gen[i] += 1                        # invalidate the pending removal event
                self.pause_start[i] = t
            elif running and self.pause_start[i] is not None:
                self.paused_total[i] += t - self.pause_start[i]
                self.pause_start[i] = None
                rem, kind, adv = self.remaining[i]
                self.remaining[i] = None
                self._sched_removal(i, t + rem, kind, adv)

    # ------------------------------------------------------------------ main loop
    def run(self):
        horizon = self.W + max(self.Ts)
        bounds = [self.W + T for T in self.Ts]
        bi = 0
        while True:
            tn = self.ev[0][0] if self.ev else math.inf
            nxt = min(tn, horizon + 1e-9 if tn > horizon else tn)
            while self.next_snap < tn and self.next_snap <= horizon:
                self._snapshot(self.next_snap)
                self.next_snap += self.snap
            while bi < len(bounds) and bounds[bi] < tn:
                self._integrate(bounds[bi]); self._finalize(self.Ts[bi], bounds[bi]); bi += 1
            if bi == len(bounds) or tn > horizon:
                break
            self._integrate(tn)
            while self.ev and self.ev[0][0] == tn:
                t, _, kind, data = heapq.heappop(self.ev)
                self._handle(t, kind, data)
            self._after_batch(tn)

    def _snapshot(self, t):
        self.snaps.append((t, [1 if x else 0 for x in self.hab_up],
                           {u: self.mod_up_n[u] / self.n_mod_u[u] for u in range(1, 5)}))

    def _finalize(self, T, B):
        self.renew.advance(B); self.repair.advance(B)
        a, c, K = self.acc, self.cnt, self.keys
        A_hab = [x / T for x in a["hab_up"]]
        crew = [(s, h) for s, h in self.crew if self.W <= s < B]
        peak = 0.0
        starts = [s for s, _ in crew]
        j, run = 0, 0.0
        for i0 in range(len(crew)):          # left edge at each start (max is attained there)
            x = starts[i0]
            while j < len(crew) and starts[j] < min(x + 168.0, B):
                run += crew[j][1]; j += 1
            peak = max(peak, run)
            run -= crew[i0][1]
        done = [w for w in self.waits if w[1] >= self.W and w[0] <= B]
        waits_uv = {k: [] for k in K}
        for _, _, uv, wt in done:
            waits_uv[uv_key(uv)].append(wt)
        cens = {uv_key(uv): [B - dt for dt, _ in self.backorders[uv] if dt >= self.W] for uv in self.parts}
        ext = [w for x, w in self.ext_exits if self.W <= x <= B]
        ages = {}
        for uv in self.parts:
            vals = [B - self.inst_t[i] - self.paused_total[i] - ((B - self.pause_start[i]) if self.pause_start[i] is not None else 0.0)
                    for i in range(len(self.pos_uv)) if self.pos_uv[i] == uv and self.up[i]]
            ages[uv_key(uv)] = float(np.mean(vals)) if vals else None
        A_pos = {uv_key(uv): 1 - a["pos_down"][uv] / (self.N_uv[uv] * T) for uv in self.parts}
        w = dict(
            A_hab=A_hab, A_hab_worst=min(A_hab), all_up=a["all_up"] / T, hab_outages=self.hab_outages,
            hab_outage_h=a["hab_down"], any_outage=a["hab_down"] > 0,
            A_sub={str(u): [a["sub_up"][(h, u)] / T for h in range(self.b)] for u in range(1, 5)},
            A_mod={str(u): a["mod_up"][u] / (T * self.n_mod_u[u]) for u in range(1, 5)},
            A_pos=A_pos, op_frac=dict(A_pos),
            n_cm={uv_key(uv): c["n_cm"][uv] for uv in self.parts},
            n_pm={uv_key(uv): c["n_pm"][uv] for uv in self.parts},
            n_first_pm_adv={uv_key(uv): c["adv"][uv] for uv in self.parts},
            demands={uv_key(uv): c["demands"][uv] for uv in self.parts},
            stockouts={uv_key(uv): c["stockouts"][uv] for uv in self.parts},
            backorders_at_T={uv_key(uv): len(self.backorders[uv]) for uv in self.parts},
            censored={k: len(v) for k, v in cens.items()},
            wait_sum_h={k: float(sum(v)) for k, v in waits_uv.items()},
            waits_h=[x[3] for x in done], waits_h_uv=waits_uv, censored_elapsed_h=cens,
            renew_q_mean=self.renew.area_n / T, renew_q_peak=self.renew_peak,
            renew_util=self.renew.area_busy / (T * self.renew.servers),
            repair_q_mean=self.repair.area_n / T, repair_q_peak=self.repair_peak,
            repair_util=self.repair.area_busy / (T * self.repair.servers),
            repair_full_frac=self.repair.area_full / T,
            ext_wait_h_mean=float(np.mean(ext)) if ext else None,
            crew_h=float(sum(h for _, h in crew)), crew_h_peak7d=peak,
            scv_trips=sum(c["n_cm"].values()),
            mean_age_h=ages, mean_stock={uv_key(uv): a["stock"][uv] / T for uv in self.parts},
        )
        if self.weekly_on:
            bins = [bb for bb in self.bins]
            nb = math.ceil(T / BIN)
            bins = bins[:nb]
            w["weekly"] = dict(
                bin_h=[bb[0] for bb in bins], bin_start_h=[self.W + j * BIN for j in range(len(bins))],
                A_hab_mean=[bb[1] / bb[0] if bb[0] else None for bb in bins],
                A_mod={str(u): [bb[2][u] / bb[0] if bb[0] else None for bb in bins] for u in range(1, 5)},
                renew_q=[bb[3] / bb[0] if bb[0] else None for bb in bins],
                repair_q=[bb[4] / bb[0] if bb[0] else None for bb in bins])
            w["weekly"] = _copy(w["weekly"])
        if self.snap:
            sn = [x for x in self.snaps if x[0] <= B]
            w["snapshots"] = dict(t_h=[x[0] for x in sn], hab_up=[x[1] for x in sn],
                                  mod_up_frac={str(u): [x[2][u] for x in sn] for u in range(1, 5)})
        self.windows[T] = _py(w)


def _copy(obj):
    if isinstance(obj, dict):
        return {k: _copy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_copy(v) for v in obj]
    return obj


def _py(obj):
    """numpy scalars -> plain Python, so window dicts are JSON-serialisable."""
    if isinstance(obj, dict):
        return {k: _py(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_py(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj
