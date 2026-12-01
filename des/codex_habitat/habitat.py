"""Independent discrete-event simulation of the whole lunar habitat."""
from __future__ import annotations

from collections import defaultdict, deque
import heapq
import math

import numpy as np
from scipy.special import gamma, gammainc, gammaincinv

from engine1.data import HOURS, POLICY_R12, S_INF, TABLE_I, parse_uv, uv_key
from engine1.reference import load_reference


def _key(k):
    return parse_uv(k) if isinstance(k, str) else tuple(k)


def _map(value):
    return {_key(k): v for k, v in (value or {}).items()}


def _design(raw):
    raw = raw or {}
    ref = load_reference("BASELINE")
    parts = list(TABLE_I) if raw.get("parts") is None else [_key(x) for x in raw["parts"]]
    if len(set(parts)) != len(parts) or any(x not in TABLE_I for x in parts):
        raise ValueError("Invalid parts")
    tau = {uv: years * HOURS for uv, years in ref["tau"].items()}
    tau.update({k: v * HOURS for k, v in _map(raw.get("tau")).items()})
    policy = {**POLICY_R12, **_map(raw.get("policy"))}
    return dict(parts=sorted(parts), n=tuple(raw.get("n") or (2, 9, 3, 2)),
                k=tuple(raw.get("k") or (1, 1, 1, 1)), b=raw.get("b") or 5,
                policy=policy, tau=tau, s=_map(raw.get("s")), r=raw.get("r") or 1,
                p=raw.get("p") or 1, alpha_scale=raw.get("alpha_scale") or 1.0,
                alpha_uv=_map(raw.get("alpha_uv")), beta_uv=_map(raw.get("beta_uv")),
                t_HR_override=raw.get("t_HR_override"))


def run_habitat(design, start, T_h_list, rng, *, stagger_policy="SYNC", stagger_scope="all",
                warmup_h=0.0, aging="calendar", weekly=True, trace=None, life_override=None,
                snapshot_h=None):
    if start not in ("NEW", "EQ-AGE") or stagger_policy not in ("SYNC", "STAG-U", "STAG-H", "STAG-R"):
        raise ValueError("Invalid start or stagger policy")
    if start == "EQ-AGE" and stagger_policy != "SYNC":
        raise ValueError("EQ-AGE requires SYNC")
    if stagger_scope not in ("all", "iso") or aging not in ("calendar", "operating"):
        raise ValueError("Invalid scope or aging")
    if not T_h_list or any(not float(t).is_integer() or t <= 0 for t in T_h_list):
        raise ValueError("T_h values must be positive integers")
    d = _design(design)
    parts, n, k, b = d["parts"], d["n"], d["k"], d["b"]
    W = float(warmup_h)
    Ts = [int(t) for t in T_h_list]
    horizon = W + max(Ts)
    pidx = {uv: j for j, uv in enumerate(parts)}
    P = len(parts)
    alpha = [d["alpha_uv"].get(uv, TABLE_I[uv][2]) * d["alpha_scale"] / HOURS for uv in parts]
    beta = [d["beta_uv"].get(uv, TABLE_I[uv][3]) for uv in parts]
    hand = [TABLE_I[uv][1] if d["t_HR_override"] is None else d["t_HR_override"] for uv in parts]
    threshold = [d["tau"][uv] if d["policy"][uv] == "PM" else math.inf for uv in parts]
    stock = [int(d["s"].get(uv, 0)) for uv in parts]
    positions = [(h, u, m, j) for h in range(b) for u in range(1, 5)
                 for m in range(n[u-1]) for j, uv in enumerate(parts) if uv[0] == u]
    N = len(positions)
    perpart = [sum(z[3] == j for z in positions) for j in range(P)]
    module_positions = defaultdict(list)
    for i, (h, u, m, j) in enumerate(positions):
        module_positions[h, u, m].append(i)
    modules = list(module_positions)
    mod_down = {x: 0 for x in modules}
    pos_down = [0]*P
    mod_up = {u: b*n[u-1] for u in range(1, 5)}
    sub_up = [[1]*b for _ in range(4)]
    hab_up = [1]*b
    installed = [True]*N
    active = [False]*N  # operating clock is running
    remaining = [0.0]*N
    age = [0.0]*N
    age_clock = [0.0]*N
    due_kind = [None]*N
    token = [0]*N
    original = [True]*N
    original_advance = [False]*N
    back = [deque() for _ in parts]
    demands = []  # (time, part, fill time or None)
    events = []
    seq = 0
    renew_wait, repair_wait, external = deque(), deque(), deque()
    renew_busy = repair_busy = renew_total = repair_total = 0
    ext_exits = []
    crew_starts = []
    event_log = []
    peaks = {"renew": 0, "repair": 0}

    def push(t, kind, payload):
        nonlocal seq
        heapq.heappush(events, (float(t), seq, kind, payload))
        seq += 1

    def life(j):
        if life_override is not None:
            return float(life_override(parts[j], rng))
        return float(rng.weibull(beta[j]) / alpha[j])

    def initial_age(j):
        shape = 1/beta[j]
        cap = threshold[j]
        prob = 1.0 if math.isinf(cap) else gammainc(shape, (alpha[j]*cap)**beta[j])
        return float(gammaincinv(shape, rng.random()*prob)**shape/alpha[j])

    def start_unit(i, t, first=False, init_age=0.0, theta=None):
        j = positions[i][3]
        th = threshold[j] if theta is None else theta
        if first and start == "EQ-AGE" and life_override is None:
            # Weibull cumulative hazard conditional on survival to initial age.
            L = ((alpha[j]*init_age)**beta[j] + rng.exponential())**(1/beta[j])/alpha[j]
        else:
            L = life(j)
            if first and start == "EQ-AGE":
                while L <= init_age:
                    L = life(j)
        duration = max(0.0, min(L, th)-init_age)
        kind = "CM" if L < th else "PM"
        installed[i] = True
        active[i] = True
        remaining[i] = duration
        age[i] = init_age
        age_clock[i] = t
        due_kind[i] = kind
        token[i] += 1
        push(t+duration, "remove", (i, token[i]))

    def pause(i, t):
        if installed[i] and active[i]:
            elapsed = t-age_clock[i]
            age[i] += elapsed
            remaining[i] -= elapsed
            active[i] = False
            token[i] += 1

    def resume(i, t):
        if installed[i] and not active[i]:
            active[i] = True
            age_clock[i] = t
            token[i] += 1
            push(t+max(0.0, remaining[i]), "remove", (i, token[i]))

    def refresh_modules(t, touched):
        habitats = set()
        for mod in touched:
            ids = module_positions[mod]
            now = sum(not installed[i] for i in ids)
            was = mod_down[mod]
            if (now == 0) != (was == 0):
                u = mod[1]
                mod_up[u] += 1 if now == 0 else -1
                habitats.add(mod[0])
            if aging == "operating":
                for i in ids:
                    (resume if now == 0 else pause)(i, t)
            mod_down[mod] = now
        for h in habitats:
            for u in range(1, 5):
                count = sum(mod_down.get((h,u,m), 0) == 0 for m in range(n[u-1]))
                sub_up[u-1][h] = int(count >= k[u-1])
            new = int(all(sub_up[u][h] for u in range(4)))
            if new != hab_up[h]:
                hab_up[h] = new
                event_log.append((t, "hab_down" if not new else "hab_up", None, h, None))
                if trace is not None:
                    trace.append((t, "hab_down" if not new else "hab_up", None, None, None, h))

    def renew_enter(t, j):
        nonlocal renew_total, renew_busy
        renew_total += 1
        if renew_busy < d["p"]:
            renew_busy += 1
            push(t+rng.exponential(24), "renew_done", j)
        else:
            renew_wait.append(j)

    def repair_enter(t, j):
        nonlocal repair_total, repair_busy
        repair_total += 1
        if repair_busy < d["r"]:
            repair_busy += 1
            push(t+rng.exponential(24/0.333), "repair_done", j)
        else:
            repair_wait.append(j)

    def stock_in(t, j):
        if back[j]:
            di, pos = back[j].popleft()
            demands[di][2] = t
            crew_starts.append((t, j))
            push(t+hand[j], "install", pos)
        else:
            stock[j] += 1
        if trace is not None:
            trace.append((t, "stock_in", uv_key(parts[j]), None, stock[j], None))

    # Initial draws and events are created in storage order.
    rank = {}
    for j in range(P):
        ids = [i for i, x in enumerate(positions) if x[3] == j]
        ids.sort(key=lambda i: (positions[i][2], positions[i][0]))
        rank.update({i: q+1 for q, i in enumerate(ids)})
    for i, (h, u, m, j) in enumerate(positions):
        a = initial_age(j) if start == "EQ-AGE" else 0.0
        th = threshold[j]
        scope = stagger_scope == "all" or parts[j] in ((2, 1), (3, 4))
        if stagger_policy != "SYNC" and scope and math.isfinite(th):
            if stagger_policy == "STAG-U":
                th *= rank[i]/perpart[j]
            elif stagger_policy == "STAG-H":
                th *= (h+1)/b
            else:
                th *= rng.random()
            original_advance[i] = th < threshold[j]
        start_unit(i, 0.0, first=True, init_age=a, theta=th)

    # Each measurement window keeps integrals; endpoints and snapshots are sampled after a batch.
    windows = {}
    for T in Ts:
        end = W+T
        win = dict(T=T, end=end, hab=np.zeros(b), sub=np.zeros((4,b)), mod=np.zeros(4),
                   pos=np.zeros(P), stock=np.zeros(P), all_up=0.0, renew=0.0, repair=0.0,
                   renew_busy=0.0, repair_busy=0.0, repair_full=0.0,
                   renew_peak=0, repair_peak=0, weekly=[])
        if weekly:
            for left in np.arange(W, end, 168.0):
                right = min(left+168, end)
                win["weekly"].append(dict(left=float(left), right=float(right), hab=0.0,
                                           mod=np.zeros(4), renew=0.0, repair=0.0))
        if snapshot_h is not None:
            if snapshot_h <= 0:
                raise ValueError("snapshot_h must be positive")
            win["snap_t"] = [W+q*snapshot_h for q in range(int(T//snapshot_h)+1)]
            win["snap_hab"] = []
            win["snap_mod"] = {u: [] for u in range(1,5)}
        win["end_state"] = None
        windows[T] = win

    def state(t):
        return (list(hab_up), [list(x) for x in sub_up], [mod_up[u]/(b*n[u-1]) for u in range(1,5)],
                [pos_down[j]/perpart[j] if perpart[j] else 0 for j in range(P)],
                list(stock), renew_total, repair_total, renew_busy, repair_busy)

    def integrate(left, right):
        if right <= left:
            return
        st = state(left)
        for win in windows.values():
            lo, hi = max(left, W), min(right, win["end"])
            if hi <= lo:
                continue
            dt = hi-lo
            win["renew_peak"] = max(win["renew_peak"], st[5])
            win["repair_peak"] = max(win["repair_peak"], st[6])
            win["hab"] += dt*np.asarray(st[0])
            win["all_up"] += dt*int(all(st[0]))
            win["sub"] += dt*np.asarray(st[1])
            win["mod"] += dt*np.asarray(st[2])
            win["pos"] += dt*np.asarray(st[3])
            win["stock"] += dt*np.asarray(st[4])
            win["renew"] += dt*st[5]
            win["repair"] += dt*st[6]
            win["renew_busy"] += dt*st[7]
            win["repair_busy"] += dt*st[8]
            win["repair_full"] += dt*(st[6] == 20)
            if weekly:
                first = max(0, int((lo-W)//168))
                last = min(len(win["weekly"])-1, int((hi-W-1e-10)//168))
                for idx in range(first,last+1):
                    bin_ = win["weekly"][idx]
                    dti = max(0, min(hi, bin_["right"])-max(lo, bin_["left"]))
                    if dti:
                        bin_["hab"] += dti*sum(st[0])/b
                        bin_["mod"] += dti*np.asarray(st[2])
                        bin_["renew"] += dti*st[5]
                        bin_["repair"] += dti*st[6]

    def capture(t):
        for win in windows.values():
            if snapshot_h is not None:
                while len(win["snap_hab"]) < len(win["snap_t"]) and win["snap_t"][len(win["snap_hab"])] <= t:
                    win["snap_hab"].append(list(hab_up))
                    for u in range(1,5):
                        win["snap_mod"][u].append(mod_up[u]/(b*n[u-1]))
            if win["end_state"] is None and win["end"] <= t:
                ages = [[] for _ in parts]
                for i, x in enumerate(positions):
                    if installed[i]:
                        ages[x[3]].append(age[i]+(t-age_clock[i] if active[i] else 0.0))
                win["end_state"] = (list(map(len, back)),
                                    [float(np.mean(x)) if x else None for x in ages])

    tprev = 0.0
    while events and events[0][0] <= horizon:
        t = events[0][0]
        integrate(tprev, t)
        # Checkpoints strictly before this event see the prior state.
        for win in windows.values():
            if snapshot_h is not None:
                while len(win["snap_hab"]) < len(win["snap_t"]) and win["snap_t"][len(win["snap_hab"])] < t:
                    win["snap_hab"].append(list(hab_up))
                    for u in range(1,5):
                        win["snap_mod"][u].append(mod_up[u]/(b*n[u-1]))
            if win["end_state"] is None and win["end"] < t:
                ages = [[] for _ in parts]
                for i, x in enumerate(positions):
                    if installed[i]:
                        ages[x[3]].append(age[i]+(win["end"]-age_clock[i] if active[i] else 0.0))
                win["end_state"] = (list(map(len, back)),
                                    [float(np.mean(x)) if x else None for x in ages])
        touched = set()
        while events and events[0][0] == t:
            _, _, kind, payload = heapq.heappop(events)
            if kind == "remove":
                i, tk = payload
                if tk != token[i] or not installed[i]:
                    continue
                h,u,m,j = positions[i]
                remkind = due_kind[i]
                installed[i] = False
                pos_down[j] += 1
                touched.add((h,u,m))
                active[i] = False
                token[i] += 1
                event_log.append((t, "remove_"+remkind, j, i, original[i] and original_advance[i]))
                original[i] = False
                di = len(demands)
                demands.append([t,j,None])
                if stock[j] > 0:
                    stock[j] -= 1
                    demands[di][2] = t
                    crew_starts.append((t,j))
                    push(t+hand[j], "install", i)
                else:
                    back[j].append((di,i))
                    event_log.append((t, "backorder", j, i, None))
                if trace is not None:
                    trace.append((t, "remove_"+remkind, uv_key(parts[j]), i, stock[j], None))
                if stock[j] == 0 and demands[di][2] is None:
                    if trace is not None:
                        trace.append((t, "backorder", uv_key(parts[j]), i, stock[j], None))
                if remkind == "PM":
                    renew_enter(t,j)
                else:
                    push(t+120,"repair_arrive",j)
            elif kind == "install":
                i = payload
                j = positions[i][3]
                h,u,m,_ = positions[i]
                start_unit(i,t)
                pos_down[j] -= 1
                touched.add((h,u,m))
                event_log.append((t,"install",j,i,None))
                if trace is not None:
                    trace.append((t,"install",uv_key(parts[j]),i,stock[j],None))
            elif kind == "renew_done":
                j = payload
                renew_total -= 1
                if renew_wait:
                    push(t+rng.exponential(24),"renew_done",renew_wait.popleft())
                else:
                    renew_busy -= 1
                stock_in(t,j)
            elif kind == "repair_arrive":
                j = payload
                if repair_total < 20:
                    repair_enter(t,j)
                else:
                    external.append((t,j))
            elif kind == "repair_done":
                j = payload
                repair_total -= 1
                if repair_wait:
                    push(t+rng.exponential(24/0.333),"repair_done",repair_wait.popleft())
                else:
                    repair_busy -= 1
                if external:
                    arrival, part = external.popleft()
                    ext_exits.append((t,t-arrival))
                    repair_enter(t,part)
                push(t+120,"stock_arrive",j)
            elif kind == "stock_arrive":
                stock_in(t,payload)
        refresh_modules(t,touched)
        peaks["renew"] = max(peaks["renew"],renew_total)
        peaks["repair"] = max(peaks["repair"],repair_total)
        for win in windows.values():
            if W <= t <= win["end"]:
                win["renew_peak"] = max(win["renew_peak"], renew_total)
                win["repair_peak"] = max(win["repair_peak"], repair_total)
        capture(t)
        tprev = t
    integrate(tprev,horizon)
    capture(horizon)

    result = {}
    for T, win in windows.items():
        end = win["end"]
        relevant = [x for x in event_log if W <= x[0] <= end]
        counts = lambda kind: {uv_key(uv): sum(x[1] == kind and x[2] == j for x in relevant)
                                for j,uv in enumerate(parts)}
        cm, pm = counts("remove_CM"), counts("remove_PM")
        advances = {uv_key(uv): sum(x[1] == "remove_PM" and x[2] == j and bool(x[4]) for x in relevant)
                    for j,uv in enumerate(parts)}
        ds = {uv_key(uv): 0 for uv in parts}
        so = counts("backorder")
        cens = {uv_key(uv): 0 for uv in parts}
        elapsed = {uv_key(uv): [] for uv in parts}
        waits_uv = {uv_key(uv): [] for uv in parts}
        bo_T = {uv_key(uv): 0 for uv in parts}
        for dt,j,fill in demands:
            key = uv_key(parts[j])
            if dt <= end and (fill is None or fill > end):
                bo_T[key] += 1
            if W <= dt <= end:
                ds[key] += 1
                if fill is None or fill > end:
                    cens[key] += 1
                    elapsed[key].append(end-dt)
                else:
                    waits_uv[key].append(fill-dt)
        waits = [w for x in waits_uv.values() for w in x]
        wh = {key: float(sum(x)) for key,x in waits_uv.items()}
        hab_a = (win["hab"]/T).tolist()
        crew = [(t,hand[j]) for t,j in crew_starts if W <= t < end]
        starts = sorted(crew)
        peak7 = 0.0
        if starts:
            jj = 0
            total = 0.0
            for ii,(t,hours) in enumerate(starts):
                while jj < len(starts) and starts[jj][0] < min(t+168,end):
                    total += starts[jj][1]
                    jj += 1
                peak7 = max(peak7,total)
                total -= hours
        out = dict(A_hab=hab_a, A_hab_worst=min(hab_a), all_up=None,
                   hab_outages=sum(x[1] == "hab_down" for x in relevant),
                   hab_outage_h=float(sum(T-win["hab"])),
                   any_outage=bool(sum(T-win["hab"]) > 1e-9),
                   A_sub={str(u): (win["sub"][u-1]/T).tolist() for u in range(1,5)},
                   A_mod={str(u): float(win["mod"][u-1]/T) for u in range(1,5)},
                   A_pos={uv_key(uv): float(1-win["pos"][j]/T) for j,uv in enumerate(parts)},
                   op_frac={uv_key(uv): float(1-win["pos"][j]/T) for j,uv in enumerate(parts)},
                   n_cm=cm,n_pm=pm,n_first_pm_adv=advances,demands=ds,stockouts=so,
                   backorders_at_T=bo_T,censored=cens,wait_sum_h=wh,waits_h=waits,
                   waits_h_uv=waits_uv,censored_elapsed_h=elapsed,
                   renew_q_mean=win["renew"]/T,renew_q_peak=win["renew_peak"],
                   renew_util=win["renew_busy"]/(T*d["p"]),
                   repair_q_mean=win["repair"]/T,repair_q_peak=win["repair_peak"],
                   repair_util=win["repair_busy"]/(T*d["r"]),
                   repair_full_frac=win["repair_full"]/T,
                   ext_wait_h_mean=float(np.mean([z for t,z in ext_exits if W <= t <= end]))
                   if any(W <= t <= end for t,z in ext_exits) else None,
                   crew_h=float(sum(x[1] for x in crew)),crew_h_peak7d=float(peak7),
                   scv_trips=sum(cm.values()),
                   mean_age_h={uv_key(uv): win["end_state"][1][j] for j,uv in enumerate(parts)},
                   mean_stock={uv_key(uv): float(win["stock"][j]/T) for j,uv in enumerate(parts)})
        # all-up integral is computed separately below; retain exact batch semantics.
        out["all_up"] = float(win.get("all_up", 0.0)/T)
        if weekly:
            bins = win["weekly"]
            out["weekly"] = dict(bin_h=[x["right"]-x["left"] for x in bins],
                                  bin_start_h=[x["left"] for x in bins],
                                  A_hab_mean=[x["hab"]/(x["right"]-x["left"]) for x in bins],
                                  A_mod={str(u): [float(x["mod"][u-1]/(x["right"]-x["left"])) for x in bins]
                                         for u in range(1,5)},
                                  renew_q=[x["renew"]/(x["right"]-x["left"]) for x in bins],
                                  repair_q=[x["repair"]/(x["right"]-x["left"]) for x in bins])
        if snapshot_h is not None:
            out["snapshots"] = dict(t_h=win["snap_t"],hab_up=win["snap_hab"],
                                    mod_up_frac={str(u): win["snap_mod"][u] for u in range(1,5)})
        result[T] = out
    return dict(by_T=result,meta=dict(start=start,stagger_policy=stagger_policy,
                                      stagger_scope=stagger_scope,warmup_h=W,aging=aging,T_h_list=Ts))
