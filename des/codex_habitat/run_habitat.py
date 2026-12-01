"""Case runner and specification validation for the independent habitat DES."""
import json
import math
import sys
import time
from collections import defaultdict, deque

import numpy as np

from engine1.data import HOURS, S_INF, TABLE_I, uv_key
from engine1.model import evaluate
from habitat import run_habitat


def cases(source, destination):
    with open(source, encoding="utf-8") as f:
        rows = json.load(f)
    output = {}
    for row in rows:
        if "policy" in row:
            raise ValueError("Top-level policy is invalid; use design.policy")
        group = {str(int(T)): [] for T in row["T_h_list"]}
        t0 = time.perf_counter()
        for i in range(row.get("R", 1)):
            result = run_habitat(row.get("design"), row["start"], row["T_h_list"],
                                 np.random.default_rng([row["seed"], i]),
                                 stagger_policy=row.get("stagger_policy", "SYNC"),
                                 stagger_scope=row.get("stagger_scope", "all"),
                                 warmup_h=row.get("warmup_h", 0.0),
                                 aging=row.get("aging", "calendar"))
            for T in row["T_h_list"]:
                group[str(int(T))].append(result["by_T"][int(T)])
            if (i+1) % 100 == 0:
                print(f'{row["id"]}: {i+1}/{row.get("R", 1)} in {time.perf_counter()-t0:.1f}s', flush=True)
        output[row["id"]] = group
    with open(destination, "w", encoding="utf-8") as f:
        json.dump(output, f, allow_nan=False)


def _se(x):
    return float(np.std(x, ddof=1)/math.sqrt(len(x)))


def _check(label, ok, detail):
    print(f'{label}: {"PASS" if ok else "FAIL"} {detail}', flush=True)
    return bool(ok)


def _runs(d, start, T, R, seed, **kwargs):
    return [run_habitat(d, start, [T], np.random.default_rng([seed, i]), weekly=False,
                        **kwargs)["by_T"][T] for i in range(R)]


def validate():
    outcomes = []
    base = dict(parts=["2,1"], alpha_uv={"2,1": 0.95}, beta_uv={"2,1": 1.0},
                policy={"2,1": "CM"}, s={"2,1": S_INF})
    t = 20*8760
    a = _runs({**base, "t_HR_override": 0}, "NEW", t, 200, 1)
    counts = np.array([x["n_cm"]["2,1"] for x in a])
    outcomes.append(_check("V1a", abs(counts.mean()-855) <= 3*_se(counts),
                           f'mean={counts.mean():.5f} target=855 SE={_se(counts):.5f}'))
    a = _runs(base, "NEW", t, 200, 2)
    vals = np.array([x["A_pos"]["2,1"] for x in a])
    target = 0.999479723
    outcomes.append(_check("V1b", abs(vals.mean()-target) <= 3*_se(vals),
                           f'mean={vals.mean():.9f} target={target:.9f} SE={_se(vals):.9f}'))

    # Independent M/M/1 harness using the same exponential service primitive.
    sojourns = []
    for i in range(20):
        rng = np.random.default_rng([3,i])
        arrival = departure = 0.0
        total = count = 0
        while arrival < 200*HOURS:
            arrival += rng.exponential(HOURS/200)
            if arrival > 200*HOURS:
                break
            departure = max(arrival,departure)+rng.exponential(HOURS/365)
            total += departure-arrival
            count += 1
        sojourns.append(total/count)
    target = HOURS/(365-200)
    outcomes.append(_check("V2", abs(np.mean(sojourns)-target) <= 3*_se(sojourns),
                           f'mean={np.mean(sojourns):.5f} target={target:.5f} SE={_se(sojourns):.5f}'))

    v3d = dict(parts=["2,1"], alpha_uv={"2,1":0.95}, beta_uv={"2,1":1.9},
               policy={"2,1":"PM"}, tau={"2,1":1540/HOURS}, s={"2,1":S_INF},
               t_HR_override=0)
    a = _runs(v3d,"EQ-AGE",t,200,4)
    good = True
    details = []
    for field,target in (("n_cm",8.49479),("n_pm",250.42782)):
        vals = np.array([x[field]["2,1"]/20 for x in a])
        good &= abs(vals.mean()-target) <= max(.01*target,3*_se(vals))
        details.append(f'{field}={vals.mean():.5f} target={target:.5f} SE={_se(vals):.5f}')
    outcomes.append(_check("V3",good,"; ".join(details)))

    z = _runs({},"NEW",8760,1,5)[0]
    good = all(z["stockouts"][key] == count for key,count in z["demands"].items() if count)
    outcomes.append(_check("V4",good,"all demands with zero initial stock were stockouts"))

    a = _runs({"s":{uv_key(uv):S_INF for uv in TABLE_I},"t_HR_override":0},
              "EQ-AGE",t,200,6)
    targets = evaluate({})
    good = True
    details = []
    for field, target_field, total_target in (("n_pm","lam_p_uv",323.9722),
                                              ("n_cm","lam_r_uv",37.6825)):
        for uv,target in targets[target_field].items():
            key = uv_key(uv)
            vals = np.array([x[field][key]/20 for x in a])
            good &= (vals.mean() == 0 if target == 0 else
                     abs(vals.mean()-target) <= max(.01*target,3*_se(vals)))
        vals = np.array([sum(x[field].values())/20 for x in a])
        good &= abs(vals.mean()-total_target) <= max(.01*total_target,3*_se(vals))
        details.append(f'{field} total={vals.mean():.4f} target={total_target:.4f}')
    outcomes.append(_check("V5",good,"; ".join(details)))

    vd = {"k":[2,9,3,2],"s":{uv_key(uv):S_INF for uv in TABLE_I}}
    snaps = [run_habitat(vd,"NEW",[8760],np.random.default_rng([7,i]),weekly=False,
                         snapshot_h=24)["by_T"][8760]["snapshots"] for i in range(2000)]
    H = np.array([x["hab_up"] for x in snaps],dtype=float).mean(axis=2)
    M = np.array([[x["mod_up_frac"][str(u)] for u in range(1,5)] for x in snaps])
    ns = np.array([2,9,3,2])
    def statistic(h, p):
        return float(np.mean(h-np.prod(p**ns[:,None],axis=0)))
    D = statistic(H.mean(axis=0), M.mean(axis=0))
    rng = np.random.default_rng(0)
    counts = np.array([np.bincount(rng.integers(0,2000,2000), minlength=2000)
                       for _ in range(1000)], dtype=float)/2000
    hb = counts @ H
    mb = (counts @ M.reshape(2000,-1)).reshape(1000,4,-1)
    boot = np.mean(hb-np.prod(mb**ns[None,:,None],axis=1),axis=1)
    sed = float(np.std(boot,ddof=1))
    outcomes.append(_check("V6",abs(D)<=3*sed,f'D={D:.7f} bootstrap SE={sed:.7f}'))

    vd = {"alpha_scale":10,"s":{uv_key(uv):2 for uv in TABLE_I},"r":1,"p":1}
    peak = ext = s21 = s34 = matched21 = False
    valid = True
    for i in range(20):
        trace = []
        x = run_habitat(vd,"NEW",[8760],np.random.default_rng([8,i]),weekly=False,
                        trace=trace)["by_T"][8760]
        valid &= all(row[4] is None or row[4] >= 0 for row in trace)
        pending = defaultdict(deque)
        order = defaultdict(list)
        for z,row in enumerate(trace):
            time,kind,key,pos,_,_ = row
            if kind == "backorder":
                pending[key,pos].append(z)
            if kind == "install" and pending[key,pos]:
                order[key].append((pending[key,pos].popleft(),z))
        for key,pairs in order.items():
            valid &= [z[0] for z in pairs] == sorted(z[0] for z in pairs)
        matched21 |= bool(order["2,1"])
        peak |= x["repair_q_peak"] == 20
        ext |= x["ext_wait_h_mean"] is not None
        s21 |= x["stockouts"]["2,1"] > 0
        s34 |= x["stockouts"]["3,4"] > 0
    outcomes.append(_check("V7",valid and peak and ext and s21 and s34 and matched21,
                           f'FIFO={valid} peak={peak} ext={ext} stockouts={s21,s34} matched21={matched21}'))

    # Compare independent EQ-AGE warm runs, increasing W only on failure.
    warm_ok = False
    for years in (10,20,40,80):
        w = years*HOURS
        v1 = _runs({},"EQ-AGE",8760,500,7,warmup_h=w)
        v2 = _runs({},"EQ-AGE",8760,500,1007,warmup_h=2*w)
        warm_ok = True
        for field in ("mean_age_h","mean_stock","A_pos"):
            for uv in TABLE_I:
                key = uv_key(uv)
                x = np.array([z[field][key] for z in v1 if z[field][key] is not None])
                y = np.array([z[field][key] for z in v2 if z[field][key] is not None])
                if len(x) < 2 or len(y) < 2 or abs(x.mean()-y.mean()) > 3*math.hypot(_se(x),_se(y)):
                    warm_ok = False
        for field in ("renew_q_mean","repair_q_mean"):
            x = np.array([z[field] for z in v1])
            y = np.array([z[field] for z in v2])
            if abs(x.mean()-y.mean()) > 3*math.hypot(_se(x),_se(y)):
                warm_ok = False
        if warm_ok:
            break
    outcomes.append(_check("WARM-CONV",warm_ok,f'W={years} years'))
    return all(outcomes)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "validate":
        sys.exit(0 if validate() else 1)
    if len(sys.argv) == 4 and sys.argv[1] == "cases":
        cases(sys.argv[2],sys.argv[3])
    else:
        raise SystemExit("Usage: run_habitat.py validate | cases <cases.json> <out.json>")
