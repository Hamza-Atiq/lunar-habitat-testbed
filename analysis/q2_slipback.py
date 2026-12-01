"""Q2 slip-back probe (session 5): WHEN do habitat outages happen, and WHICH part causes them?

Re-runs the Q2 headline design (s(2,1) = s(3,4) = 0, every other part s = 1, NEW start) for every stagger policy
with an event trace, using the same random streams as the headline's first R replications (seed 5000, rng
[seed, i]). For every habitat outage it records the start time, the duration (clipped to the 3-year window) and
the cause: the subsystem that lost all its modules, and the part type / removal kind (PM or CM, original unit
or later unit) of the down positions in that subsystem.

PYTHONPATH=. python analysis/q2_slipback.py [R]      -> results/probes/q2_slipback.json (+ manifest entry)
"""
import json
import pathlib
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np

from des.claude.habitat import _Sim
from des.claude.habitat import _tuple_keys
from engine1.data import uv_key
from experiments import manifest
from experiments.q2 import POLICIES, SEED, design

T_END = 26280
T_LIST = [4380, 8760, 13140, 26280]
BIN_H = 2190                       # quarter-year bins
OUT = pathlib.Path("results/probes")


def one(args):
    pol, scope, i = args
    d = design(0, 0, 1)
    tr = []
    sim = _Sim(_tuple_keys(d), "NEW", T_LIST, np.random.default_rng([SEED, i]), pol, scope, 0.0, "calendar",
               False, tr, None, None)
    sim.run()
    down = {}                      # pos -> (uv, kind, original)
    removed_once = set()
    open_out = {}                  # hab -> (t0, cause)
    outages = []
    for t, kind, uvk, pos, _stock, hab in tr:
        if kind.startswith("remove_"):
            down[pos] = (uvk, kind[7:], pos not in removed_once)
            removed_once.add(pos)
        elif kind == "install":
            down.pop(pos, None)
        elif kind == "hab_down":
            subs = []                                  # state rebuilt from the replayed trace, not sim's final state
            for u in range(1, 5):
                mods = {sim.pos_mod[p] for p in down if sim.pos_hm[p][0] == hab and sim.pos_uv[p][0] == u}
                if len(mods) > sim.n[u - 1] - sim.k[u - 1]:
                    subs.append(u)
            causes = Counter()
            for p, (uvk2, k2, orig) in down.items():
                if sim.pos_hm[p][0] == hab and int(uvk2.split(",")[0]) in subs:
                    causes[(uvk2, k2, "orig" if orig else "later")] += 1
            top = causes.most_common(1)[0][0] if causes else ("?", "?", "?")
            open_out[hab] = (t, top, subs)
        elif kind == "hab_up" and hab in open_out:
            t0, top, subs = open_out.pop(hab)
            outages.append((t0, min(t, T_END) - t0, top, subs))
    for hab, (t0, top, subs) in open_out.items():
        outages.append((t0, T_END - t0, top, subs))
    U = {T: 1 - sum(sim.windows[T]["A_hab"]) / len(sim.windows[T]["A_hab"]) for T in T_LIST}   # as common.slim
    return [(t0, dur, list(top), subs) for t0, dur, top, subs in outages if t0 < T_END], U


def main(R=200):
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    with Pool(4) as pool:
        for pol, scope in POLICIES:
            reps = pool.map(one, [(pol, scope, i) for i in range(R)], chunksize=10)
            n_bins = T_END // BIN_H
            by_bin = np.zeros(n_bins)
            by_cause = defaultdict(float)
            by_cause_bin = defaultdict(lambda: np.zeros(n_bins))
            first_t = defaultdict(list)
            n_out = 0
            for outs, _ in reps:
                for t0, dur, top, subs in outs:
                    n_out += 1
                    lab = f"{top[0]} {top[1]} {top[2]}"
                    by_cause[lab] += dur
                    first_t[lab].append(t0)
                    t, rem = t0, dur                       # spread the duration over the bins it covers
                    while rem > 1e-12 and t < T_END:
                        b = int(t // BIN_H)
                        step = min(rem, (b + 1) * BIN_H - t)
                        by_bin[b] += step; by_cause_bin[lab][b] += step
                        t += step; rem -= step
            denom = R * 5 * BIN_H                          # habitat-hours per bin
            U_sim = {T: float(np.mean([u[T] for _, u in reps])) for T in T_LIST}
            U_rec = float(sum(by_cause.values()) / (R * 5 * T_END))
            res[f"{pol}/{scope}"] = dict(
                R=R, n_outages=n_out, U_hab_sim=U_sim, U_hab_3y_reconstructed=U_rec,
                U_by_quarter=(by_bin / denom).tolist(),
                outage_h_share_by_cause={k: v / max(sum(by_cause.values()), 1e-300)
                                         for k, v in sorted(by_cause.items(), key=lambda x: -x[1])},
                U_by_quarter_by_cause={k: (v / denom).tolist() for k, v in by_cause_bin.items()
                                       if by_cause[k] > 0.01 * sum(by_cause.values())},
                outage_start_h_median={k: float(np.median(v)) for k, v in first_t.items()},
                outage_start_h_range={k: [float(min(v)), float(max(v))] for k, v in first_t.items()})
            print(pol, scope, "U(3y) sim", round(U_sim[T_END], 5), "rec", round(U_rec, 5), "outages", n_out,
                  flush=True)
    out = OUT / "q2_slipback.json"
    out.write_text(json.dumps(dict(bin_h=BIN_H, T_end=T_END, seed=SEED, design="s21=s34=0, s_other=1, NEW",
                                   policies=res), indent=1))
    manifest.record(str(out), dict(R=R, T_list=T_LIST, bin_h=BIN_H, design="q2.design(0,0,1)", start="NEW"),
                    ["analysis/q2_slipback.py", "des/claude/habitat.py", "des/claude/shops.py",
                     "experiments/q2.py", "engine1/data.py", "engine1/model.py", "engine1/reference.py"],
                    ["engine1/reference_inputs.json"], [SEED], R,
                    manifest_path="results/manifest_probes.json")
    print("wrote", out)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
