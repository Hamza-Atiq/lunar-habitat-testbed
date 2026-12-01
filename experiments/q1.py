"""Q1: does an all-new habitat change the design decisions (spares, servers, PM schedule)? (spec 6.3, plan Task 12)

Stages (each writes results/q1/<stage>/<case>.json + manifest, and results/q1/<stage>_table[_bIofN].json):
  stage1   300 designs x c = 1.0, R = 250 (done)
  stage1c  300 designs x c in {0.6, 0.8, 1.2, 1.5}, R = 100, WARM with the convergence loop: tau-expanded
           screen, so stage-2 screening comes AFTER the PM-schedule options (Codex review r1 blocking 2; r2)
  stage2   candidates from stage1 + stage1c, R = 2000, WARM with the per-design convergence loop;
           plus the per-part tau sweep for (2,1) and (3,4)
  stage3   contenders (winner + FEASIBLE/UNDETERMINED designs within 1 % mass), adaptive R 8000 -> 32000
  merge    python q1.py merge <stage> <n_batches>
Usage: PYTHONPATH=. python experiments/q1.py <stage> [R] [--batch=i/n]
"""
import json
import pathlib
import sys

from experiments import manifest
from experiments.common import (READINGS, T_LIST, TARGETS, YEAR, batch_slice, candidates, classify_target,
                                engine1_class, engine1_row, q1_designs, run_case, tau_scaled, u_of, warm_W,
                                warm_converged)

OUT = pathlib.Path("results/q1")
SEEDS = {"NEW": 1000, "EQ-AGE": 2000, "WARM": 3000}      # common random numbers across designs within a start
W_CAP = 80 * YEAR
C_SCREEN = (0.6, 0.8, 1.2, 1.5)
STARTS = ("NEW", "EQ-AGE", "WARM")
BUDGET = {"remaining_h": float("inf")}                    # set by the stage runner (24 h rule)
MASS_PARTS = ("moon_launched_kg", "leo_launched_kg", "cm_log_kg", "moon_payload_kg", "leo_payload_kg", "total_kg")


def run_start(cid, design, start, R, stage_dir, convergence=True):
    """Returns ({T: summary}, info). WARM: per-design convergence loop W vs 2W; at the cap the longest run is used."""
    if start != "WARM":
        res = run_case(f"{cid}__{start}", design, "NEW" if start == "NEW" else "EQ-AGE", R, SEEDS[start], stage_dir)
        return {T: res[T]["summary"] for T in res}, {}
    W = warm_W()
    a = run_case(f"{cid}__WARM_W{int(W)}", design, "EQ-AGE", R, SEEDS["WARM"], stage_dir, warmup_h=W)
    if not convergence:
        return {T: a[T]["summary"] for T in a}, {"W_h": W, "converged": None, "fails": ["not checked (screen)"]}
    stopped = ""
    while True:
        b = run_case(f"{cid}__WARM_W{int(2 * W)}", design, "EQ-AGE", R, SEEDS["WARM"] + 1000, stage_dir,
                     warmup_h=2 * W)
        fails = warm_converged(a["8760"]["summary"], b["8760"]["summary"])
        if not fails:
            break
        W, a = 2 * W, b
        if W >= W_CAP:                                     # cap reached: report the longest run, unconverged
            stopped = "cap"
            break
        from experiments import budget                     # re-check the 24 h budget before another doubling
        cost = budget.hours(0, R * (2 * W / YEAR + 3))
        if cost > BUDGET["remaining_h"]:
            stopped = "budget"
            break
        BUDGET["remaining_h"] -= cost
    return {T: a[T]["summary"] for T in a}, {"W_h": W, "converged": not fails, "fails": fails, "stopped": stopped}


def table_rows(designs, R, stage_dir, starts=STARTS, convergence=True):
    rows = []
    for cid, design, c in designs:
        for start in starts:
            summ, info = run_start(cid, design, start, R, stage_dir, convergence)
            for T in T_LIST:
                s = summ[str(T)]
                U = s["U_hab"]
                row = dict(design_id=cid, design=design, c=c, start=start, T_h=T, R=s["R"], warm=info,
                           mass={rd: s["mass"][rd]["total_kg"]["mean"] for rd in READINGS},
                           mass_parts={rd: {k: s["mass"][rd][k]["mean"] for k in MASS_PARTS} for rd in READINGS},
                           A_pos21=s["A_pos"]["2,1"]["mean"], A_hab_mean=s["A_hab_mean"]["mean"],
                           U_hab=U["mean"], U_hab_ci95=U["ci95"], resolution_ok=s["resolution_ok"],
                           outage_reps=s["outage_reps"], outage_mean_h=s["outage_mean_h"],
                           crew_h=s["crew_h"]["mean"], crew_h_peak7d=s["crew_h_peak7d"]["mean"],
                           renew_q_peak=s["renew_q_peak"]["mean"], repair_q_peak=s["repair_q_peak"]["mean"],
                           n_cm=sum(v["mean"] for v in s["n_cm"].values()),
                           n_pm=sum(v["mean"] for v in s["n_pm"].values()))
                for kind in TARGETS:
                    Uk, se, n_out = u_of(s, kind)
                    row[f"class_{kind}"] = classify_target(s, kind)
                    row[f"U_{kind}"], row[f"se_{kind}"], row[f"nout_{kind}"] = Uk, se, n_out
                rows.append(row)
        rows += engine1_rows(cid, design, c)
    return rows


def engine1_rows(cid, design, c):
    rows = []
    for T in T_LIST:
        e = engine1_row(design, T)
        rows.append(dict(design_id=cid, design=design, c=c, start="ENGINE1", T_h=T, mass=e["mass"],
                         mass_parts=e["mass_parts"],
                         A_LH=e["A_LH"], A_21=e["A_21"], unstable=e["unstable"],
                         A_LH_corrected=e["A_LH_corrected"], A_21_corrected=e["A_21_corrected"],
                         class_a=engine1_class(e["A_LH"], TARGETS["a"]), class_b=engine1_class(e["A_21"], TARGETS["b"]),
                         class_a_corrected=engine1_class(e["A_LH_corrected"], TARGETS["a"]),
                         class_b_corrected=engine1_class(e["A_21_corrected"], TARGETS["b"])))
    return rows


def merge_tables(out_dir, name, n):
    rows = []
    for i in range(1, n + 1):
        rows += json.loads((pathlib.Path(out_dir) / f"{name}_table_b{i}of{n}.json").read_text())
    return rows


def save_table(rows, name, fname=None):
    path = OUT / (fname or f"{name}_table.json")
    path.write_text(json.dumps(rows, indent=0), encoding="utf-8")
    manifest.record(str(path), {"table": name}, ["experiments/q1.py", "experiments/common.py"], [], [], effective_R=0)
    return path


def short_list(rows, keep, K, T=8760, targets=TARGETS):
    """Short Q1 (session 5, the user's scope decision): for each (start, target) at the 1-year horizon, keep the K
    lightest designs among the stage-2 candidates, under EACH mass reading (union). The tau sweep is added separately.
    The full screen (every candidate, plus stage 1c) is left as future work."""
    out = set()
    for start in STARTS:
        sub = {r["design_id"]: r for r in rows if r["start"] == start and r["T_h"] == T}
        for kind, tgt in targets.items():
            cand = candidates({d: dict(U=x[f"U_{kind}"], se=x[f"se_{kind}"], outage_reps=x[f"nout_{kind}"], R=x["R"])
                               for d, x in sub.items()}, tgt)
            cand &= {d for (st, d) in keep if st == start}
            for rd in READINGS:
                out |= {(start, d) for d in sorted(cand, key=lambda d: (sub[d]["mass"][rd], d))[:K]}
    return out


def stage2_candidates(rows, targets=TARGETS):
    """Keep FEASIBLE/UNDETERMINED/near-infeasible designs per (start, T, target); always keep unconverged WARM."""
    keep = set()
    for r in rows:
        if r["start"] == "WARM" and r.get("warm", {}).get("converged") is False:
            keep.add(("WARM", r["design_id"]))
    for start in STARTS:
        for T in T_LIST:
            for kind, tgt in targets.items():
                sub = {r["design_id"]: dict(U=r[f"U_{kind}"], se=r[f"se_{kind}"], outage_reps=r[f"nout_{kind}"], R=r["R"])
                       for r in rows if r["start"] == start and r["T_h"] == T}
                keep |= {(start, d) for d in candidates(sub, tgt)}
    return keep


def stage3_contenders(rows, targets=TARGETS, T_list=T_LIST):
    """Per (start, T, target, reading): the cheapest FEASIBLE design plus every FEASIBLE or UNDETERMINED design
    within 1 % of its mass, plus any cheaper UNDETERMINED design (it could still win)."""
    out = {}
    for start in STARTS:
        for T in T_list:
            for kind in targets:
                for rd in READINGS:
                    rr = [r for r in rows if r["start"] == start and r["T_h"] == T]
                    feas = [r for r in rr if r[f"class_{kind}"] == "FEASIBLE"]
                    und = [r for r in rr if r[f"class_{kind}"] == "UNDETERMINED"]
                    if feas:
                        m = min(r["mass"][rd] for r in feas)
                        ids = {r["design_id"] for r in feas + und if r["mass"][rd] <= 1.01 * m}
                    else:                                  # no winner yet: every undetermined design is a contender
                        ids = {r["design_id"] for r in und}
                    out[(start, T, kind, rd)] = ids
    return out


def winners(rows, T_list=T_LIST):
    """Cheapest FEASIBLE design per (engine/start, T, target, reading), with 1 % near-ties and any cheaper
    UNDETERMINED design listed as unresolved. Engine 1 is reported under both stockout conventions."""
    out = []
    groups = [("ENGINE1", "ENGINE1", ""), ("ENGINE1_corrected", "ENGINE1", "_corrected")] + [(s, s, "") for s in STARTS]
    for label, start, suf in groups:
        for T in T_list:
            for kind in TARGETS:
                for rd in READINGS:
                    rr = [r for r in rows if r["start"] == start and r["T_h"] == T]
                    feas = [r for r in rr if r.get(f"class_{kind}{suf}") == "FEASIBLE"]
                    if not feas:
                        unres = sorted(r["design_id"] for r in rr if r.get(f"class_{kind}{suf}") == "UNDETERMINED")
                        out.append(dict(start=label, T_h=T, target=kind, reading=rd, winner=None, ties=[], unresolved=unres))
                        continue
                    best = min(feas, key=lambda r: r["mass"][rd])
                    ties = [r["design_id"] for r in feas if r is not best and r["mass"][rd] <= 1.01 * best["mass"][rd]]
                    unres = [r["design_id"] for r in rr if r.get(f"class_{kind}{suf}") == "UNDETERMINED"
                             and r["mass"][rd] <= 1.01 * best["mass"][rd]]
                    out.append(dict(start=label, T_h=T, target=kind, reading=rd, winner=best["design_id"],
                                    c=best.get("c"), mass=best["mass"][rd], ties=ties, unresolved=unres))
    return out


def stage3_fallback(rows2, rows3, targets=TARGETS):
    """If, for some (start, T, target, reading), no stage-3 row is FEASIBLE, return the next cheapest stage-2
    FEASIBLE designs (not yet run at stage 3: the cheapest one plus any within 1 % of it) to add, per start."""
    done = {(r["start"], r["design_id"]) for r in rows3}
    add = {}
    for start in STARTS:
        for T in T_LIST:
            for kind in targets:
                for rd in READINGS:
                    r3 = [r for r in rows3 if r["start"] == start and r["T_h"] == T]
                    if not r3 or any(r[f"class_{kind}"] == "FEASIBLE" for r in r3):
                        continue
                    nxt = sorted([r for r in rows2 if r["start"] == start and r["T_h"] == T
                                  and r[f"class_{kind}"] == "FEASIBLE" and (start, r["design_id"]) not in done],
                                 key=lambda r: r["mass"][rd])
                    if nxt:
                        m = nxt[0]["mass"][rd]
                        add.setdefault(start, set()).update(r["design_id"] for r in nxt if r["mass"][rd] <= 1.01 * m)
    return add


def run_stage3(start, ids, R, by_id, n_batches=1):   # n_batches kept for API compatibility; stage 3 is unbatched
    """Adaptive stage-3 runs for one start: double R on unresolved designs up to 32000, debiting the 24 h budget
    before every rerun. Returns (rows, stopped_by_budget)."""
    from experiments import budget
    out, Rk = [], R
    while True:
        rr = []
        for d in ids:
            rr += [r for r in table_rows([(d, by_id[d][0], by_id[d][1])], Rk, OUT / f"stage3_R{Rk}", starts=(start,))
                   if r["start"] != "ENGINE1"]
        unresolved = needs_more_reps(rr)
        if not unresolved or Rk >= 32000:
            return out + rr, False
        cost = budget.q1_runs(len(unresolved), 2 * Rk, start)
        if cost > BUDGET["remaining_h"]:
            for r in rr:
                if r["design_id"] in unresolved:
                    r["stopped"] = "budget"
            return out + rr, True
        BUDGET["remaining_h"] -= cost
        out += [r for r in rr if r["design_id"] not in unresolved]
        Rk *= 2
        ids = sorted(set(unresolved))


def needs_more_reps(rows):
    """Stage-3 stop rule: undetermined for either target, or a target-(a) FEASIBLE row below the 20 % precision rule."""
    return sorted({r["design_id"] for r in rows if "UNDETERMINED" in (r["class_a"], r["class_b"])
                   or (r["class_a"] == "FEASIBLE" and not r.get("resolution_ok", False))})


def _designs_c(cs):
    return [(f"{d}_c{c}", tau_scaled(des, c), c) for c in cs for d, des in q1_designs()]


if __name__ == "__main__":
    stage = sys.argv[1]
    R_DEF = {"stage1": 250, "stage1c": 100, "stage2": 2000, "stage3": 8000, "merge": 0}
    R = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() and stage != "merge" else R_DEF[stage]
    OUT.mkdir(parents=True, exist_ok=True)
    batch = next((a.split("=")[1] for a in sys.argv if a.startswith("--batch=")), None)
    bi, bn = map(int, batch.split("/")) if batch else (1, 1)
    suffix = f"_b{bi}of{bn}" if batch else ""
    from experiments import budget
    FORCE = "--force" in sys.argv

    def apply_gate(est_fn, floor):
        """24 h rule per machine (a batch runs 1/bn of the stage): halve R to the floor, else stop."""
        global R
        R, ok = budget.gate(lambda r: est_fn(r) / bn, R, floor)
        est = est_fn(R) / bn
        print(f"{stage}: R = {R}, estimate {est:.1f} h on this machine", flush=True)
        if not ok and not FORCE:
            sys.exit(f"{stage}: estimate {est:.1f} h > 24 h at the floor R; not run (decide, or pass --force)")
        BUDGET["remaining_h"] = float("inf") if FORCE else max(0.0, 24.0 - est)

    if stage == "stage1":
        apply_gate(budget.q1_stage1, 250)
    elif stage == "stage1c":
        apply_gate(budget.q1_stage1c, 50)
    if stage == "merge":
        name, n = sys.argv[2], int(sys.argv[3])
        save_table(merge_tables(OUT, name, n), name)
    elif stage == "stage1":
        ds = [(d, des, 1.0) for d, des in q1_designs()]
        save_table(table_rows(batch_slice(ds, bi, bn), R, OUT / "stage1"), "stage1", f"stage1_table{suffix}.json")
    elif stage == "stage1c":
        ds = _designs_c(C_SCREEN)
        save_table(table_rows(batch_slice(ds, bi, bn), R, OUT / "stage1c"), "stage1c",
                   f"stage1c_table{suffix}.json")
    elif stage == "stage2":
        rows1 = [dict(r, c=r.get("c", 1.0), design_id=r["design_id"] if "_c" in r["design_id"] else r["design_id"] + "_c1.0")
                 for r in json.loads((OUT / "stage1_table.json").read_text())]
        short = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--short=")), None)
        if short is None:
            rows1 += json.loads((OUT / "stage1c_table.json").read_text())
        keep = stage2_candidates([r for r in rows1 if r["start"] != "ENGINE1"])
        if short is not None:
            flags = [a for a in sys.argv if a.startswith("--short=")]
            if len(flags) != 1 or short < 1:
                sys.exit("--short=K needs one positive K")
            nr = [r for r in rows1 if r["start"] != "ENGINE1"]
            unconv = {("WARM", r["design_id"]) for r in nr if r["start"] == "WARM" and r.get("warm", {}).get("converged") is False}
            keep = short_list(nr, keep, short) | unconv          # unconverged WARM kept as diagnostic runs (Codex r1 #3)
            sel = OUT / f"short_list_K{short}.json"               # frozen selection, fingerprinted before any stage-2 run
            sel.write_text(json.dumps(dict(K=short, T_h=8760, rule="K lightest stage-2 candidates per (start, target), "
                                           "each mass reading, union; plus unconverged WARM",
                                           pairs=sorted(map(list, keep))), indent=1))
            manifest.record(str(sel), dict(K=short), ["experiments/q1.py", "experiments/common.py"],
                            [str(OUT / "stage1_table.json")], [], 0)
            print(f"stage2 --short={short}: {len(keep)} (start, design) pairs ({len(unconv)} unconverged WARM kept)", flush=True)
        by_id = {r["design_id"]: (r["design"], r["c"]) for r in rows1}
        work = []
        for start in STARTS:
            work += [(start, (d, by_id[d][0] if by_id[d][1] != 1.0 else tau_scaled(by_id[d][0], 1.0), by_id[d][1]))
                     for (st, d) in sorted(keep) if st == start]
        base = dict(q1_designs())["s00_o0_p1_r1"]
        sweep = [(f"s00_o0_p1_r1_{p[0]}{p[1]}c{c}", tau_scaled(base, c, parts={p}), c) for c in (0.6, 0.8, 1.2)
                 for p in ((2, 1), (3, 4))]
        work += [(st, x) for x in sweep for st in STARTS]
        apply_gate(lambda r: budget.q1_stage2(len(work), r), 1000)
        mine = batch_slice(work, bi, bn)
        rows = []
        for start, dsc in mine:
            rows += [r for r in table_rows([dsc], R, OUT / "stage2", starts=(start,)) if r["start"] != "ENGINE1"]
        rows += [r for r in rows1 if r["start"] == "ENGINE1"] if bi == 1 else []        # Engine 1 on the full grid
        save_table(rows, "stage2", f"stage2_table{suffix}.json")
    elif stage == "stage3":
        if batch:
            sys.exit("stage3 is not batched (its adaptive and fallback work depends on all contenders)")
        rows2 = json.loads((OUT / "stage2_table.json").read_text())
        cont = stage3_contenders([r for r in rows2 if r["start"] != "ENGINE1"])
        by_id = {r["design_id"]: (r["design"], r.get("c", 1.0)) for r in rows2}
        n_by = {st: len({d for (s_, *_), v in cont.items() if s_ == st for d in v}) for st in STARTS}
        apply_gate(lambda r: budget.q1_stage3(n_by, r), 8000)
        rows = []

        for start in STARTS:
            ids = sorted({d for (st, *_), s_ in cont.items() if st == start for d in s_})
            rows += run_stage3(start, ids, R, by_id, bn)[0]
        while True:                                            # provisional winner failed: try the next feasible ones
            add = stage3_fallback([r for r in rows2 if r["start"] != "ENGINE1"], rows)
            if not add:
                break
            cost = sum(budget.q1_runs(len(v), R, st_) for st_, v in add.items())
            if cost > BUDGET["remaining_h"]:
                print(f"stage3: fallback needs {cost:.1f} h > remaining budget; stopping (results flagged)", flush=True)
                json.dump({st_: sorted(v) for st_, v in add.items()}, open(OUT / "stage3_fallback_not_run.json", "w"))
                break
            BUDGET["remaining_h"] -= cost
            for start, ids in add.items():
                rows += run_stage3(start, sorted(ids), R, by_id, bn)[0]
        rows += [r for r in rows2 if r["start"] == "ENGINE1"]
        save_table(rows, "stage3")
        json.dump(winners(rows), open(OUT / "stage3_winners.json", "w"), indent=1)
