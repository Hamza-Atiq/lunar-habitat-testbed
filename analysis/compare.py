"""Comparison of Engine 1 (Abedin & Jin equations) and the DES (design spec 6.5, plan Task 12).

PYTHONPATH=. python analysis/compare.py   ->  analysis/compare.md (+ manifest entry)
Reads the latest Q1 stage table/winners in results/q1/, results/q2/q2_table.json (+ q2_table_status.json),
and the saved Q2 HEADLINE case files for realised vs attempted rates.
"""
import json
import pathlib
import re

from engine1.data import POLICY_LIT
from engine1.model import evaluate
from engine1.reference import load_reference

Q1 = pathlib.Path("results/q1")
Q2 = pathlib.Path("results/q2")
STARTS = ("WARM", "EQ-AGE", "NEW")
START_TXT = {"ENGINE1": "Engine 1, paper eq 19", "ENGINE1_corrected": "Engine 1, corrected stockout P{D>=s}",
             "WARM": "DES, habitat running for years (WARM)", "EQ-AGE": "DES, idealised mixed ages (EQ-AGE)",
             "NEW": "DES, new habitat, synchronized (NEW)"}
TARGET_TXT = {"a": "habitat availability >= 0.9999", "b": "part (2,1) position availability >= 0.95"}
T_TXT = {4380: "0.5 y", 8760: "1 y", 13140: "1.5 y", 26280: "3 y"}
MASS_KEYS = ("moon_launched_kg", "leo_launched_kg", "cm_log_kg")


# ---------------------------------------------------------------- helpers
def decomposition(e1, warm, eqage, sync):
    """Availability gaps: Engine 1 - SYNC = formula + initial_state + synchronization (spec 6.4 D)."""
    return dict(formula=e1 - warm, initial_state=warm - eqage, synchronization=eqage - sync, total=e1 - sync)


def parse_design(did):
    m = re.match(r"s(\d)(\d)_o(\d)_p(\d)_r(\d)(?:_c([\d.]+))?(?:_(\d)(\d)c([\d.]+))?$", did or "")
    if not m:
        return dict(raw=did)
    g = m.groups()
    d = dict(s21=int(g[0]), s34=int(g[1]), s_other=int(g[2]), p=int(g[3]), r=int(g[4]), c=float(g[5] or 1.0))
    d["part_c"] = {f"{g[6]},{g[7]}": float(g[8])} if g[6] else {}
    return d


def describe(did):
    if did is None:
        return "no feasible design"
    d = parse_design(did)
    if "raw" in d:
        return str(did)
    pm = f"PM-interval scale c={d['c']:g} (all PM parts)"
    if d["part_c"]:
        (k, v), = d["part_c"].items()
        pm = f"PM-interval scale {v:g} for ({k}) only"
    return (f"spares (2,1)={d['s21']}, (3,4)={d['s34']}, others={d['s_other']}; renewal servers p={d['p']}, "
            f"repair servers r={d['r']}; {pm}")


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.3f}%"


def _t(x, nd=1):
    return "n/a" if x is None else f"{x / 1000:.{nd}f}"


def decision_changes(win, T, target, reading):
    by = {w["start"]: w for w in win if w["T_h"] == T and w["target"] == target and w["reading"] == reading}
    e1 = by.get("ENGINE1", {}).get("winner")
    out = {s: describe(by[s]["winner"]) if s in by else "not run" for s in ["ENGINE1", "ENGINE1_corrected", *STARTS]}
    out["changes_vs_engine1"] = {s: (by[s]["winner"] != e1) for s in STARTS if s in by}
    out["unresolved"] = {s: by[s].get("unresolved", []) for s in by}
    out["ties"] = {s: by[s].get("ties", []) for s in by}
    out["winner_id"] = {s: by[s].get("winner") for s in by}
    out["mass"] = {s: by[s].get("mass") for s in by}
    return out


def _row(rows, did, start, T):
    alt = {did, did[:-5] if did and did.endswith("_c1.0") else (did or "") + "_c1.0"}   # stage-1 ids lack "_c1.0"
    rr = [r for r in rows if r["design_id"] in alt and r["start"] == start and r["T_h"] == T]
    return rr[0] if rr else None


# ---------------------------------------------------------------- Q1
def q1_section(rows, win, stage):
    L = ["## Q1: does a new habitat change the design decisions?\n",
         f"Source: `results/q1/{stage}_table.json` and `{stage}_winners.json`. 'Cheapest' = least launched mass of the "
         "decision-dependent terms (design spec §6.3 ledger), shown under both gear-ratio readings ('paper' = implied "
         "by the paper's totals, 'printed' = the printed rocket equations). The design space adds `others` (spare level "
         "of the 22 other parts), our addition to the paper's design space (ledger ruling).\n"]
    for target in ("a", "b"):
        for T in (4380, 8760, 13140, 26280):
            for rd in ("paper", "printed"):
                dc = decision_changes(win, T, target, rd)
                L.append(f"\n### Target {target} ({TARGET_TXT[target]}), mission {T_TXT[T]}, {rd} reading\n")
                L.append("| Engine / start | Cheapest design meeting the target | Launched mass t (Moon + LEO + CM logistics) "
                         "| Differs from Engine 1? | Near-ties (1 %) | Unresolved |")
                L.append("|---|---|---|---|---|---|")
                for s in ["ENGINE1", "ENGINE1_corrected", *STARTS]:
                    wid = dc["winner_id"].get(s)
                    src = "ENGINE1" if s.startswith("ENGINE1") else s
                    r = _row(rows, wid, src, T) if wid else None
                    if r and r.get("mass_parts"):
                        mp = r["mass_parts"][rd]
                        mtxt = f"{_t(r['mass'][rd])} ({' + '.join(_t(mp[k], 2) for k in MASS_KEYS)})"
                    else:
                        mtxt = _t(dc["mass"].get(s)) if dc["mass"].get(s) else "-"
                    ch = dc["changes_vs_engine1"].get(s)
                    L.append(f"| {START_TXT[s]} | {dc[s]} | {mtxt} | {'' if ch is None else ('yes' if ch else 'no')} | "
                             f"{', '.join(dc['ties'].get(s, [])) or '-'} | {len(dc['unresolved'].get(s, []))} |")
    return "\n".join(L)


def engine1_design_in_des(rows, win):
    """What the DES says about the design Engine 1 would choose (the decision a designer would make from the paper)."""
    L = ["\n## The design Engine 1 chooses, evaluated in the DES (1 y mission, paper reading)\n",
         "| Target | Engine 1 design | DES start | Habitat unavailability (95% CI) | Part (2,1) availability | Meets target in DES? |",
         "|---|---|---|---|---|---|"]
    for target in ("a", "b"):
        wid = decision_changes(win, 8760, target, "paper")["winner_id"].get("ENGINE1")
        for s in STARTS:
            r = _row(rows, wid, s, 8760) if wid else None
            if r is None:
                L.append(f"| {target} | {describe(wid)} | {s} | not simulated at this stage | | |")
                continue
            ci = r.get("U_hab_ci95") or [None, None]
            L.append(f"| {target} | {describe(wid)} | {s} | {_pct(r['U_hab'])} [{_pct(ci[0])}, {_pct(ci[1])}] | "
                     f"{r['A_pos21']:.4f} | {r['class_' + target]} |")
    return "\n".join(L)


def pm_schedule_section(win):
    L = ["\n## Q1 PM schedule: preferred interval scale vs Engine 1's TAU-MINCM (c = 1)\n",
         "| Target | Mission | Engine / start | Winner's PM scale |", "|---|---|---|---|"]
    for target in ("a", "b"):
        for T in (8760, 26280):
            dc = decision_changes(win, T, target, "paper")
            for s in ["ENGINE1", "ENGINE1_corrected", *STARTS]:
                d = parse_design(dc["winner_id"].get(s))
                txt = "-" if "raw" in d else (f"{list(d['part_c'].values())[0]:g} for ({list(d['part_c'])[0]}) only"
                                              if d["part_c"] else f"{d['c']:g}")
                L.append(f"| {target} | {T_TXT[T]} | {START_TXT[s]} | {txt} |")
    return "\n".join(L)


def decomposition_section(rows):
    L = ["\n## Decomposition D at the Q1 baseline designs (1 y)\n",
         "Engine 1 − SYNC = (Engine 1 − WARM: steady-state formula approximation) + (WARM − EQ-AGE: initial system state) "
         "+ (EQ-AGE − SYNC: age synchronization). Habitat availability (mean over habitats).\n",
         "| Design | Engine 1 | WARM | EQ-AGE | NEW (SYNC) | formula | initial state | synchronization | total |",
         "|---|---|---|---|---|---|---|---|---|"]
    for did in ("s00_o0_p1_r1_c1.0", "s00_o1_p1_r1_c1.0", "s00_o2_p1_r1_c1.0"):
        e, w, q, n = (_row(rows, did, s, 8760) for s in ("ENGINE1", "WARM", "EQ-AGE", "NEW"))
        if not all((e, w, q, n)):
            L.append(f"| {did} | not all starts available at this stage | | | | | | | |")
            continue
        A = lambda r: r.get("A_hab_mean", 1 - r["U_hab"])          # identical by definition (stage-1 rows lack it)
        D = decomposition(e["A_LH"], A(w), A(q), A(n))
        L.append(f"| {describe(did)} | {e['A_LH']:.6f} | {A(w):.6f} | {A(q):.6f} | "
                 f"{A(n):.6f} | {D['formula']:+.6f} | {D['initial_state']:+.6f} | "
                 f"{D['synchronization']:+.6f} | {D['total']:+.6f} |")
    return "\n".join(L)


# ---------------------------------------------------------------- Q2
def q2_section(rows, group):
    rr = [r for r in rows if r["group"] == group and r["T_h"] == 8760]
    L = [f"\n### Q2 group `{group}`, mission 1 y\n",
         "| Policy | Habitat unavailability (95% CI) | Change vs SYNC | Worst habitat A | Outage h | PM | CM | "
         "First-PM advances | Crew h | Peak 7-day crew h | Peak renewal queue | Peak repair queue | Stockout fraction | "
         "Mass t (paper) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rr, key=lambda r: (r["policy"] != "SYNC/all", r["policy"] == "WARM", r["policy"])):
        U = r["U_hab"]
        if r.get("U_hab_vs_SYNC"):
            d, lab = r["U_hab_vs_SYNC"], "paired"
        elif r.get("U_hab_vs_SYNC_unpaired"):
            d, lab = r["U_hab_vs_SYNC_unpaired"], "unpaired"
        else:
            d, lab = None, ""
        dtxt = "reference" if d is None else (f"{100 * d['mean']:+.3f} pts [{100 * d['ci95'][0]:+.3f}, "
                                              f"{100 * d['ci95'][1]:+.3f}] ({lab})")
        g = lambda k: r[k]["mean"] if k in r else None
        f1 = lambda x: "n/a" if x is None else f"{x:.1f}"
        L.append(f"| {r['policy']} | {_pct(U['mean'])} [{_pct(U['ci95'][0])}, {_pct(U['ci95'][1])}] | {dtxt} | "
                 f"{g('A_hab_worst'):.4f} | {f1(g('hab_outage_h'))} | {f1(g('n_pm'))} | {f1(g('n_cm'))} | "
                 f"{f1(g('n_first_pm_adv'))} | {f1(g('crew_h'))} | {f1(g('crew_h_peak7d'))} | {f1(g('renew_q_peak'))} | "
                 f"{f1(g('repair_q_peak'))} | {g('stockout_frac'):.3f} | {_t(g('mass_paper'))} |")
    return "\n".join(L)


def sensitivity_section(q2):
    L = ["\n## Q2 sensitivity: does staggering (STAG-U) still help? (1 y, paired change in habitat unavailability)\n",
         "| Variant | SYNC unavailability | STAG-U − SYNC (95% CI) | Same conclusion as the baseline? |", "|---|---|---|---|"]
    base_sign = None
    for g in ("HEADLINE_s00_o1", "SENS_operating_age", "SENS_k_ARM_n-1", "SENS_s_other0"):
        rr = {r["policy"]: r for r in q2 if r["group"] == g and r["T_h"] == 8760}
        if "SYNC/all" not in rr or "STAG-U/all" not in rr:
            L.append(f"| {g} | not available | | |")
            continue
        d = rr["STAG-U/all"]["U_hab_vs_SYNC"]
        sign = "helps" if d["ci95"][1] < 0 else ("hurts" if d["ci95"][0] > 0 else "no resolved effect")
        if g.startswith("HEADLINE"):
            base_sign = sign
        L.append(f"| {g} | {_pct(rr['SYNC/all']['U_hab']['mean'])} | {100 * d['mean']:+.3f} pts "
                 f"[{100 * d['ci95'][0]:+.3f}, {100 * d['ci95'][1]:+.3f}] ({sign}) | "
                 f"{'baseline' if g.startswith('HEADLINE') else ('yes' if sign == base_sign else 'NO: decision flips')} |")
    return "\n".join(L)


def rates_section():
    """Realised vs attempted removal rates per part (finite stock), from the Q2 baseline SYNC and WARM case files."""
    L = ["\n## Finite-stock removal rates, Q2 baseline (1 y): realised vs attempted (= realised / position up-fraction)\n",
         "| Part | SYNC realised /y | SYNC attempted /y | WARM realised /y | WARM attempted /y |", "|---|---|---|---|---|"]
    files = {"SYNC": Q2 / "HEADLINE_s00_o1__SYNC_all_calendar.json", "WARM": Q2 / "HEADLINE_s00_o1__WARM.json"}
    if not all(f.exists() for f in files.values()):
        return "\n".join(L + ["| not available yet | | | | |"])
    rates = {}
    for k, f in files.items():
        sl = json.loads(f.read_text())["8760"]["slim"]
        rates[k] = {}
        for uv in sl[0]["n_cm"]:
            real = sum(x["n_cm"][uv] + x["n_pm"][uv] for x in sl) / len(sl)
            up = sum(x["A_pos"][uv] for x in sl) / len(sl)
            rates[k][uv] = (real, real / up if up > 0 else None)
    for uv in rates["SYNC"]:
        (a, b), (c, d) = rates["SYNC"][uv], rates["WARM"][uv]
        L.append(f"| ({uv}) | {a:.2f} | {b:.2f} | {c:.2f} | {d:.2f} |")
    return "\n".join(L)


# ---------------------------------------------------------------- findings and sensitivity
def findings(rows, win, q2, stage=None):
    F = ["## Plain-language findings (generated from the tables below; 'below resolution' means the simulation "
         "cannot yet tell the difference from zero)\n"]
    if win:
        for target in ("a", "b"):
            dc = decision_changes(win, 8760, target, "paper")
            none = [START_TXT[s] for s in STARTS if s in dc["winner_id"] and dc["winner_id"][s] is None]
            changed = [START_TXT[s] for s, v in dc["changes_vs_engine1"].items() if v and dc["winner_id"].get(s)]
            same = [START_TXT[s] for s, v in dc["changes_vs_engine1"].items() if not v]
            F.append(f"- **Q1, target {target} ({TARGET_TXT[target]}), 1-year mission.** Engine 1 (the paper's formulas) "
                     f"picks: {dc['ENGINE1']}. "
                     + (f"The simulation picks a different design for: {', '.join(changed)}. " if changed else "")
                     + (f"It agrees for: {', '.join(same)}. " if same else "")
                     + (f"No design in the grid evaluated so far ({stage or 'unknown stage'}"
                        + (", screening only: PM-scale options and later stages not yet included" if stage != "stage3" else "")
                        + f") meets the target for: {', '.join(none)}." if none else ""))
    F.append("")
    head = {r["policy"]: r for r in q2 if r["group"] == "HEADLINE_s00_o1" and r["T_h"] == 8760}
    if "SYNC/all" in head and "STAG-U/all" in head:
        d = head["STAG-U/all"]["U_hab_vs_SYNC"]
        res = "below resolution" if d["ci95"][0] <= 0 <= d["ci95"][1] else "resolved"
        F.append(f"- **Q2, baseline (no spares for (2,1) and (3,4), 1 spare for every other part), 1-year mission.** "
                 f"With every unit new and on the same PM clock, the habitats are down {_pct(head['SYNC/all']['U_hab']['mean'])} "
                 f"of the time. Staggering the first PM (STAG-U) changes this by {100 * d['mean']:+.3f} percentage points "
                 f"(95% CI {100 * d['ci95'][0]:+.3f} to {100 * d['ci95'][1]:+.3f}; {res}). This finding is conditional on "
                 f"that spare level; see the s_other = 0 sensitivity row.")
    return "\n".join(F)


def reconstructed_input_sensitivity():
    base = load_reference("BASELINE")
    lit = dict(base, policy=POLICY_LIT)
    amax = load_reference("LIT_AMAX")
    out = ["\n## Reconstructed-input sensitivity (Engine 1)\n",
           "| Inputs | A_LH (paper eq 19) | A_LH (corrected) | lambda_p /y | lambda_r /y |", "|---|---|---|---|---|"]
    for name, d in (("BASELINE: R12 + TAU-MINCM (used in all experiments)", base),
                    ("LIT policy ((3,5) as CM) + TAU-MINCM", lit), ("LIT + TAU-AMAX", amax)):
        e, ec = evaluate(d), evaluate(dict(d, stockout="corrected"))
        out.append(f"| {name} | {e['A_LH']:.7f} | {ec['A_LH']:.7f} | {e['lam_p']:.2f} | {e['lam_r']:.2f} |")
    return "\n".join(out)


def latest_stage():
    for st in ("stage3", "stage2", "stage1"):
        if (Q1 / f"{st}_table.json").exists():
            return st
    return None


def main():
    st = latest_stage()
    q2f, q2s = Q2 / "q2_table.json", Q2 / "q2_table_status.json"
    status = json.loads(q2s.read_text()) if q2s.exists() else {"complete": False, "missing_groups": ["(not built)"]}
    q2 = json.loads(q2f.read_text()) if q2f.exists() else []
    rows, win = [], []
    if st:
        rows = json.loads((Q1 / f"{st}_table.json").read_text())
        wf = Q1 / f"{st}_winners.json"
        if not wf.exists():
            from experiments.q1 import winners
            wf.write_text(json.dumps(winners(rows), indent=1))
        win = json.loads(wf.read_text())
    parts = ["# Engine 1 vs DES: comparison report\n",
             "Engine 1 = the published equations of A. Abedin and T. Jin (IEEE Trans. Reliability, 2026), reproduced "
             "exactly. DES = our discrete-event simulation, implemented twice independently (Claude, Codex) and "
             "cross-checked. Our contribution is the new-start and PM-synchronization analysis and the DES; the model, "
             "data and design questions are the authors'. Reconstructed inputs: b = 5 habitats, the R12 policy ((3,5) as "
             "PM) and the tau vectors (the paper prints tau only as bars).\n",
             f"**Status.** Q1 stage used: `{st}`" + (" (screening stage, not final)" if st != "stage3" else "")
             + f". Q2 complete: {status['complete']}" + (f" (missing groups: {', '.join(status['missing_groups'])})"
                                                          if not status["complete"] else "") + ".\n",
             findings(rows, win, q2, st)]
    if st:
        parts += [q1_section(rows, win, st), engine1_design_in_des(rows, win), pm_schedule_section(win),
                  decomposition_section(rows)]
    if q2:
        parts.append("\n## Q2: synchronized vs staggered first PM\n\nAll Q2 groups use `others` = 1 spare per part "
                     "unless named otherwise (ledger ruling); findings are conditional on that spare level.")
        parts += [q2_section(q2, g) for g in sorted({r["group"] for r in q2})]
        parts += [sensitivity_section(q2), rates_section()]
    parts.append(reconstructed_input_sensitivity())
    out = pathlib.Path("analysis/compare.md")
    out.write_text("\n".join(parts) + "\n", encoding="utf-8")
    from experiments import manifest
    manifest.record(str(out), {"report": "compare", "q1_stage": st, "q2_status": status}, ["analysis/compare.py"],
                    [str(p) for p in ([Q1 / f"{st}_table.json"] if st else []) + [q2f] if p.exists()], [], effective_R=0)
    print("written", out)


if __name__ == "__main__":
    main()
