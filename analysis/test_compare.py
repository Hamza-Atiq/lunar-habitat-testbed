from analysis.compare import decomposition


def test_decomposition_sums():
    d = decomposition(e1=0.9488, warm=0.9501, eqage=0.9528, sync=0.8966)
    assert abs(d["formula"] + d["initial_state"] + d["synchronization"] - (0.9488 - 0.8966)) < 1e-12
    assert abs(d["formula"] - (0.9488 - 0.9501)) < 1e-12


def _w(start, target, reading, winner, mass=1.0, ties=(), unresolved=()):
    return dict(start=start, T_h=8760, target=target, reading=reading, winner=winner, mass=mass, ties=list(ties),
                unresolved=list(unresolved), c=1.0)


def test_decision_changes_flags_differences_and_unresolved():
    from analysis.compare import decision_changes
    win = [_w("ENGINE1", "b", "paper", "s00_o0_p2_r1_c1.0"), _w("ENGINE1_corrected", "b", "paper", "s00_o0_p2_r1_c1.0"),
           _w("WARM", "b", "paper", "s40_o0_p1_r1_c1.0"), _w("EQ-AGE", "b", "paper", "s40_o0_p1_r1_c1.0"),
           _w("NEW", "b", "paper", None, unresolved=())]
    rows = decision_changes(win, T=8760, target="b", reading="paper")
    assert rows["changes_vs_engine1"] == {"WARM": True, "EQ-AGE": True, "NEW": True}
    assert rows["NEW"] == "no feasible design"


def test_parse_design_id():
    from analysis.compare import parse_design
    assert parse_design("s12_o1_p2_r1_c0.8") == dict(s21=1, s34=2, s_other=1, p=2, r=1, c=0.8, part_c={})


def test_q2_rows_markdown_contains_policies():
    from analysis.compare import q2_section
    row = lambda pol, U: dict(group="HEADLINE_s00_o1", policy=pol, T_h=8760, R=10,
                              **{k: dict(mean=v, se=0.0, ci95=[v, v]) for k, v in dict(
                                  U_hab=U, A_hab_worst=0.9, hab_outage_h=5.0, n_pm=10, n_first_pm_adv=2, crew_h_peak7d=4,
                                  renew_q_peak=3, stockout_frac=0.5, mass_paper=1e5).items()},
                              **({"U_hab_vs_SYNC": dict(mean=U - 0.06, se=0.001, ci95=[U - 0.062, U - 0.058])}
                                 if pol not in ("SYNC/all", "WARM") else {}))
    md = q2_section([row("SYNC/all", 0.06), row("STAG-U/all", 0.0), row("WARM", 0.0)], group="HEADLINE_s00_o1")
    assert "STAG-U/all" in md and "SYNC/all" in md and "6.000%" in md


def test_parse_per_part_sweep_id():
    from analysis.compare import parse_design, describe
    d = parse_design("s00_o0_p1_r1_21c0.6")
    assert d["c"] == 1.0 and d["part_c"] == {"2,1": 0.6}
    assert "(2,1) only" in describe("s00_o0_p1_r1_21c0.6")


def test_q2_section_labels_unpaired_warm_and_incomplete_flag():
    from analysis.compare import q2_section
    base = {k: dict(mean=1.0, se=0.0, ci95=[1.0, 1.0]) for k in (
        "U_hab", "A_hab_worst", "hab_outage_h", "n_pm", "n_cm", "n_first_pm_adv", "crew_h", "crew_h_peak7d",
        "renew_q_peak", "repair_q_peak", "stockout_frac", "mass_paper", "mass_printed")}
    w = dict(group="g", policy="WARM", T_h=8760, R=2, U_hab_vs_SYNC_unpaired=dict(mean=0.0, se=0.0, ci95=[0, 0]), **base)
    s = dict(group="g", policy="SYNC/all", T_h=8760, R=2, **base)
    md = q2_section([s, w], group="g")
    assert "unpaired" in md


def test_findings_separate_no_feasible_from_different_design():
    from analysis.compare import findings
    win = [_w("ENGINE1", "a", "paper", "s00_o0_p1_r1_c1.0"), _w("WARM", "a", "paper", "s10_o0_p1_r1_c1.0"),
           _w("EQ-AGE", "a", "paper", "s00_o0_p1_r1_c1.0"), _w("NEW", "a", "paper", None)]
    txt = findings([], win, [])
    line = [l for l in txt.splitlines() if "target a" in l][0]
    assert "different design for: DES, habitat running for years (WARM)." in line
    assert "meets the target for: DES, new habitat, synchronized (NEW)" in line and "No design in the grid" in line


def test_findings_qualify_by_stage():
    from analysis.compare import findings
    win = [_w("ENGINE1", "a", "paper", "s00_o0_p1_r1_c1.0"), _w("NEW", "a", "paper", None)]
    txt = findings([], win, [], stage="stage1")
    assert "grid evaluated so far (stage1" in txt
