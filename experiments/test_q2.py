from experiments.q2 import design, metrics, table


def test_design_spares():
    d = design(2, 1)
    assert d["s"]["2,1"] == 2 and d["s"]["3,4"] == 1 and d["s"]["4,4"] == 1


def test_table_paired_diff_zero_for_identical():
    sl = dict(U_hab=0.1, A_pos={"2,1": 0.9, "3,4": 1.0}, n_pm={"2,1": 3, "3,4": 0}, n_first_pm_adv={"2,1": 1},
              n_cm={"2,1": 1, "3,4": 0}, crew_h_peak7d=5.0, crew_h=9.0, renew_q_peak=2, repair_q_peak=0,
              stockouts={"2,1": 1, "3,4": 0}, demands={"2,1": 4, "3,4": 0}, A_hab_worst=0.8, hab_outage_h=1.0,
              hab_outages=1, any_outage=True, mass_total={"printed": 1.0, "paper": 2.0})
    rep = {str(T): {"slim": [sl, dict(sl, U_hab=0.2)]} for T in (4380, 8760, 13140, 26280)}
    rows = table("t", {"SYNC/all": rep, "STAG-U/all": rep})
    r = [x for x in rows if x["policy"] == "STAG-U/all"][0]
    assert r["U_hab_vs_SYNC"]["mean"] == 0.0 and abs(r["stockout_frac"]["mean"] - 0.25) < 1e-12


def test_groups_cover_all_once():
    from experiments.q2 import GROUPS
    names = [g[0] for g in GROUPS]
    assert len(names) == len(set(names)) == 13
    assert names[0] == "s00_o1" and "HEADLINE_s00_o1" in names and "SENS_s_other0" in names


def test_table_has_ci_outage_workload_and_unpaired_warm_diff():
    sl = dict(U_hab=0.1, A_pos={"2,1": 0.9, "3,4": 0.95}, n_pm={"2,1": 3, "3,4": 1}, n_first_pm_adv={"2,1": 1, "3,4": 0},
              n_cm={"2,1": 1, "3,4": 0}, crew_h_peak7d=5.0, crew_h=20.0, renew_q_peak=2, repair_q_peak=1,
              stockouts={"2,1": 1, "3,4": 0}, demands={"2,1": 4, "3,4": 1}, A_hab_worst=0.8, hab_outage_h=10.0,
              hab_outages=2, any_outage=True, mass_total={"printed": 1.0, "paper": 2.0})
    rep = {str(T): {"slim": [sl, dict(sl, U_hab=0.2)]} for T in (4380, 8760, 13140, 26280)}
    warm = {str(T): {"slim": [dict(sl, U_hab=0.0), dict(sl, U_hab=0.0)]} for T in (4380, 8760, 13140, 26280)}
    rows = table("t", {"SYNC/all": rep, "STAG-U/all": rep, "WARM": warm})
    r = [x for x in rows if x["policy"] == "STAG-U/all" and x["T_h"] == 8760][0]
    assert r["U_hab"]["ci95"][0] <= r["U_hab"]["mean"] <= r["U_hab"]["ci95"][1]
    assert r["hab_outage_h"]["mean"] == 10.0 and r["crew_h"]["mean"] == 20.0 and r["n_pm_2,1"]["mean"] == 3
    w = [x for x in rows if x["policy"] == "WARM" and x["T_h"] == 8760][0]
    assert abs(w["U_hab_vs_SYNC_unpaired"]["mean"] - (0.0 - 0.15)) < 1e-12


def test_rebuild_reads_saved_case_files(tmp_path, monkeypatch):
    import json
    from experiments import q2
    monkeypatch.setattr(q2, "OUT", tmp_path)
    sl = dict(U_hab=0.1, A_pos={"2,1": 0.9, "3,4": 1.0}, n_pm={"2,1": 3, "3,4": 0}, n_first_pm_adv={"2,1": 1},
              n_cm={"2,1": 1, "3,4": 0}, crew_h_peak7d=5.0, crew_h=9.0, renew_q_peak=2, repair_q_peak=0,
              stockouts={"2,1": 1, "3,4": 0}, demands={"2,1": 4, "3,4": 0}, A_hab_worst=0.8, hab_outage_h=1.0,
              hab_outages=1, any_outage=True, mass_total={"printed": 1.0, "paper": 2.0})
    data = {str(T): {"summary": {}, "slim": [sl, sl]} for T in (4380, 8760, 13140, 26280)}
    for pol, scope in (("SYNC", "all"), ("STAG-U", "all")):
        (tmp_path / f"g__{pol}_{scope}_calendar.json").write_text(json.dumps(data))
    rows = q2.rebuild_group("g", [("SYNC", "all"), ("STAG-U", "all")], warm=False, aging="calendar")
    assert {r["policy"] for r in rows} == {"SYNC/all", "STAG-U/all"} and len(rows) == 8


def test_rebuild_all_flags_missing_groups(tmp_path, monkeypatch):
    from experiments import q2
    monkeypatch.setattr(q2, "OUT", tmp_path)
    rows, missing = q2.rebuild_all()
    assert len(missing) == len(q2.GROUPS) and rows == []


def test_mass_components_recomputed_from_n_cm():
    from experiments.q2 import mass_components
    m = mass_components({"s": {"2,1": 1}}, {"2,1": 2, "3,4": 0}, "paper")
    assert m["cm_log_kg"] > 0 and m["moon_payload_kg"] == 400 + 13.9
