from analysis.verification_numbers import extract


def test_extract_values():
    v = extract()
    assert v["rocket_printed_eqs_4xLH2_t"] == 2101.60
    assert v["rocket_paper_t"] == 1499.95
    assert v["lch4_max_single_stage_dv_kms"] == 8.87
    assert v["A_LH_max_s0_paper_stockout"] == 0.9999719
    assert v["A_LH_max_s0_corrected_stockout"] == 0.9973734
