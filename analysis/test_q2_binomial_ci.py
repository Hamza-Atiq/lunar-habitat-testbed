from analysis.q2_binomial_ci import exact_ci, outage_rows


def test_exact_ci_edges_and_middle():
    lo, hi = exact_ci(32000, 32000)
    assert hi == 1.0 and 0.9998 < lo < 0.99990          # all replays had an outage: not a zero-width interval
    lo, hi = exact_ci(0, 32000)
    assert lo == 0.0 and 0 < hi < 0.0002
    lo, hi = exact_ci(221, 32000)
    assert lo < 221 / 32000 < hi


def test_outage_rows_recovers_counts():
    rows = [dict(policy="P", T_h=8760, R=32000, any_outage=dict(mean=221 / 32000, se=0.0, ci95=[0, 0]))]
    out = outage_rows(rows)
    assert out[0]["k"] == 221 and out[0]["n"] == 32000 and out[0]["ci95_exact"][0] < out[0]["p"] < out[0]["ci95_exact"][1]
