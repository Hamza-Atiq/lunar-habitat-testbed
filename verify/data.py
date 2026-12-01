"""Input data transcribed from Abedin & Jin, IEEE TR 2026 (Tables I, II, Fig. 1, Sec. VI-A).

Every value here is read from the paper. Anything assumed is marked ASSUMED.
"""

# Table I: part -> (m_uv kg, t_HR hour, alpha 1/year, beta, MTBF year (paper), policy)
TABLE_I = {
    (1, 1): (57.4, 3.6, 0.287, 2.51, 3.09, "CM"),
    (1, 2): (39.3, 3.8, 0.128, 1.71, 6.98, "PM"),
    (1, 3): (50.0, 4.0, 0.022, 2.55, 39.91, "PM"),
    (1, 4): (36.8, 3.1, 0.111, 3.40, 8.08, "CM"),
    (1, 5): (27.6, 19.0, 0.197, 2.31, 4.50, "PM"),
    (1, 6): (87.4, 3.1, 0.180, 3.23, 4.99, "CM"),
    (1, 7): (39.2, 3.9, 0.131, 1.23, 7.05, "CM"),
    (1, 8): (49.2, 3.7, 0.194, 3.27, 4.62, "CM"),
    (2, 1): (13.9, 4.8, 0.950, 1.90, 0.93, "PM"),
    (2, 2): (38.4, 4.3, 0.036, 2.48, 24.54, "PM"),
    (2, 3): (12.6, 3.7, 0.091, 1.27, 10.22, "CM"),
    (2, 4): (42.9, 4.7, 0.101, 1.99, 8.80, "CM"),
    (2, 5): (35.0, 3.2, 0.050, 1.54, 17.83, "CM"),
    (3, 1): (46.5, 2.5, 0.168, 1.18, 5.62, "PM"),
    (3, 2): (32.6, 2.5, 0.078, 2.19, 11.33, "CM"),
    (3, 3): (36.8, 2.4, 0.103, 2.00, 8.64, "PM"),
    (3, 4): (136.7, 14.0, 0.264, 2.91, 3.37, "PM"),
    (3, 5): (34.6, 0.8, 0.205, 2.59, 4.25, "CM"),
    (3, 6): (23.1, 2.1, 0.055, 2.35, 16.00, "CM"),
    (4, 1): (5.1, 2.1, 0.023, 1.60, 39.56, "CM"),
    (4, 2): (7.5, 4.7, 0.086, 1.40, 10.57, "PM"),
    (4, 3): (12.5, 5.0, 0.019, 1.39, 49.05, "PM"),
    (4, 4): (54.2, 2.8, 0.009, 1.61, 95.05, "CM"),
    (4, 5): (11.9, 5.2, 0.060, 3.34, 14.93, "PM"),
}
SUBSYS = {1: "WRM", 2: "ARM", 3: "OGM", 4: "TCM"}

# Table II: f -> (name, Isp s, gamma for k=1..4)
TABLE_II = {
    1: ("LH2-LOX", 450, (0.09, 0.12, 0.13, 0.14)),
    2: ("RP1-LOX", 350, (0.068, 0.07, 0.075, 0.08)),
    3: ("MMH-N2O4", 310, (0.11, 0.12, 0.125, 0.13)),
    4: ("LCH4-LOX", 355, (0.085, 0.09, 0.095, 0.10)),
}
G0 = 9.81  # m/s^2, stated in nomenclature

# Sec. VI-A baseline parameters
BASE = dict(
    t_MS=1.0,          # year
    t_ML=5 / 365.0,    # year (5 days one-way LEO<->Moon)
    mu_p=365.0,        # part/year (1 part/day)
    mu_r=0.333 * 365,  # part/year
    R_min=0.95,
    q=20,
    k=(1, 1, 1, 1),
    b=5,               # habitats; ASSUMED from Table V case 16 ("Increasing b from 5 to 10")
    m_D_SCV=150.0,     # kg
    m_E_PM=400.0,      # kg per renewal server
    m_E_CM=600.0,      # kg per repair server
    lam_E_CM=4.0,
)

# Fig. 1 delta-V (km/s). Read from the 400-dpi render. Arcs drawn with arrowheads at both ends
# are treated as symmetric. READING UNCERTAINTIES are flagged in the comments.
NODES = {1: "EES", 2: "LEO", 3: "GTO", 4: "GEO", 5: "EML1", 6: "EML2", 7: "EML4/5", 8: "LLO", 9: "LSP"}
ARCS_DIRECTED = {(1, 2): 9.4, (8, 9): 1.87}
# LEO<->GTO has two separate one-way lines labelled 2.73 and 2.5; which is which is ambiguous.
LEO_GTO_OPTIONS = {"2->3=2.73, 3->2=2.5": ((2, 3, 2.73), (3, 2, 2.5)),
                   "2->3=2.5, 3->2=2.73": ((2, 3, 2.5), (3, 2, 2.73))}
ARCS_SYM = {
    (3, 4): 1.83, (3, 5): 1.27, (3, 8): 1.54, (3, 6): 0.93, (3, 7): 1.47,
    (2, 4): 4.33, (4, 7): 1.71, (4, 5): 1.38, (4, 8): 2.05,
    (5, 7): 0.33, (5, 6): 0.14, (5, 8): 0.64,
    (7, 6): 0.34, (6, 8): 0.64,
    (7, 8): 0.98, (2, 8): 4.04,
}
# Zoomed reading: LEO<->EML1 has two lines (3.77, 4.54); LEO<->EML4/5 two lines (3.97, 4.81);
# LEO<->EML2 two arcs (upper 3.64, lower 3.43). Direction of each pair is ambiguous -> both tested.
# Fig. 1 thus carries 26 delta-V labels, not the 23 stated in the abstract/Sec. I.
ARCS_AMBIG = {(2, 5): (3.77, 4.54), (2, 7): (3.97, 4.81), (2, 6): (3.43, 3.64)}
