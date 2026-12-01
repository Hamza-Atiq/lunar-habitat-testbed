"""Paper data (copied from verify/data.py, which stays the audit trail) and policy conventions."""
from scipy.special import gamma

# Table I: (u,v) -> (mass kg, t_HR h, alpha /year, beta, MTBF years, policy)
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

# Sec. VI-A baseline (years). b = 5 is ASSUMED (Table V case 16 wording).
BASE = dict(t_MS=1.0, t_ML=5 / 365.0, mu_p=365.0, mu_r=0.333 * 365, R_min=0.95, q=20,
            k=(1, 1, 1, 1), b=5, m_D_SCV=150.0, m_E_PM=400.0, m_E_CM=600.0, lam_E_CM=4.0)

POLICY_LIT = {uv: rec[5] for uv, rec in TABLE_I.items()}       # Table I as printed (11 PM)
POLICY_R12 = {**POLICY_LIT, (3, 5): "PM"}                 # RECONSTRUCTED: (3,5) as PM (Figs 7-8)
S_INF = 10 ** 6
HOURS = 8760.0


def pm_parts(policy):
    return [uv for uv in TABLE_I if policy[uv] == "PM"]


def mtbf(uv, alpha_scale=1.0, alpha=None, beta=None):
    a = (TABLE_I[uv][2] if alpha is None else alpha) * alpha_scale
    be = TABLE_I[uv][3] if beta is None else beta
    return gamma(1 + 1 / be) / a


def uv_key(uv):
    return f"{uv[0]},{uv[1]}"


def parse_uv(s):
    u, v = s.split(",")
    return int(u), int(v)
