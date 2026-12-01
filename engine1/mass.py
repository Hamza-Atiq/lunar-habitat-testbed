"""Mass ledger for decisions s, p, r and the CM count (design spec 6.3). Gear ratios are ASSUMED readings:
'printed' = paper eqs 37-39/41 as printed (our Fig. 1 reading); 'paper' = implied by the paper's own totals."""
import math

from .data import BASE, TABLE_I

G_TABLE = {"moon": {"printed": 128.1, "paper": 91.4},   # rocket mass per kg lunar payload -> x (1 + G)
           "leo": {"printed": 8.409, "paper": 8.227}}   # total launched mass per kg LEO payload -> x G
SCV_DV_KMS, SCV_ISP, G0 = 6.14, 450.0, 9.81             # LH2 SCV, LEO->LSP (labelled choice)


def cm_event_kg(uv):
    """Eq 43 SCV round trip for one CM unit: 2 (m_uv + m_D) exp(dV / c)."""
    c = SCV_ISP * G0 / 1000.0
    return 2 * (TABLE_I[uv][0] + BASE["m_D_SCV"]) * math.exp(SCV_DV_KMS / c)


def mass_ledger(design, cm_counts, reading, g_table=None):
    g = g_table or G_TABLE
    p, r, s = design.get("p", 1), design.get("r", 1), design.get("s") or {}
    moon = BASE["m_E_PM"] * p + sum(n * TABLE_I[uv][0] for uv, n in s.items())
    leo = r * BASE["m_E_CM"] * (1 + BASE["lam_E_CM"])
    cm = sum(c * cm_event_kg(uv) for uv, c in cm_counts.items())
    out = dict(moon_payload_kg=moon, moon_launched_kg=moon * (1 + g["moon"][reading]),
               leo_payload_kg=leo, leo_launched_kg=leo * g["leo"][reading], cm_log_kg=cm, reading=reading)
    out["total_kg"] = out["moon_launched_kg"] + out["leo_launched_kg"] + cm
    return out
