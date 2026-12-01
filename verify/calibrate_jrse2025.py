"""Calibrate our rocket model on the authors' predecessor paper [34] (Jin & Abedin, JRSE 2025, Table 8),
which has a published 3-stage answer, then carry the inferred convention over to the 2026 paper.

[34] Case 1 (GA): payload 12.41 t, route EES-LEO-LLO-LSP, all LOX-LH2 (Isp 450), alpha = 0.09/0.14/0.14,
Table 3 dV: EES->LEO 7900, LEO->LLO 4000, LLO->LSP 2098 m/s.
Published: stage3 mP 8.2 / total 9.4; stage2 40.3 / 46.0; stage1 1378.7 / 1502.8; launch mass 1570.6 t.
Sensitivity (Sec 6.4): Isp 500 -> 757.2 t; Isp 400 -> 6964.9 t; alpha1 0.065 -> 1041 t; alpha1 0.115 -> 3196 t;
alpha2,3 = 0.09 -> 1391 t.
"""
import math
from scipy.optimize import brentq

G0 = 9.81


def stack(payload, dvs, isp, gam):
    """eq (37)-(38) of 2026 == eq (14),(29),(30) of [34]. dvs/gam bottom-up. Returns (total, stages)."""
    above, st = payload, []
    for dv, g in reversed(list(zip(dvs, gam))):
        phi = math.exp(dv / (isp * G0)) - 1
        if phi * g >= 1:
            return math.inf, None
        mP = phi * above / (1 - phi * g)
        st.append((mP, mP * (1 + g)))
        above += mP * (1 + g)
    return above, st[::-1]


P, isp, gam = 12.41, 450, (0.09, 0.14, 0.14)
printed = (7900, 4000, 2098)
tot, st = stack(P, printed, isp, gam)
print(f"[34] with printed Table 3 dV {printed}: total {tot:.1f} t; stages (mP,total) "
      + ", ".join(f"({a:.1f},{b:.1f})" for a, b in st) + "   published 1570.6; (1378.7,1502.8),(40.3,46.0),(8.2,9.4)")

dv1 = brentq(lambda d: stack(P, (d, 4000, 2098), isp, gam)[0] - 1570.6, 7000, 11000)
print(f"Stage-1 dV that reproduces 1570.6 t: {dv1:.1f} m/s")
for d in (9300, 9400, dv1):
    tot, st = stack(P, (d, 4000, 2098), isp, gam)
    print(f"  dV1={d:.0f}: total {tot:.1f} t, stage1 mP {st[0][0]:.1f}, total {st[0][1]:.1f}")

print("\nOut-of-sample check of the inferred stage-1 dV against [34] Sec. 6.4 sensitivities:")
checks = [("Isp 500", dict(isp=500), 757.2), ("Isp 400", dict(isp=400), 6964.9),
          ("alpha1 0.065", dict(gam=(0.065, .14, .14)), 1041), ("alpha1 0.115", dict(gam=(0.115, .14, .14)), 3196),
          ("alpha2,3 0.09", dict(gam=(0.09, .09, .09)), 1391)]
for d in (7900, 9300, dv1):
    row = []
    for name, kw, pub in checks:
        t, _ = stack(P, (d, 4000, 2098), kw.get("isp", isp), kw.get("gam", gam))
        row.append(f"{name}: {t:7.1f} ({100*(t-pub)/pub:+5.1f}%)")
    print(f"  dV1={d:.0f}: " + " | ".join(row))

# Carry over to the 2026 paper: same convention => LEO rocket factor and Moon rocket
print("\n2026 paper with stage-1 dV = %.0f m/s:" % dv1)
print(f"  LEO rocket factor exp(dV/c) = {math.exp(dv1/(450*G0)):.4f}  (paper-implied 8.2267; with 9.4 km/s: 8.4094)")
print(f"  LEO rocket mass = {3000*math.exp(dv1/(450*G0))/1000:.2f} t  (paper 24.68)")
g26 = (0.09, 0.12, 0.13, 0.14)
for lg in (2500, 2730):
    tot, st = stack(16.4115, (dv1, lg, 1540, 1870), 450, g26)
    print(f"  Moon rocket EES-LEO-GTO-LLO-LSP 4xLH2, LEO->GTO={lg}: {tot-16.4115:.1f} t (paper 1499.95)")
tot, _ = stack(16.4115, (dv1, 3430, 640, 1870), 450, g26)
print(f"  EES-LEO-EML2-LLO-LSP 4xLH2: {tot-16.4115:.1f} t;", end=" ")
tot, _ = stack(16.4115, (dv1, 4040, 1870), 450, g26[:3])
print(f"3-stage EES-LEO-LLO-LSP: {tot-16.4115:.1f} t")
