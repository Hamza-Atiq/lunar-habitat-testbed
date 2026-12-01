"""Which reading of eqs (37)-(39) reproduces the paper's Moon-rocket mass of 1499.95 t?
Route EES->LEO->GTO->LLO->LSP (dV 9.4, 2.5|2.73, 1.54, 1.87), paper fuels LCH4 + 3x LH2."""
import math
from data import TABLE_II, G0
PAYLOAD = 16411.5  # kg, baseline n=(2,9,3,2), s=0, p=1, b=5

def run(dvs, fuels, variant, payload=PAYLOAD):
    above = payload
    for k in range(len(dvs), 0, -1):
        name, isp, gam = TABLE_II[fuels[k-1]]; g = gam[k-1]
        phi = math.exp(dvs[k-1]*1000/(isp*G0)) - 1
        if variant == "A eq38 as printed (m_S inside bracket)":
            if phi*g >= 1: return None
            mF = phi*above/(1-phi*g)
        elif variant == "B m_S omitted from bracket (structure not accelerated)":
            mF = phi*above
        elif variant == "C gamma = m_S/(m_S+m_F)":
            gg = g/(1-g)
            if phi*gg >= 1: return None
            mF = phi*above/(1-phi*gg)
        above = above + mF*(1+ (g/(1-g) if variant.startswith("C") else g))
    return above - payload

for dv2 in (2.5, 2.73):
    dvs = (9.4, dv2, 1.54, 1.87)
    for fuels, fl in (((4,1,1,1), "LCH4+3LH2"), ((1,1,1,1), "4xLH2")):
        for v in ("A eq38 as printed (m_S inside bracket)", "B m_S omitted from bracket (structure not accelerated)",
                  "C gamma = m_S/(m_S+m_F)"):
            m = run(dvs, fuels, v)
            print(f"dV(LEO->GTO)={dv2} {fl:10s} {v:55s} -> {'INFEASIBLE' if m is None else f'{m/1000:9.2f} t'}")
print("paper: 1499.95 t")
