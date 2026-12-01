"""CM logistics mass t_MS * sum lambda_r,uv * M_uv^CM (eqs 6, 43) vs paper's 55.33 t.
PM intervals tau_uv are NOT given numerically (Fig. 7 shows tau/MTBF only as bars) -> scanned."""
import math
import numpy as np
from scipy.integrate import quad
from scipy.special import gamma
from data import TABLE_I, TABLE_II, G0

b, n, tMS, mD = 5, (2, 9, 3, 2), 1.0, 150.0
def lam_r(uv, tau):
    m, thr, a, be, *_ = TABLE_I[uv]
    if tau is None:  # CM part: tau = B -> infinity, F=1, int R = MTBF
        return b*n[uv[0]-1] / (gamma(1+1/be)/a)
    R = lambda t: math.exp(-(a*t)**be)
    return b*n[uv[0]-1]*(1-R(tau)) / quad(R, 0, tau)[0]

for dv_leo_lsp in (5.91, 6.14):
    for f in (1, 4):
        c = TABLE_II[f][1]*G0/1000; G = math.exp(dv_leo_lsp/c)
        cm = sum(lam_r(uv, None)*2*(r[0]+mD)*G for uv, r in TABLE_I.items() if r[5]=="CM")*tMS
        out = [f"dV={dv_leo_lsp} SCV fuel {TABLE_II[f][0]:9s} exp={G:.3f}: CM-policy parts {cm/1000:6.2f} t"]
        for x in (0.2, 0.5, 0.8):
            pm = sum(lam_r(uv, x*r[4])*2*(r[0]+mD)*G for uv, r in TABLE_I.items() if r[5]=="PM")*tMS
            out.append(f"+PM(tau={x}MTBF) {pm/1000:5.2f} => {(cm+pm)/1000:6.2f} t")
        print("  ".join(out))
print("paper CM logistics mass: 55.33 t")
lam_tot_CM = sum(lam_r(uv, None) for uv, r in TABLE_I.items() if r[5]=="CM")
print(f"aggregate CM-part failure rate (b=5, n=2,9,3,2) = {lam_tot_CM:.2f} /yr")
