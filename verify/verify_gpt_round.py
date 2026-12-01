"""Re-verify GPT's numbers (session 2, GPT review 3) with a deterministic method (no Monte Carlo)."""
import math
import numpy as np
from scipy.special import gamma
from data import TABLE_I

b, n = 5, (2, 9, 3, 2)

def renewal_fast(a, be, T=1.0, bins=20000):
    t = np.linspace(0, T, bins + 1)
    F = 1 - np.exp(-(a * t) ** be)
    f = np.diff(F)
    M = np.zeros(bins + 1)
    for k in range(1, bins + 1):
        M[k] = F[k] + np.dot(f[:k], M[k - 1::-1])
    return M[-1]

ss = new = 0
for uv, r in TABLE_I.items():
    if r[5] != "CM": continue
    units = b * n[uv[0] - 1]
    ss += units * r[2] / gamma(1 + 1 / r[3])
    new += units * renewal_fast(r[2], r[3], bins=4000)
print(f"steady-state CM failures/yr     : {ss:.5f}   (GPT 28.15528, ours 28.16)")
print(f"from-new expected CM failures y1: {new:.5f}   (GPT 4.72598, Codex 4.725982)")
print(f"ratio {ss/new:.3f}x ; reduction {100*(1-new/ss):.1f}%   (GPT 5.96x, 83.2%)")

H = [sum((r[2]) ** r[3] for (u, v), r in TABLE_I.items() if u == s) for s in range(1, 5)]
c = -math.log(0.95) / sum(H)
print(f"critical CCF fraction           : {100*c:.5f}%  (GPT 3.72413%)")
print(f"ceiling at c=3.72%              : {100*math.exp(-0.0372*sum(H)):.4f}%  (GPT 95.005%)")
print(f"LEO rocket 3000*exp(9300/(450*9.80665)) = {3000*math.exp(9300/(450*9.80665)):.2f} kg (GPT 24,680.80)")
r = TABLE_I[(2, 1)]
print(f"part (2,1): mass {r[0]}, tHR {r[1]}, alpha {r[2]}, beta {r[3]}, MTBF {r[4]}, {r[5]}, copies {b*n[1]}")
