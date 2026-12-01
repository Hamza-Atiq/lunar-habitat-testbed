"""Can each Table I MTBF mismatch be explained by alpha/beta being rounded to the printed digits?"""
from scipy.special import gamma
from data import TABLE_I

def decimals(x):
    s = f"{x}".rstrip("0"); return len(s.split(".")[1]) if "." in s else 0

print(f"{'part':7s} {'paper':>7s} {'computed':>9s} {'err%':>6s}  range from rounding      verdict")
for uv, (m, thr, a, b, mtbf, pol) in TABLE_I.items():
    # printed precision: alpha 3 decimals, beta 2 decimals
    da, db = 0.0005, 0.005
    vals = [gamma(1 + 1 / bb) / aa for aa in (a - da, a + da) for bb in (b - db, b + db)]
    lo, hi = min(vals) - 0.005, max(vals) + 0.005  # printed MTBF itself rounded to 2 dp (Codex round 2)
    c = gamma(1 + 1 / b) / a
    v = "MATCH" if abs(c - mtbf) <= 0.006 else ("ROUNDING" if lo <= mtbf <= hi else "MISMATCH")
    print(f"{str(uv):7s} {mtbf:7.2f} {c:9.3f} {100*(c-mtbf)/mtbf:6.2f}  [{lo:7.2f}, {hi:7.2f}]   {v}")
# Share claim: is 1586.97 a typo for 1596.97?
s = 1499.95 + 55.33 + 24.68
print(f"\nsum of 3 categories = {s:.2f} t; /1586.97 = {100*s/1586.97:.2f}%; /1596.97 = {100*s/1596.97:.2f}% (paper 98.9%)")
