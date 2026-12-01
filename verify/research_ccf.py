"""Research probe: beta-factor common-cause failures in the paper's k-out-of-n subsystems (eq 16-17).
A fraction beta_ccf of each module's cumulative hazard H_u(t) = sum_v (alpha t)^beta is common to all n_u modules:
R_u = exp(-beta_ccf H_u) * [1 - (1 - exp(-(1-beta_ccf) H_u))^n_u]   (k_u = 1).
beta_ccf values are SENSITIVITY ASSUMPTIONS. The "~0.1" figure came only from a search snippet of a NASA talk, not Jones & Ewert 2010; no ECLSS-specific value was found."""
import itertools, math
from data import TABLE_I
def H(u, t): return sum((r[2]*t)**r[3] for (uu, v), r in TABLE_I.items() if uu == u)
def R_LH(n, t=1.0, bc=0.0):
    return math.prod(math.exp(-bc*H(u,t))*(1-(1-math.exp(-(1-bc)*H(u,t)))**n[u-1]) for u in range(1,5))
Mu = [sum(r[0] for (uu,v),r in TABLE_I.items() if uu==u) for u in range(1,5)]
cap = lambda bc: math.prod(math.exp(-bc*H(u,1.0)) for u in range(1,5))
print("beta_ccf  R_LH(2,9,3,2)  ceiling(n->inf)  lightest n with R_LH>=0.95")
for bc in (0.0, 0.01, 0.02, 0.05, 0.10):
    best=None
    for n in itertools.product(range(1,9), range(1,40), range(1,9), range(1,9)):
        if R_LH(n,1.0,bc)>=0.95:
            m=sum(a*b for a,b in zip(n,Mu))
            if best is None or m<best[0]: best=(m,n)
    print(f"{bc:8.2f}  {R_LH((2,9,3,2),1.0,bc):13.4f}  {cap(bc):15.4f}  {best[1] if best else 'NONE - target unreachable by redundancy'}"
          + (f" (+{100*(best[0]/3172.3-1):.0f}% module mass)" if best else ""))
print("module cumulative hazards H_u(1y):", [round(H(u,1.0),3) for u in range(1,5)])
