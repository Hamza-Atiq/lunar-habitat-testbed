"""Fresh, step-by-step recheck of the Moon-rocket mass (paper: 1,499.95 t for GA2).

Goal: be certain on OUR side before raising any question with the authors.
Every input is quoted from the paper (page/equation given). Nothing is taken from
earlier scripts except data.py (transcribed tables, re-checked against page images).

Run:  cd verify && python rocket_recheck.py
"""
import math

import numpy as np

from data import TABLE_I, TABLE_II

PAPER_MOON_ROCKET_T = 1499.95  # p.10 text: "the Moon rocket mass is 1499.95 tons" (GA2)
G0 = 9.81                      # p.4 text after eq (1): "g0 = 9.81 m/s2"

# ---------------------------------------------------------------- step 1: payload
print("STEP 1. Lunar payload m_LPL, eq (36), p.7")
print("  m_LPL = p*m_E^PM + m_D^SCV + sum(s_uv*m_uv) + b*sum(n_u*m_uv)")
p, mEPM, mDSCV, b = 1, 400.0, 150.0, 5   # p=1 (p.10 'r=1 and p=1'), 400/150 kg (p.9), b=5 (Case 16: 'from b=5 to 10')
n = {1: 2, 2: 9, 3: 3, 4: 2}             # p.10: 'All Pareto solutions ... n1=2, n2=9, n3=3, n4=2'
spares = 0                               # Table III, column GA2: all zeros
M = {u: sum(r[0] for (uu, v), r in TABLE_I.items() if uu == u) for u in n}
for u in n:
    print(f"  subsystem {u}: one module weighs {M[u]:7.1f} kg  x n={n[u]}  = {n[u]*M[u]:8.1f} kg")
habitat = b * sum(n[u] * M[u] for u in n)
payload = p * mEPM + mDSCV + spares + habitat
print(f"  one habitat = {habitat/b:,.1f} kg; five habitats = {habitat:,.1f} kg")
print(f"  m_LPL = 400 + 150 + 0 + {habitat:,.1f} = {payload:,.1f} kg = {payload/1000:.2f} t\n")

# ---------------------------------------------------------------- step 2: route
route = [("EES->LEO", 9.40), ("LEO->GTO", 2.73), ("GTO->LLO", 1.54), ("LLO->LSP", 1.87)]
print("STEP 2. Route chosen by the paper (p.10): EES->LEO->GTO->LLO->LSP, 4 stages")
for name, dv in route:
    print(f"  {name}: dV = {dv} km/s   (Fig. 1)")
print("  Fuels (p.10): stage 1 LCH4-LOX, stages 2-4 LH2-LOX\n")

FUEL = {f: TABLE_II[f] for f in TABLE_II}
LH2, LCH4 = 1, 4


def phi(dv, isp, g0=G0):
    return math.exp(dv * 1000 / (isp * g0)) - 1


# ---------------------------------------------------------------- step 3: printed equations
def printed(fuels, dvs, pay, g0=G0, verbose=False):
    """Eqs (37)-(39) solved exactly as printed, as one LINEAR system (no algebra shortcut).

    Unknowns x = [mF1..mFK, mS1..mSK].
    (38) mF_k - phi_k*(mS_k + sum_{l>k}(mS_l+mF_l)) = phi_k*m_LPL
    (39) mS_k - gamma_kf*mF_k = 0
    """
    K = len(dvs)
    A = np.zeros((2 * K, 2 * K))
    rhs = np.zeros(2 * K)
    ph = [phi(dvs[k], FUEL[fuels[k]][1], g0) for k in range(K)]
    for k in range(K):
        A[k, k] = 1.0
        A[k, K + k] -= ph[k]
        for l in range(k + 1, K):
            A[k, l] -= ph[k]
            A[k, K + l] -= ph[k]
        rhs[k] = ph[k] * pay
        gam = FUEL[fuels[k]][2][k]
        A[K + k, K + k] = 1.0
        A[K + k, k] = -gam
    x = np.linalg.solve(A, rhs)
    mF, mS = x[:K], x[K:]
    if verbose:
        for k in range(K):
            gam = FUEL[fuels[k]][2][k]
            flag = "" if ph[k] * gam < 1 else "   <-- phi*gamma >= 1: NEGATIVE mass, physically impossible"
            print(f"  stage {k+1} {FUEL[fuels[k]][0]:8s} dV={dvs[k]:.2f} phi={ph[k]:7.3f} gamma={gam:.3f} "
                  f"phi*gamma={ph[k]*gam:5.3f}  fuel={mF[k]/1000:9.2f} t  structure={mS[k]/1000:8.2f} t{flag}")
    return (mF + mS).sum(), mF, mS


dvs = [d for _, d in route]
print("STEP 3. Equations (37)-(39) exactly as printed (solved as a linear system)")
print(" a) Paper's fuels: LCH4 + 3x LH2")
tot, mF, mS = printed([LCH4, LH2, LH2, LH2], dvs, payload, verbose=True)
print(f"    -> total rocket = {tot/1000:,.2f} t  (negative/meaningless because stage 1 is impossible)")
print(" b) Same route, all four stages LH2")
tot_lh2, mF, mS = printed([LH2] * 4, dvs, payload, verbose=True)
print(f"    -> total rocket = {tot_lh2/1000:,.2f} t   vs paper 1,499.95 t   ratio {tot_lh2/1000/PAPER_MOON_ROCKET_T:.3f}\n")

# ---------------------------------------------------------------- step 4: why stage 1 LCH4 fails
print("STEP 4. Why LCH4 cannot be stage 1 (plain arithmetic)")
c = 355 * G0 / 1000
print(f"  exhaust speed = Isp*g0 = 355*9.81 = {c*1000:.1f} m/s")
print(f"  mass ratio exp(9.4/{c:.4f}) = {math.exp(9.4/c):.3f}  -> phi = {phi(9.4,355):.3f}")
print(f"  For each kg of fuel the tank/engine weighs gamma = 0.085 kg. phi*gamma = {phi(9.4,355)*0.085:.3f} > 1.")
dvmax = c * math.log(1 + 1 / 0.085)
print(f"  Meaning: even an EMPTY stage (no payload) can only reach dV = Isp*g0*ln(1+1/gamma) = {dvmax:.2f} km/s < 9.4 km/s.")
for f in FUEL:
    nm, isp, g = FUEL[f]
    cc = isp * G0 / 1000
    print(f"    {nm:9s} Isp={isp} gamma1={g[0]:.3f}: max dV of a single stage, zero payload = {cc*math.log(1+1/g[0]):5.2f} km/s"
          f"  {'OK' if cc*math.log(1+1/g[0]) > 9.4 else 'CANNOT reach LEO'}")
print()

# ---------------------------------------------------------------- step 5: alternative readings
print("STEP 5. Every alternative reading we can think of (paper fuels LCH4+3LH2 unless noted)")


def generic(fuels, dvs, pay, mode, g0=G0, top_down=False):
    above = pay
    tot = 0.0
    K = len(dvs)
    for k in range(K - 1, -1, -1):
        f = fuels[k]
        isp = FUEL[f][1]
        gam = FUEL[f][2][(K - 1 - k) if top_down else k]
        ph = phi(dvs[k], isp, g0)
        if mode == "printed":            # mF = ph(above + mS), mS = g mF
            if ph * gam >= 1:
                return None
            mF = ph * above / (1 - ph * gam); mS = gam * mF
        elif mode == "struct_not_pushed":  # mF = ph*above (structure ignored in rocket eq)
            mF = ph * above; mS = gam * mF
        elif mode == "gamma_of_stage":     # gamma = mS/(mS+mF)
            g2 = gam / (1 - gam)
            if ph * g2 >= 1:
                return None
            mF = ph * above / (1 - ph * g2); mS = g2 * mF
        elif mode == "gamma_of_carried":   # mS = gamma*above
            mS = gam * above; mF = ph * (above + mS)
        elif mode == "fuel_only_counted":
            if ph * gam >= 1:
                return None
            mF = ph * above / (1 - ph * gam); mS = 0.0  # report fuel only
            above += mF + gam * mF
            tot += mF
            continue
        tot += mF + mS
        above += mF + mS
    return tot


variants = []
for lg in (2.73, 2.5):
    for g0 in (9.81, 9.80665):
        for mode in ("printed", "struct_not_pushed", "gamma_of_stage", "gamma_of_carried", "fuel_only_counted"):
            for td in (False, True):
                for fu, fl in (([LCH4, LH2, LH2, LH2], "LCH4+3LH2"), ([LH2] * 4, "4xLH2")):
                    d = [9.4, lg, 1.54, 1.87]
                    t = generic(fu, d, payload, mode, g0, td)
                    variants.append((t, f"LEO->GTO={lg} g0={g0} {mode:18s} {'top-down gamma' if td else 'bottom-up gamma':15s} {fl}"))
ok = [(t, s) for t, s in variants if t is not None]
ok.sort(key=lambda z: abs(z[0] / 1000 - PAPER_MOON_ROCKET_T))
print(f"  {len(variants)} combinations, {len(variants)-len(ok)} physically impossible. Closest 10 to 1,499.95 t:")
for t, s in ok[:10]:
    print(f"    {t/1000:9.2f} t  ({(t/1000/PAPER_MOON_ROCKET_T-1)*100:+6.1f}%)  {s}")
print("  (with payload included in 'rocket mass', add 16.41 t)\n")

# ---------------------------------------------------------------- step 6: what would it take?
print("STEP 6. Reverse question: what SINGLE change makes the printed equations give 1,499.95 t?")
from scipy.optimize import brentq

f_pay = lambda P: printed([LH2] * 4, dvs, P)[0] / 1000 - PAPER_MOON_ROCKET_T
P_need = brentq(f_pay, 1000, 100000)
print(f"  (a) 4xLH2, payload would have to be {P_need/1000:.2f} t instead of {payload/1000:.2f} t")
f_dv = lambda x: printed([LH2] * 4, [x, 2.73, 1.54, 1.87], payload)[0] / 1000 - PAPER_MOON_ROCKET_T
print(f"  (b) 4xLH2, EES->LEO dV would have to be {brentq(f_dv, 7, 9.4):.3f} km/s instead of 9.4")
f_isp = lambda I: (lambda: (FUEL.__setitem__(9, ('X', I, (0.085, .09, .095, .10))),
                            printed([9, LH2, LH2, LH2], dvs, payload)[0] / 1000 - PAPER_MOON_ROCKET_T))()[1]
try:
    print(f"  (c) LCH4 stage 1 (gamma 0.085), Isp would have to be {brentq(f_isp, 380, 600):.1f} s instead of 355 s")
except ValueError as e:
    print("  (c) no Isp in 380-600 s works:", e)
FUEL.pop(9, None)
ga = lambda g: (lambda: (FUEL.__setitem__(9, ('X', 355, (g, .09, .095, .10))),
                         printed([9, LH2, LH2, LH2], dvs, payload)[0] / 1000 - PAPER_MOON_ROCKET_T))()[1]
try:
    print(f"  (d) LCH4 stage 1 (Isp 355), gamma_1 would have to be {brentq(ga, 0.001, 0.0720):.4f} instead of 0.085")
except ValueError as e:
    print("  (d) no gamma works:", e)
FUEL.pop(9, None)

# ---------------------------------------------------------------- step 7: paper's own internal numbers
print("\nSTEP 7. The paper's own numbers for GA2 (p.10)")
print("  Moon rocket 1499.95 + CM 55.33 + LEO rocket 24.68 = 1579.96 t")
print(f"  f2 printed as 1586.97 (p.10) and as 1595 (p.10, Fig.5 text); payload we compute = {payload/1000:.2f} t")
print(f"  1579.96 + {payload/1000:.2f} = {1579.96+payload/1000:.2f} t  -> consistent with ~1595-1597, so 1586.97 is the typo")
print(f"  Implied 'gear ratio' (rocket per kg payload) in the paper: {PAPER_MOON_ROCKET_T*1000/payload:.1f};"
      f" printed equations with 4xLH2: {tot_lh2/payload:.1f}")
