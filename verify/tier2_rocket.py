"""Tier 2: rocket staging on the Fig. 1 network, eqs (1), (37)-(39), (41)-(43), Table II.

Stage k flies exactly one arc (eq 35); stage 1 leaves EES (eq 29), stage K lands on LSP (eq 30),
LEO is visited first (eq 31). Stage fuel/structure follow eqs (37)-(39):
    m_F,k = phi_k (M_above + m_S,k),  m_S,k = gamma_kf m_F,k
 => m_F,k = phi_k M_above / (1 - phi_k gamma_kf)   (only feasible if phi_k gamma_kf < 1)
"""
import itertools
import math

from data import ARCS_AMBIG, ARCS_DIRECTED, ARCS_SYM, BASE, G0, LEO_GTO_OPTIONS, NODES, TABLE_I, TABLE_II


def build_graph(leo_gto_key, ambig_pick=min):
    g = dict(ARCS_DIRECTED)
    for (i, j), dv in ARCS_SYM.items():
        g[(i, j)] = dv
        g[(j, i)] = dv
    for i, j, dv in LEO_GTO_OPTIONS[leo_gto_key]:
        g[(i, j)] = dv
    for (i, j), vals in ARCS_AMBIG.items():
        g[(i, j)] = ambig_pick(vals)
        g[(j, i)] = ambig_pick(vals)
    return g


def stage_ratio(dv, f, k):
    """Return (total mass multiplier of stage k incl. everything above, phi*gamma)."""
    name, isp, gam = TABLE_II[f]
    phi = math.exp(dv * 1000 / (isp * G0)) - 1
    g = gam[k - 1]
    if phi * g >= 1:
        return None, phi * g
    mF = phi / (1 - phi * g)  # per kg above
    return 1 + mF * (1 + g), phi * g


def rocket_mass(path, fuels, g, payload):
    """Total stage mass (structure + fuel, excluding payload) for a path and fuel per stage."""
    above = payload
    stages = []
    for k in range(len(path) - 1, 0, -1):  # top stage first
        dv = g[(path[k - 1], path[k])]
        f = fuels[k - 1]
        ratio, pg = stage_ratio(dv, f, k)
        if ratio is None:
            return None, None
        new = above * ratio
        stages.append((k, NODES[path[k - 1]] + "->" + NODES[path[k]], dv, TABLE_II[f][0], new - above))
        above = new
    return above - payload, stages[::-1]


def simple_paths(g, src=1, dst=9, max_arcs=4):
    adj = {}
    for (i, j) in g:
        adj.setdefault(i, []).append(j)

    def rec(node, seen):
        if node == dst:
            yield list(seen)
            return
        if len(seen) - 1 >= max_arcs:
            return
        for nb in adj.get(node, []):
            if nb not in seen:
                yield from rec(nb, seen + [nb])

    for p in rec(src, [src]):
        if p[1] == 2:  # eq (31): LEO first
            yield p


if __name__ == "__main__":
    # Lunar payload for the baseline design (eq 36), with zero spares and p=1
    Mu = [sum(r[0] for (u, v), r in TABLE_I.items() if u == s) for s in range(1, 5)]
    n = (2, 9, 3, 2)
    payload = 1 * BASE["m_E_PM"] + BASE["m_D_SCV"] + BASE["b"] * sum(n[i] * Mu[i] for i in range(4))
    print(f"Lunar payload m_LPL (n=2,9,3,2, s=0, p=1, b=5) = {payload:,.1f} kg")

    print("\n== Feasibility of each propellant as stage 1 on EES->LEO (9.4 km/s) ==")
    for f in TABLE_II:
        ratio, pg = stage_ratio(9.4, f, 1)
        print(f"   {TABLE_II[f][0]:9s} phi*gamma = {pg:.3f}  -> {'feasible' if ratio else 'INFEASIBLE (needs phi*gamma<1)'}")
        dvmax = TABLE_II[f][1] * G0 * math.log(1 + 1 / TABLE_II[f][2][0]) / 1000
        print(f"             max single-stage dV with gamma_1={TABLE_II[f][2][0]}: {dvmax:.2f} km/s")

    for key in LEO_GTO_OPTIONS:
        g = build_graph(key)
        print(f"\n== LEO/GTO reading: {key} ==")
        best_by_K = {}
        for path in simple_paths(g, max_arcs=4):
            K = len(path) - 1
            for fuels in itertools.product(TABLE_II, repeat=K):
                m, st = rocket_mass(path, fuels, g, payload)
                if m is not None and (K not in best_by_K or m < best_by_K[K][0]):
                    best_by_K[K] = (m, path, fuels, st)
        for K, (m, path, fuels, st) in sorted(best_by_K.items()):
            print(f" K={K}: min rocket mass {m/1000:,.2f} t  path {'->'.join(NODES[x] for x in path)}"
                  f"  fuels {[TABLE_II[f][0] for f in fuels]}  gear={(m+payload)/payload:.2f}")
        # Paper's claimed solution
        paper_path = [1, 2, 3, 8, 9]
        for fuels, label in (((4, 1, 1, 1), "paper: LCH4 + 3x LH2"), ((1, 1, 1, 1), "4x LH2")):
            m, st = rocket_mass(paper_path, fuels, g, payload)
            if m is None:
                print(f"   EES->LEO->GTO->LLO->LSP, {label}: INFEASIBLE")
            else:
                print(f"   EES->LEO->GTO->LLO->LSP, {label}: {m/1000:,.2f} t (paper 1499.95 t)")
                for s in st:
                    print(f"      stage {s[0]} {s[1]:10s} dV={s[2]:.2f} {s[3]:9s} mass={s[4]/1000:9.2f} t")

    # Eqs (41)-(42): LEO repair-shop rocket, single stage EES->LEO
    print("\n== Eqs (41)-(42) LEO repair-shop rocket, r=1 ==")
    for f in TABLE_II:
        c = TABLE_II[f][1] * G0 / 1000
        M = 1 * BASE["m_E_CM"] * (1 + BASE["lam_E_CM"]) * math.exp(9.4 / c)
        print(f"   {TABLE_II[f][0]:9s}: M_E^CM = {M/1000:7.2f} t   (paper 'LEO rocket' 24.68 t)")
    # implied exponent
    imp = 24680 / (600 * 5)
    print(f"   implied exp(dV/(Isp g0)) = {imp:.4f} -> dV/c = {math.log(imp):.4f};"
          f" with Isp=450 dV={math.log(imp)*450*G0/1000:.3f} km/s; with dV=9.4 Isp={9400/math.log(imp)/G0:.1f} s")
