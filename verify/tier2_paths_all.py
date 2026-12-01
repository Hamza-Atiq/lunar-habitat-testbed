"""Re-run route search for every combination of ambiguous arc directions (Fig. 1)."""
import itertools
from data import ARCS_AMBIG, LEO_GTO_OPTIONS, NODES, TABLE_I, BASE, TABLE_II
import tier2_rocket as T
payload = 16411.5
keys = list(ARCS_AMBIG)
for lg in LEO_GTO_OPTIONS:
    for picks in itertools.product((0, 1), repeat=len(keys)):
        g = T.build_graph(lg)
        for k, pk in zip(keys, picks):
            out = ARCS_AMBIG[k][pk]; back = ARCS_AMBIG[k][1 - pk]
            g[k] = out; g[(k[1], k[0])] = back
        best = {}
        for path in T.simple_paths(g, max_arcs=4):
            K = len(path) - 1
            for fu in itertools.product(TABLE_II, repeat=K):
                m, _ = T.rocket_mass(path, fu, g, payload)
                if m is not None and (K not in best or m < best[K][0]):
                    best[K] = (m, path, fu)
        desc = ", ".join(f"{a}->{b}={g[(a,b)]}" for a, b in keys)
        res = "; ".join(f"K={K}: {m/1e3:.0f} t {'-'.join(NODES[x] for x in p)} {''.join(TABLE_II[f][0][:3] for f in fu)}"
                        for K, (m, p, fu) in sorted(best.items()))
        print(f"[{lg}; {desc}]\n    {res}")
