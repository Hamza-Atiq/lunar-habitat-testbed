"""Search for an UNPRINTED convention that reproduces the paper's rocket numbers.

Targets: Moon rocket 1,499.95 t with "Stage 1 = LCH4-LOX, others LH2-LOX" on EES-LEO-GTO-LLO-LSP;
LEO rocket 24.68 t (= 3000 kg x 8.2267). Payload 16,411.5 kg (n=2,9,3,2; s=0; p=1; b=5).
Each convention below is a HYPOTHESIS about what the authors may have done; none is stated in the paper.
"""
import itertools
import math

from data import G0, TABLE_II

PAYLOAD = 16411.5
TARGET = 1499.95e3
ARCS = {"2.5": (9.4, 2.5, 1.54, 1.87), "2.73": (9.4, 2.73, 1.54, 1.87)}  # bottom-up order


def stack(dvs, fuels, gammas, structure, isp_scale=1.0):
    """dvs/fuels/gammas listed bottom (Earth) -> top (lander). Returns rocket mass excl. payload."""
    above = PAYLOAD
    for dv, f, g in reversed(list(zip(dvs, fuels, gammas))):
        c = TABLE_II[f][1] * isp_scale * G0
        phi = math.exp(dv * 1000 / c) - 1
        if structure == "accelerated (eq 38 as printed)":
            if phi * g >= 1:
                return None
            mF = phi * above / (1 - phi * g); mS = g * mF
        elif structure == "structure not accelerated":
            mF = phi * above; mS = g * mF
        elif structure == "gamma = mS/(mS+mF)":
            gg = g / (1 - g)
            if phi * gg >= 1:
                return None
            mF = phi * above / (1 - phi * gg); mS = gg * mF
        elif structure == "gamma = mS/(stage+above)":  # structural mass as fraction of what it carries
            mS = g * above
            mF = phi * (above + mS);
        above += mF + mS
    return above - PAYLOAD


results = []
for arc, numbering, structure, fuelset in itertools.product(
        ARCS, ("bottom-up (eq 29: stage 1 leaves EES)", "top-down (stage 1 = lunar lander)"),
        ("accelerated (eq 38 as printed)", "structure not accelerated", "gamma = mS/(mS+mF)",
         "gamma = mS/(stage+above)"),
        ("paper: Stage1 LCH4, rest LH2", "all LH2")):
    dvs = ARCS[arc]
    # stage index k for each arc (bottom-up list)
    ks = [1, 2, 3, 4] if numbering.startswith("bottom") else [4, 3, 2, 1]
    fuels = [4 if (fuelset.startswith("paper") and k == 1) else 1 for k in ks]
    gammas = [TABLE_II[f][2][k - 1] for f, k in zip(fuels, ks)]
    m = stack(dvs, fuels, gammas, structure)
    results.append((m, arc, numbering, structure, fuelset))

print(f"{'LEO->GTO':8s} {'numbering':40s} {'structure':32s} {'fuels':28s} mass (t)  vs 1499.95")
for m, arc, nb, st, fs in results:
    s = "INFEASIBLE" if m is None else f"{m/1e3:9.2f}  {100*(m-TARGET)/TARGET:+6.1f}%"
    print(f"{arc:8s} {nb:40s} {st:32s} {fs:28s} {s}")

# Effective-Isp hypothesis: what uniform Isp scaling would make the printed model hit 1499.95 t?
print("\nUniform Isp scale factor needed (printed eq 38, all LH2, LEO->GTO 2.5 / 2.73):")
for arc in ARCS:
    lo, hi = 1.0, 1.3
    for _ in range(60):
        mid = (lo + hi) / 2
        m = stack(ARCS[arc], [1] * 4, [TABLE_II[1][2][k] for k in range(4)], "accelerated (eq 38 as printed)", mid)
        lo, hi = (mid, hi) if m > TARGET else (lo, mid)
    print(f"   {arc}: x{mid:.4f}  -> LH2 Isp {450*mid:.1f} s")
print(f"LEO rocket: needs Isp {9400/math.log(24680/3000)/G0:.1f} s at 9.4 km/s, "
      f"or dV {math.log(24680/3000)*450*G0/1000:.3f} km/s at 450 s")
