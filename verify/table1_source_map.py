"""Map Table I parts to ISS components in ref [44] (Chen, Rivas, Rangel, ICES-2025-127, NASA NTRS 20250003955)
by mass, and test how Table I was built: MTBF = ISS MTBF(h)/8760, alpha = Gamma(1+1/beta)/MTBF."""
from scipy.special import gamma
from data import TABLE_I
SRC = {  # part: (ISS component, mass kg, MTBF h, MTTR h)   -- matched by mass (and MTBF where mass missing)
 (1,1):("Catalytic Reactor",57.43,27077,6),(1,2):("Gas Separator",39.28,61182,1.18),
 (1,3):("Multifiltration Bed",50,349650,0.62),(1,4):("Processor Controller",36.83,70745,1.61),
 (1,5):("Pump/Separator",27.58,39429,1.15),(1,6):("Wastewater",87.36,43669,1.14),
 (1,7):("Water Delivery",39.15,61797,1.13),(1,8):("Water Storage",49.17,40463,1.13),
 (2,1):("Major Constituent Analyzer",13.93,8180,5),(2,2):("Charcoal Bed Assy",38.44,215000,1.2),
 (2,3):("Catalytic/Oxidizer Assy",12.62,89500,1.5),(2,4):("Desiccant/Adsorbent Assy",42.91,77100,17.7),
 (2,5):("Pump Assy, Two-stage (mass '-' in source)",None,156200,3),
 (3,1):("Power Supply Module",46.49,49202,1.65),(3,2):("Oxygen Outlet",32.613,99252,1.26),
 (3,3):("Process Controller",36.83,75677,1.61),(3,4):("Hydrogen Dome Assembly ORU",136.69,29551,1.59),
 (3,5):("Water Assembly ORU",34.56,37885,4.19),(3,6):("Nitrogen Purge ORU",23.13,140195,1.02),
 (4,1):("? (no mass match; nearest MTBF: Valve Assy 2.5in 347,425 h)",None,347425,0.91),
 (4,2):("Check Valve Assy, Temp Control",7.45,92600,2.3),(4,3):("Avionics Air Assy",12.5,429700,8),
 (4,4):("Heat Exchanger, Cabin Air ORU",54.22,832600,6),(4,5):("Separator Water ORU",11.93,130800,3.3),
}
print(f"{'part':6s} {'ISS component':42s} {'m_src':>6s} {'m_T1':>6s} {'MTBF_src(y)':>11s} {'MTBF_T1':>8s} {'alpha_T1':>8s} {'alpha=G/MTBF_src':>16s} {'MTTR':>5s} {'tHR_T1':>6s}")
for uv,(name,m,h,mttr) in SRC.items():
    mT,thr,a,b,mtbf,pol = TABLE_I[uv]
    ys = h/8760; a_impl = gamma(1+1/b)/ys
    flag = "" if abs(ys-mtbf)<0.006 else "  <- MTBF differs"
    flag += "" if round(a_impl,3)==a else f"  <- alpha differs ({a_impl:.4f})"
    print(f"{str(uv):6s} {name[:42]:42s} {m if m else '-':>6} {mT:6.1f} {ys:11.3f} {mtbf:8.2f} {a:8.3f} {a_impl:16.4f} {mttr:5.2f} {thr:6.1f}{flag}")
