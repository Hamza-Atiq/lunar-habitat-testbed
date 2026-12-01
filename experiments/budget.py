"""Compute-budget estimates per stage from the measured runtimes (plan Task 12 budget rule).
NEW-start and WARM runs are costed with their own measured seconds per simulated year."""
import os
import re

TXT = open("des/claude/validation_habitat.txt", encoding="utf-8").read()
SEC_NEW = float(re.search(r"sec_per_rep_new_3y=([\d.]+)", TXT).group(1)) / 3            # s per simulated year
SEC_WARM = float(re.search(r"sec_per_rep_warm_W\+3y=([\d.]+)", TXT).group(1)) / 13      # W = 10 y, + 3 y window
CORES = os.cpu_count() or 1
EFF = 0.8
W = 10


def hours(new_years, warm_years=0.0):
    return (new_years * SEC_NEW + warm_years * SEC_WARM) / (CORES * EFF) / 3600


def q1_stage1(R=250, n=300):
    return hours(n * R * 6, n * R * ((W + 3) + (2 * W + 3)))         # NEW + EQ-AGE 3 y each; WARM at W and 2W


def q1_stage1c(R=100, n=300 * 4):
    return hours(n * R * 6, n * R * ((W + 3) + (2 * W + 3)))         # WARM with the convergence loop (W and 2W)


def q1_runs(n, R, start):
    """Cost of n designs at R replications for ONE start: WARM runs W and 2W; NEW/EQ-AGE run 3 y."""
    if start == "WARM":
        return hours(0, n * R * ((W + 3) + (2 * W + 3)))
    return hours(n * R * 3, 0)


def q1_stage3(n_by_start, R=8000):
    return sum(q1_runs(n, R, st) for st, n in n_by_start.items())


def gate(estimate, R, floor, limit_h=24.0):
    """24 h rule: halve R while the estimate exceeds the limit, down to the floor. Returns (R, within_limit)."""
    while estimate(R) > limit_h and R // 2 >= floor:
        R //= 2
    return R, estimate(R) <= limit_h


def q1_stage2(n_cand, R=2000):
    """n_cand = (start, design) pairs; about a third are WARM (W and 2W runs)."""
    return hours(n_cand * 2 / 3 * R * 3, n_cand / 3 * R * ((W + 3) + (2 * W + 3)))


def q2(R=2000, n_s=9, headline_R=32000):
    per = lambda r: (r * 7 * 3, r * (W + 3))
    a, b = per(R * n_s), per(headline_R)
    return hours(a[0] + b[0] + 3 * 2 * R * 3, a[1] + b[1])


if __name__ == "__main__":
    print(f"cores {CORES}; {SEC_NEW:.4f} s/sim-year NEW, {SEC_WARM:.4f} s/sim-year WARM (single core)")
    print(f"Q1 stage 1  (R=250):   {q1_stage1():.1f} h")
    print(f"Q1 stage 1c (R=100):   {q1_stage1c():.1f} h")
    for n in (300, 600, 1200):
        print(f"Q1 stage 2 with {n} candidates (R=2000): {q1_stage2(n):.1f} h")
    print(f"Q2 (R=2000, headline 32000): {q2():.1f} h")
