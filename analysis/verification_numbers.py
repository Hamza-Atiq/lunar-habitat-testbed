"""Pulls verified numbers for the website out of verify/*_output.txt (no hand-typed numbers on the site)."""
import json
import re
import sys

SRC = {"rocket": "verify/rocket_recheck_output.txt", "tau": "verify/tier3_tau_opt_output.txt"}


def _find(path, pattern):
    txt = open(path, encoding="utf-8").read()
    m = re.search(pattern, txt)
    if not m:
        raise ValueError(f"pattern not found in {path}: {pattern}")
    return float(m.group(1).replace(",", ""))


def extract():
    r, t = SRC["rocket"], SRC["tau"]
    return {
        "rocket_printed_eqs_4xLH2_t": _find(r, r"total rocket = ([\d,]+\.\d+) t\s+vs paper"),
        "rocket_paper_t": _find(r, r"vs paper ([\d,]+\.\d+) t"),
        "lch4_max_single_stage_dv_kms": _find(r, r"LCH4-LOX.*?max dV of a single stage, zero payload =\s+([\d.]+) km/s"),
        "A_LH_max_s0_paper_stockout": _find(t, r"\[paper stockout\] max A_LH with s=0: ([\d.]+)"),
        "A_LH_max_s0_corrected_stockout": _find(t, r"\[corrected stockout\] max A_LH with s=0: ([\d.]+)"),
    }


if __name__ == "__main__":
    from experiments import manifest
    out = "results/verification_numbers.json"
    json.dump(extract(), open(out, "w"), indent=1)
    manifest.record(out, {"script": "analysis/verification_numbers.py"}, ["analysis/verification_numbers.py"],
                    list(SRC.values()), [], effective_R=0)
    print(open(out).read())
