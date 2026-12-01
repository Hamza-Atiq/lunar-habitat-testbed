"""Writes reference_inputs.json. TAU-MINCM: Codex round-3 min-CM solution; TAU-AMAX: re-run of the
verify/tier3_tau_opt.py Nelder-Mead (LIT policy, paper stockout) using engine1.evaluate."""
import json
import pathlib

import numpy as np
from scipy.optimize import minimize

from engine1.data import POLICY_LIT, POLICY_R12, mtbf, pm_parts, uv_key
from engine1.model import evaluate

ROOT = pathlib.Path(__file__).resolve().parents[1]


def tau_mincm():
    d = json.loads((ROOT / "codex_verify/round3/results3.json").read_text(encoding="utf-8"))
    o = [o for o in d["optimizations"] if o["label"] == "PM35" and o["kind"] == "min_CM" and o["target"] == 0.9999][0]
    parts = pm_parts(POLICY_R12)
    assert len(o["result"]["x"]) == len(parts) == 12
    return {uv_key(uv): float(x) for uv, x in zip(parts, o["result"]["x"])}


def tau_amax():
    parts = pm_parts(POLICY_LIT)

    def f(z):
        tau = {uv: float(np.clip(x, 0.02, 0.999)) * mtbf(uv) for uv, x in zip(parts, z)}
        A = evaluate(dict(policy=POLICY_LIT, tau=tau))["A_LH"]
        return 10.0 if A is None else np.log(1 - A)

    best = None
    for x0 in (0.3, 0.5, 0.8):
        res = minimize(f, np.full(len(parts), x0), method="Nelder-Mead",
                       options=dict(maxiter=6000, xatol=1e-4, fatol=1e-6))
        if best is None or res.fun < best.fun:
            best = res
    return {uv_key(uv): float(np.clip(x, 0.02, 0.999)) for uv, x in zip(parts, best.x)}


if __name__ == "__main__":
    out = {"BASELINE": {"policy": "R12", "x": tau_mincm(), "source": "codex_verify/round3/results3.json PM35 min_CM 0.9999"},
           "LIT_AMAX": {"policy": "LIT", "x": tau_amax(), "source": "Nelder-Mead as verify/tier3_tau_opt.py"}}
    pathlib.Path(__file__).with_name("reference_inputs.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("written")
