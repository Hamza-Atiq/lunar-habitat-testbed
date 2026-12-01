"""Pinned reference designs. tau vectors are RECONSTRUCTED (the paper prints tau only as bars in Figs 7-8)."""
import json
import pathlib

from .data import POLICY_LIT, POLICY_R12, mtbf, parse_uv

_FILE = pathlib.Path(__file__).with_name("reference_inputs.json")
LABELS = {
    "tau": "PM intervals reconstructed (not printed in the paper)",
    "b": "b = 5 habitats assumed from Table V case 16 wording",
    "policy": "policy convention (R12 treats (3,5) as PM, as in Figs 7-8; LIT is Table I as printed)",
}


def load_reference(name):
    ref = json.loads(_FILE.read_text(encoding="utf-8"))[name]
    policy = POLICY_R12 if ref["policy"] == "R12" else POLICY_LIT
    x = ref["x"]
    tau = {parse_uv(k): v * mtbf(parse_uv(k)) for k, v in x.items()}
    return dict(policy=policy, tau=tau, s={}, r=1, p=1, n=(2, 9, 3, 2), k=(1, 1, 1, 1), b=5,
                stockout="paper", _x=dict(x), _labels=dict(LABELS), _name=name)
