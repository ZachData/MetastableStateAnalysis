"""X19h beside, post hoc: IOI by order, ABBA against BABA (`design-X19h.md` "Addendum"). Description only.

    METS_DATA=<main>/data python -m trackC_writeup.x19h_order
"""
from __future__ import annotations

import hashlib
import json
import sys

import numpy as np

from core.records import write_record
from trackB_circuit.b2a import REPO
from trackC_writeup import x19h

SEED = 19126
N_BOOT = 2000
FLOOR = (1000, 2000)


def split(ld: np.ndarray, abba: np.ndarray, rng) -> dict:
    """Accuracy and mean ld per order, and ABBA − BABA in accuracy with a bootstrap CI within each order."""
    a, b = ld[abba], ld[~abba]
    d = [float((rng.choice(a, a.size) > 0).mean() - (rng.choice(b, b.size) > 0).mean()) for _ in range(N_BOOT)]
    return {"acc_abba": float((a > 0).mean()), "acc_baba": float((b > 0).mean()),
            "ld_abba": float(a.mean()), "ld_baba": float(b.mean()),
            "diff": float((a > 0).mean() - (b > 0).mean()), "diff_ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


def main() -> int:
    items = x19h.ioi_set()
    abba = np.array([it["order"] == "ABBA" for it in items])
    tmpl = np.array([it["template"] for it in items])
    rng = np.random.default_rng(SEED)
    res = {"code": hashlib.sha256((REPO / "trackC_writeup/x19h_order.py").read_bytes()).hexdigest()[:12],
           "set": x19h.set_sha(items), "steps": {}, "templates": {}, "inputs": {}}
    for s in x19h.STEPS:
        f = x19h.OUT / "ioi" / f"step{s}.json"
        r = json.loads(f.read_text())
        if r.get("set") != res["set"]:
            raise SystemExit(f"{f}: another prompt set")
        res["inputs"][str(s)] = hashlib.sha256(f.read_bytes()).hexdigest()[:12]
        ld = np.asarray(r["ld"], float)
        res["steps"][str(s)] = split(ld, abba, rng)
        if s in FLOOR:
            res["templates"][str(s)] = {str(t): {"acc_abba": float((ld[abba & (tmpl == t)] > 0).mean()),
                                                 "acc_baba": float((ld[~abba & (tmpl == t)] > 0).mean())}
                                        for t in range(len(x19h.TEMPLATES))}
    write_record(x19h.OUT / "beside_order.json", res, require=(("steps",),))
    for s, v in res["steps"].items():
        print(s, round(v["acc_abba"], 3), round(v["acc_baba"], 3), round(v["diff"], 3), [round(x, 3) for x in v["diff_ci"]],
              round(v["ld_abba"], 2), round(v["ld_baba"], 2))
    for s, v in res["templates"].items():
        print(s, {t: (round(x["acc_abba"], 2), round(x["acc_baba"], 2)) for t, x in v.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
