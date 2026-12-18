"""X20f, beside and post hoc (`design-X21.md` "X20f", correction of 12-18 05:56): the classes' excesses in one unit.

The frozen rule compares a head-read class's summed share above k/(d − 1) with the MLP's and the unembedding's summed
gain above 1. Here every class is relative to its own null mean: Σ (s / s₀ − 1) = (Σ (s − s₀)) / s₀ for head reads, and
Σ (g − 1) for MLP and unembedding (already relative). The member reading and the step outcome are then re-taken with
the frozen rule's other parts unchanged (≥ 1 receiving reader in the winning class; ≥ 3 of 4 members). Post hoc,
description; the frozen reading stays the record.

    METS_DATA=<main>/data python -m trackC_writeup.x21f_beside
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from core.records import write_record
from trackC_writeup import x21f as xf

K, D = 64, 1024
S0 = K / (D - 1)


def relative(ex: dict) -> dict:
    return {c: (ex[c] / S0 if c in ("value", "key", "query") else ex[c]) for c in xf.CLASSES}


def main() -> int:
    res = {"code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12], "post_hoc": True, "steps": {}}
    for step in xf.STEPS:
        r = json.loads((xf.OUT / f"step{step}.json").read_text())
        rows = {}
        for m, v in r["members"].items():
            rel = relative(v["transport"]["summary"]["excess"])
            rows[m] = {"relative_excess": rel, "reading": xf.member_reading(rel, v["transport"]["summary"]["receiving"]),
                       "frozen_reading": v["reading"]}
        ref = {m: relative(ex) for m, ex in r["reference"].items()}
        res["steps"][str(step)] = {"members": rows, "outcome": xf.outcome([x["reading"] for x in rows.values()]),
                                   "frozen_outcome": r["outcome"], "reference_relative": ref}
    res["n_steps"] = len(res["steps"])
    write_record(xf.OUT / "beside_relative.json", res, require=["n_steps"])
    for s, x in res["steps"].items():
        print(f"step {s}: post hoc outcome {x['outcome']} (frozen {x['frozen_outcome']}); "
              + "; ".join(m + " " + v["reading"] + " [" + ", ".join("%s %.1f" % (c, v["relative_excess"][c]) for c in xf.CLASSES)
                          + "]" for m, v in x["members"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
