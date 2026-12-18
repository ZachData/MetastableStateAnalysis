"""Blocked 248 (a), the user's: is S2's labeller calibrated on V where C10 and X20 used it? A re-check from records.

Every null draw already recorded beside a set of matched controls is labelled against those controls with S2's
labeller (`s2.label`: "lower" / "higher" than every control, else "as its controls"), on V and on G:

  * C10 U3 (`2026-12-15-u3/u3_<step>.json`): S2's G1 draw ``ctl_40`` against ``ctl_0`` … ``ctl_39``, 5 steps;
  * C10 U4's gate (`2026-12-15-u4/gate_1000.json`): ``z_null_0`` … ``z_null_4`` against the matched ``z_ctl_*``;
  * X20g's gate (`x21/2026-12-18-g/gate_1000.json`; the same draws as X20d's gate): as U4's.

**Rule (fixed before computing, 12-18 08:07):** per record family and statistic, the false-label rate is the share of
null draws labelled "lower" or "higher". The labeller is **calibrated** there if the rate is ≤ 0.2 (the gates' own bar,
≥ 4 of 5 "as its controls"), else **uncalibrated**. Exchangeable draws give ≈ 2 / (n + 1) (0.05 at 40 controls, 0.10
at 20). Description; CPU; nothing re-run.

    METS_DATA=<main>/data python -m trackC_writeup.x21_vnull
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List

from core.records import write_record
from trackC_writeup import c10_u1 as u1

RATE_MAX = 0.2                       # placed: the gates' bar (≥ 4 of 5 "as its controls")
C10 = u1.DATA / "trackC" / "c10"
OUT = u1.DATA / "trackC" / "x21" / "2026-12-18-vnull"


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def labels(nulls: List[Dict], ctls: List[Dict], key: str) -> List[str]:
    from trackS_subspace.s2 import label
    return [label(n[key], [c[key] for c in ctls]) for n in nulls]


def family(rows: List[Dict]) -> Dict:
    out = {}
    for key in ("V", "G"):
        labs = [l for r in rows for l in r[key]]
        n_false = sum(l != "as its controls" for l in labs)
        rate = n_false / len(labs)
        out[key] = {"n": len(labs), "false": n_false, "lower": labs.count("lower"), "higher": labs.count("higher"),
                    "rate": rate, "verdict": "calibrated" if rate <= RATE_MAX else "uncalibrated"}
    return out


def main() -> int:
    res = {"code": code_sha(), "rule": {"rate_max": RATE_MAX}, "families": {}, "rows": {}}
    rows = []
    for s in (512, 1000, 2000, 4000, 143000):
        p = C10 / "2026-12-15-u3" / f"u3_{s}.json"
        c = json.loads(p.read_text())["configs"]
        if "ctl_40" not in c:                      # 143000 was refused before any control (C10 U3's wiring)
            res.setdefault("skipped", []).append(f"c10_u3 {s}: no controls recorded")
            continue
        ctl = [c[f"ctl_{i}"] for i in range(40)]
        rows.append({"step": s, "V": labels([c["ctl_40"]], ctl, "V"), "G": labels([c["ctl_40"]], ctl, "G"),
                     "null_V": [c["ctl_40"]["V"]], "ctl_V": [min(x["V"] for x in ctl), max(x["V"] for x in ctl)]})
    res["rows"]["c10_u3"] = rows
    res["families"]["c10_u3"] = family(rows)
    for name, p in (("c10_u4_gate", C10 / "2026-12-15-u4" / "gate_1000.json"),
                    ("x20g_gate", u1.DATA / "trackC" / "x21" / "2026-12-18-g" / "gate_1000.json")):
        r = json.loads(p.read_text())
        c, m = r["configs"], r["match"]["z"]
        ctl = [c[f"z_ctl_{d}"] for d in range(20) if m["ctl"][str(d)]["matched"]]
        nul = [c[f"z_null_{j}"] for j in range(5) if m["null"][str(j)]["matched"]]
        row = {"step": 1000, "V": labels(nul, ctl, "V"), "G": labels(nul, ctl, "G"), "null_V": [x["V"] for x in nul],
               "ctl_V": [min(x["V"] for x in ctl), max(x["V"] for x in ctl)], "base_V": c["base"]["V"]}
        res["rows"][name] = [row]
        res["families"][name] = family([row])
    allrows = [r for v in res["rows"].values() for r in v]
    res["families"]["pooled"] = family(allrows)
    res["n_families"] = len(res["families"])
    OUT.mkdir(parents=True, exist_ok=True)
    write_record(OUT / "vnull.json", res, require=["n_families"])
    for f, v in res["families"].items():
        print(f, json.dumps({k: {x: v[k][x] for x in ("n", "lower", "higher", "rate", "verdict")} for k in ("V", "G")}))
    for f, rs in res["rows"].items():
        for r in rs:
            print(" ", f, r["step"], "V null", r["null_V"], "controls", r["ctl_V"], r["V"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
