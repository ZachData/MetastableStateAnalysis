"""
trackC_writeup/c8pm_score.py — P-SCH12's falsifier, scored from C8′ (m) U2's `reading.json`.

The entry's words (`claims/registry.json` P-SCH12 "falsifier"), applied as written:

- **falsified**: for M (BKM − BKL) or for X (BKX − BKL), ``ci[1] < R`` at every gated τ;
- **holds**: M and X each ``p <= 0.05``, ``mean > 0`` and ``ci[0] > R`` at every gated τ;
- anything else, or a failed U1 check (``pass`` false), **not decided**.

Reads only the record (no library, no model), so it is not part of ``c8pm.code_sha``.

    python -m trackC_writeup.c8pm_score data/trackC/c8p/2026-12-02-m-u2/reading.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Mapping, Optional, Sequence

ALPHA = 0.05
SCALES = ("M", "X")


def score(reading: Mapping) -> dict:
    taus = list(reading["gated"])
    per = {}
    for nm in SCALES:
        pt = reading["pairs"][nm]["per_tau"]
        per[nm] = {
            "upper_below_R": all(pt[k]["ci"][1] < pt[k]["R"] for k in taus),
            "beyond": all(pt[k]["p"] <= ALPHA and pt[k]["mean"] > 0 and pt[k]["ci"][0] > pt[k]["R"]
                          for k in taus),
        }
    if not reading["pass"]:
        verdict = "not decided: a U1 check failed on test"
    elif any(v["upper_below_R"] for v in per.values()):
        verdict = "falsified"
    elif all(v["beyond"] for v in per.values()):
        verdict = "holds"
    else:
        verdict = "not decided"
    return {"verdict": verdict, "per_scale": per, "R_m": reading["R_m"], "taus": taus}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="c8pm_score")
    ap.add_argument("reading")
    a = ap.parse_args(argv)
    p = Path(a.reading)
    out = {"reading": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()[:12],
           **score(json.loads(p.read_text()))}
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
