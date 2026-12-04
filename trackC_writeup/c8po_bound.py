"""
trackC_writeup/c8po_bound.py — post hoc, described only (`/challenge-pr` on #428, finding 1): does
C8′ (o)'s own data contradict the two assumptions its word rests on? Written after the read; the
rule (`c8po_rules.py`) and its label are unchanged.

**The bound.** Take the count of arm a at step s to be T_a + g_a(s − o_a) + h(s): a timing term, the
overshoot's added count g_a ≥ 0 at offset s − o_a, and an age term h shared by every arm (additive
age). The late arm's count without its overshoot, T_l + h(s), is ≥ 0. Under A-fade (g non-increasing
16–80 updates after the overshoot) the rises from 320 to 352, Δ_a = c_a(352) − c_a(320), satisfy

    Δ_e ≤ Δh ≤ Δ_l + g_l(at 320) ≤ Δ_l + c_l(320),   so   w = Δ_e − Δ_l − c_l(320) ≤ 0,

per item and so in the mean. A mean w above 0 (its 95 % bootstrap CI above 0) contradicts A-fade
∧ additive age for that pair; it does not say which of the two fails. Per pair and τ: mean w, CI.

    export METS_DATA=/run/media/system/WDS_500/Mets/data
    python -m trackC_writeup.c8po_bound --out "$METS_DATA/trackC/c8p/2026-12-02-o"
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8pm_rules as rm
from trackC_writeup import c8pn_rules as rn
from trackC_writeup import c8po as co
from trackC_writeup import c8po_rules as ro

FIRST, LAST = ro.SHARED[0], ro.SHARED[-1]


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8po_bound.py").read_bytes()).hexdigest()[:12]


def w(C, early: str, late: str, k: str) -> np.ndarray:
    ce, cl = np.asarray(C[early][k]), np.asarray(C[late][k])
    ie, il = ro._cols(early, (FIRST, LAST)), ro._cols(late, (FIRST, LAST))
    de = ce[:, ie[1]] - ce[:, ie[0]]
    dl = cl[:, il[1]] - cl[:, il[0]]
    return (de - dl - cl[:, il[0]]).astype(float)


def bound(C, taus) -> dict:
    out = {}
    for n, (a, b) in ro.PAIRS.items():
        per = {}
        for k in taus:
            x = w(C, a, b, k)
            lo, hi = rm.boot_ci(x)
            per[k] = {"mean_w": float(x.mean()), "ci": [lo, hi], "contradicts": bool(lo > 0)}
        out[n] = per
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    from core import library
    from core.records import write_record
    ap = argparse.ArgumentParser(prog="c8po_bound")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    rd = json.loads((out / "reading.json").read_text())
    pr = co.producers()
    if library.library_hash("val", rn.K) != pr["library_hash"]:
        raise co.C8poRefused("the library's val prefix is not the one U1c and (n1) read")
    items = library.load("val", rn.K, context="C8′ (o) bound, post hoc")
    taus = list(ro.TAUS)
    C = {}
    for arm in {x for p in ro.PAIRS.values() for x in p}:
        root, code, ck, _ = pr["arms"][arm]
        C[arm] = co.counts(root, code, ck, arm, items, taus)
        if any(ro.s_shared(C, arm, k).tolist() != rd["S3"][arm][k] for k in taus):
            raise co.C8poRefused(f"{arm}: shared-step S differs from (o)'s reading.json")
    res = bound(C, taus)
    write_record(out / "bound.json", {"post_hoc": "/challenge-pr on #428, finding 1; described only",
                                      "code": code_sha(), "reading_code": rd["code"], "steps": [FIRST, LAST],
                                      "bound": res}, require=(("bound", "M"),))
    print(json.dumps({n: {k: [round(v["mean_w"], 3)] + [round(c, 3) for c in v["ci"]] for k, v in p.items()}
                      for n, p in res.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
