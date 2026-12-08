"""C8′ (s2⁵) (`design-C8ps3.md` "(s2⁵)"): a cut-free negative share of curvature, on the stored SLQ
tridiagonals.

ν₋ at a hard cut turns on single Ritz values near the cut ((s2⁗)). Here every Ritz value θ_j with
weight τ_j counts by its size: **η₋ = Σ_{θ<0} τ|θ| / Σ τ|θ|**, the probe's estimate of the share of
tr|H| in negative directions (a Ritz value near 0 adds near 0, so no cut is needed). Per state and
seed η₋; per pair a sign count over the four probes, as `c8ps2q`.

    python -m trackC_writeup.c8ps2r read --slq <dir with slq.jsonl and slq_probes.jsonl> --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from trackC_writeup import c8ps2q as q
from trackC_writeup import c8ps3 as s3


def eta_neg(alpha: Sequence[float], beta: Sequence[float]) -> float:
    st = s3.slq_stats(alpha, beta)
    th, w = np.asarray(st["ritz"]), np.asarray(st["weights"])
    a = w * np.abs(th)
    tot = float(a.sum())
    if not tot > 0:
        raise q.C8ps2qRefused("no curvature mass")
    return float(a[th < 0].sum()) / tot


def read_body(rows) -> dict:
    states = {f"{r}{s}": {str(sd): eta_neg(rows[(r, s, sd)]["alpha"], rows[(r, s, sd)]["beta"]) for sd in q.SEEDS}
              for r, s in q.STATES}
    pairs = {f"{ar}{as_}/{tr}{ts}": q.sign_count([states[f"{tr}{ts}"][str(sd)] for sd in q.SEEDS],
                                                 [states[f"{ar}{as_}"][str(sd)] for sd in q.SEEDS])
             for (tr, ts), (ar, as_) in q.PAIRS}
    spread = {k: max(v.values()) - min(v.values()) for k, v in states.items()}
    mean = {k: float(np.mean(list(v.values()))) for k, v in states.items()}
    return {"states": states, "mean": mean, "spread": spread, "pairs": pairs}


def main(argv: Optional[Sequence[str]] = None) -> int:
    from core.records import write_record
    ap = argparse.ArgumentParser(prog="c8ps2r")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("read")
    r.add_argument("--slq", required=True)
    r.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    d = Path(a.slq)
    rows = q.load(d)
    body = read_body(rows)
    rec = {"design": "trackC_writeup/design-C8ps3.md (s2⁵)",
           "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12], "c8ps3": s3.code_sha(),
           "inputs": {n: hashlib.sha256((d / n).read_bytes()).hexdigest()[:12] for n in ("slq.jsonl", "slq_probes.jsonl")},
           **body}
    write_record(Path(a.out) / "eta_reading.json", rec, require=["states", "mean", "spread"],
                 allow_constant={"spread": "four probes agreeing exactly is a valid zero spread"})
    print(json.dumps({"mean": body["mean"], "pairs": body["pairs"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
