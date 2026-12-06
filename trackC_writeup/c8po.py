"""
trackC_writeup/c8po.py — C8′ (o)'s read at the shared steps 320, 336, 352 (`design-C8po.md`; rules
and labels in `c8po_rules.py`). CPU, seconds; no forward pass, nothing recorded.

    export METS_DATA=/run/media/system/WDS_500/Mets/data
    python -m trackC_writeup.c8po read --out "$METS_DATA/trackC/c8p/<date>-o"

Reads the per-item records (m) U1c made for B_K↑, BKR, BKD, BKL and (n1) U1 made for BKM, BKX, BKM_R,
BKX_R, BKL_R on library `val`'s first 256. **Known answer first, refusing:** each record's arm,
step, source checkpoint, item and producing code must match its producer's, and each arm's six-state
S re-derived here must equal the S its producer stored (U1c ``calibration.json``, (n1)
``reading.json``, both pinned by sha256 prefix) at every τ, item for item. `test` is never opened.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8pm_rules as rm
from trackC_writeup import c8pn_rules as rn
from trackC_writeup import c8po_rules as ro

DATA = Path(os.environ.get("METS_DATA", "/run/media/system/WDS_500/Mets/data"))
N1 = "trackC/c8p/2026-12-02-n1/reading.json"
N1_SHA = "39873f8ac5c4"


class C8poRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8po.py", "trackC_writeup/c8po_rules.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


#: what `counts` computes with beyond this file: a record is read only if these are as its producer
#: had them (CodeRabbit on #435: a change that kept each arm's six-state S could move shared-step counts)
READ_DEPS = ("trackC_writeup/c2_dose.py", "core/metrics.py", "trackC_writeup/c8pk_rules.py")


def _pinned(rel: str, sha: str) -> dict:
    p = DATA / rel
    raw = p.read_bytes()            # hash and parse the same bytes (CodeRabbit on #428)
    if hashlib.sha256(raw).hexdigest()[:12] != sha:
        raise C8poRefused(f"{p} is not the pinned record {sha}")
    return json.loads(raw)


def read_deps() -> dict:
    from trackC_writeup import c8pm as cm
    return {f: cm.file_sha(f) for f in READ_DEPS}


def producers() -> dict:
    """arm → (records dir, producing code, checkpoint root, stored six-state S)."""
    from trackC_writeup import c8pm as cm
    from trackC_writeup import c8pn as cn
    u1c, n1 = _pinned(rn.U1C, rn.U1C_SHA), _pinned(N1, N1_SHA)
    now = read_deps()
    for name, made in (("U1c", u1c), ("(n1)", n1)):
        then = {f: made.get("deps", {}).get(f) for f in READ_DEPS}
        if then != now:
            raise C8poRefused(f"{name}'s records were made under producers {then}, now {now}")
    u1c_dir = DATA / Path(rn.U1C).parent
    u1c_code = json.loads((u1c_dir / "inputs.json").read_text())["code"]
    out = {a: (u1c_dir, u1c_code, cm.CKPT[a], u1c["S"][a]) for a in rn.ARMS_REUSED}
    # (n1)'s arms from where (n1)'s read found them (its `ckpt`), so a `c8pn --root` run reads here
    # too (/challenge-pr on #442, finding 1); the default root otherwise
    out.update({a: (DATA / Path(N1).parent, n1["code"], Path(n1.get("ckpt", {}).get(a, cn.CKPT[a])),
                    n1["S"][a]) for a in rn.ARMS_RECORD})
    return {"arms": out, "library_hash": u1c["inputs"]["library_hash"], "gated": u1c["gated"]}


def counts(root: Path, code: str, ck: Path, arm: str, items, taus) -> dict:
    """C[τ]: (items, 6) per-state outside counts, columns in ``ro.steps(arm)`` order."""
    from core.metrics import energy_violation_severity
    from trackC_writeup import c8pk_rules as pk
    from core import train_guard as tg
    st = ro.steps(arm)
    for s in st:
        if arm in rn.ARMS_NEW:       # a new arm's step needs a clean finish (/challenge-pr on #432, finding 2),
            tg.check_readable(ck, s)  # at the root its records name (#442, finding 1)
    C = {k: np.zeros((len(items), len(st)), int) for k in taus}
    for j, it in enumerate(items):
        for i, s in enumerate(st):
            f = root / "records" / arm / f"step{s}_{it.key}.json"
            r = json.loads(f.read_text())
            if r.get("code") != code or r.get("arm") != arm or r.get("step") != s \
                    or Path(r.get("source", "")).resolve() != (ck / "ckpt" / f"step{s}").resolve() \
                    or r.get("item_sha") != it.sha256:
                raise C8poRefused(f"{f}: not its producer's record (code, arm, step, source or item)")
            for k in taus:
                vio = np.zeros((1, len(r["e1c"]) - 1), int)
                for layer in energy_violation_severity(list(r["e1c"]), rel_tol=float(k))["violation_layers"]:
                    vio[0, layer - 1] = 1
                C[k][j, i] = int(pk.outside_count(vio)[0])
    return C


def read(a) -> int:
    from core import library
    from core.records import write_record
    out = Path(a.out).resolve()
    pr = producers()
    if library.library_hash("val", rn.K) != pr["library_hash"]:
        raise C8poRefused("the library's val prefix is not the one U1c and (n1) read")
    if tuple(pr["gated"]) != ro.TAUS:
        raise C8poRefused(f"U1c's gated τ {pr['gated']}, not the rule's {ro.TAUS}")
    items = library.load("val", rn.K, context="C8′ (o) read at shared steps")
    taus = list(ro.TAUS)
    C, ka = {}, {}
    for arm, (root, code, ck, stored) in pr["arms"].items():
        C[arm] = counts(root, code, ck, arm, items, taus)
        mine = {k: ro.s_six(C, arm, k).tolist() for k in taus}
        if any(mine[k] != list(stored[k]) for k in taus):
            raise C8poRefused(f"{arm}: six-state S re-derived from its records differs from the stored S")
        ka[arm] = "six-state S equal at every τ"
    res = ro.read(C, taus)
    body = {"design": "trackC_writeup/design-C8po.md", "rules": ro.code_sha(), "code": code_sha(),
            "deps": read_deps(), "u1c": rn.U1C_SHA, "n1": N1_SHA, "split": "val", "k": rn.K,
            "library_hash": pr["library_hash"], "gated": taus, "known_answer": ka,
            "S3": {arm: {k: ro.s_shared(C, arm, k).tolist() for k in taus} for arm in C}, **res}
    out.mkdir(parents=True, exist_ok=True)
    write_record(out / "reading.json", body, require_each=(("S3",),),
                 require=(("pairs", "M", "per_tau"), ("pairs", "M_R", "per_tau")))
    print(json.dumps({"pass": res["pass"], "checks": res["checks"], "R_o": res["R_o"], "word": res["word"],
                      "cells": {n: v["cell"] for n, v in res["pairs"].items()}}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="c8po")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("read").add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
