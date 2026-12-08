"""
trackC_writeup/c8pwarm_anchor.py — C8′ (warm′): the restart's start state (step 256, B_K's and BKO's
shared file) on (warm)'s 256 items by (o′)'s producer, beside BKO's and B_K's counts
(`design-C8pwarm.md` "(warm′)"). Descriptive. A separate module so `c8pwarm`'s hash, and its
known answer (`ka.json`, the same producer), stay valid.

    python -m trackC_writeup.c8pwarm_anchor records --out "$METS_DATA/trackC/c8p/2026-12-08-warm"   # GPU, ≈ 1 min
    python -m trackC_writeup.c8pwarm_anchor read --out …                                            # CPU
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8pop as op
from trackC_writeup import c8pwarm as w

ARM, STEP = "S256", 256
# the other orders' twins, same start file and items; their producers' known answers reproduced U1c exactly
OTHERS = {"BK_R": "trackC/c8p/2026-12-06-opp", "BK_3": "trackC/c8p/2026-12-06-n2"}
CK = op.BK_ROOT / "ckpt" / f"step{STEP}"
SHA16 = "9e627abee86458f9"                           # BK's and BKO's step256 model.safetensors


class C8pwarmAnchorRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8pwarm_anchor.py").read_bytes()).hexdigest()[:12]


def _shared_start() -> None:
    for root in (op.BK_ROOT, w.BKO_ROOT):
        f = root / "ckpt" / f"step{STEP}" / "model.safetensors"
        if hashlib.sha256(f.read_bytes()).hexdigest()[:16] != SHA16:
            raise C8pwarmAnchorRefused(f"{f} is not the shared start state {SHA16}")


def _check_rec(r: dict, item_sha: str, f: Path) -> None:
    if r.get("code") != op.code_sha() or r.get("deps") != op.deps() or r.get("arm") != ARM \
            or r.get("step") != STEP or Path(r.get("source", "")).resolve() != CK.resolve() \
            or r.get("item_sha") != item_sha:
        raise C8pwarmAnchorRefused(f"{f}: made under other code or producers, from another checkpoint or item")


def records(a) -> int:
    from trackC_writeup import c8pm as cm
    out = Path(a.out).resolve()
    w._ka_ok(out)
    _shared_start()
    items = op._items()
    todo = [it for it in items if not op.rec_path(out, ARM, STEP, it.key).exists()]
    torch, device, tok, cr = cm._setup()
    model = cr.load_local(CK, device)
    n_states = model.config.num_hidden_layers + 1
    for j, it in enumerate(todo):
        rec = op._record(model, tok, device, it, ARM, STEP, CK, n_states)
        op._write_raw(op.rec_path(out, ARM, STEP, it.key), rec)
        if j == 0:
            print(f"first record populated: {ARM} {it.key} n {rec['n']} e1c[0] {rec['e1c'][0]:.6f} len {len(rec['e1c'])}",
                  flush=True)
    return 0


def read(a) -> int:
    from core.metrics import energy_violation_severity
    from core.records import write_record
    from trackC_writeup import c8pk_rules as pk
    out = Path(a.out).resolve()
    w._ka_ok(out)
    _shared_start()
    items = op._items()
    warm = json.loads((out / "reading.json").read_text())
    from trackC_writeup import c8po_rules as ro
    CO = w.counts(out, w.ARM, w.BKO_ROOT, items, w.TAUS, w._check_rec)
    CB = w.counts(w.OP_OUT, "BK", op.BK_ROOT, items, w.TAUS, op._check_rec)
    res = {}
    for k in w.TAUS:
        c = np.zeros(len(items), int)
        for j, it in enumerate(items):
            f = op.rec_path(out, ARM, STEP, it.key)
            r = json.loads(f.read_text())
            _check_rec(r, it.sha256, f)
            vio = np.zeros((1, len(r["e1c"]) - 1), int)
            for layer in energy_violation_severity(list(r["e1c"]), rel_tol=float(k))["violation_layers"]:
                vio[0, layer - 1] = 1
            c[j] = int(pk.outside_count(vio)[0])
        fam = warm["family"][k]
        res[k] = {"_start": c.tolist(), "S256_mean": float(c.mean()), "S256_n_nonzero": int((c != 0).sum()),
                  "BKO_mean": fam["BKO_mean"], "BK_mean": fam["BK_mean"], "states": warm["states"],
                  # added after the first read (post hoc, descriptive): per item, each run minus the start
                  "paired_minus_start": {a: [ro.sign_cell(C[k][:, i] - c) for i in range(len(w.STATES))]
                                         for a, C in (("BK", CB), ("BKO", CO))}}
    others = {}
    for arm, rel in OTHERS.items():
        d = w.DATA / rel
        ka_code = json.loads((d / "ka.json").read_text())["code"]

        def chk(r, s, item_sha, f, arm=arm, ka_code=ka_code):
            if r.get("arm") != arm or r.get("step") != s or r.get("item_sha") != item_sha or r.get("code") != ka_code:
                raise C8pwarmAnchorRefused(f"{f}: not {arm} at {s} on this item under its known-answered producer")
        others[arm] = {"dir": rel, "producer": ka_code, "cells": {}}
        CT = w.counts(d, arm, None, items, w.TAUS, chk)
        for k in w.TAUS:
            c = np.asarray([res[k]["_start"][j] for j in range(len(items))])
            others[arm]["cells"][k] = [ro.sign_cell(CT[k][:, i] - c) for i in range(len(w.STATES))]
    for k in res:
        res[k].pop("_start")
    body = {"design": "trackC_writeup/design-C8pwarm.md (warm′)", "others_minus_start": others, "code": code_sha(), "producer": op.code_sha(),
            "deps": op.deps(), "start": str(CK), "start_sha16": SHA16,
            "warm_reading": hashlib.sha256((out / "reading.json").read_bytes()).hexdigest()[:12], "anchor": res}
    write_record(out / "anchor.json", body, require=(("anchor",),))
    print(json.dumps({k: {"S256": round(v["S256_mean"], 4), "BKO": [round(x, 4) for x in v["BKO_mean"]],
                          "BK": [round(x, 4) for x in v["BK_mean"]]} for k, v in res.items()}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="c8pwarm_anchor")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("records", "read"):
        sub.add_parser(name).add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"records": records, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
