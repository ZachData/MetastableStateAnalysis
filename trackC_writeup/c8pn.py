"""
trackC_writeup/c8pn.py — C8′ (n1)'s records and read on library ``val`` (`design-C8pn.md`; rules and
labels in `c8pn_rules.py`). Forward passes on kept checkpoints, no training.

    export METS_DATA=/run/media/system/WDS_500/Mets/data
    python -m trackC_writeup.c8pn ka --out "$METS_DATA/trackC/c8p/<date>-n1"       # GPU, ≈ 1 min
    python -m trackC_writeup.c8pn records --out … --arms BKM BKX                    # GPU, any time
    python -m trackC_writeup.c8pn records --out … --arms BKM_R BKX_R BKL_R          # after training
    python -m trackC_writeup.c8pn read --out …                                      # CPU

**Reused, not re-recorded:** B_K↑, BKR, BKD and BKL's S on `val` come from (m) U1c's
``calibration.json`` (sha256 prefix ``c8pn_rules.U1C_SHA``), whose library prefix and τ must match.
**Known answer first** (``ka``; ``records`` refuses without it): this file's forward path and record
(`c8pm.states_text` + `c2_dose.record`) on BKL's six states for the first ``KA_N`` `val` items must
reproduce U1c's records, every e1c to `c8pm.KA_RTOL`, and the ids exactly; ``read`` also re-derives
BKL's S on those items from (n1)'s ka records and refuses if it differs from U1c's.

A new arm's step is read only through `core.train_guard.check_readable` (fails closed without a
clean ``done.json``). `test` is never opened here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from core import train_guard as tg
from trackA_force.a1a import REPO
from trackC_writeup import c8pm as cm
from trackC_writeup import c8pm_rules as rm
from trackC_writeup import c8pn_rules as rn
from trackC_writeup import c8pn_train as nt

DATA = Path(os.environ.get("METS_DATA", "/run/media/system/WDS_500/Mets/data"))
CKPT = {**{a: cm.CKPT[a] for a in ("BKM", "BKX", "BKL")}, **{a: nt.ROOT / a for a in rn.ARMS_NEW}}
KA_N = 8


class C8pnRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8pn.py", "trackC_writeup/c8pn_rules.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


def ckpt(arm: str, s: int) -> Path:
    if arm in rn.ARMS_NEW:
        tg.check_readable(CKPT[arm], s)
    return CKPT[arm] / "ckpt" / f"step{s}"


def rec_path(out: Path, arm: str, s: int, key: str) -> Path:
    return out / "records" / arm / f"step{s}_{key}.json"


def u1c() -> dict:
    p = DATA / rn.U1C
    if hashlib.sha256(p.read_bytes()).hexdigest()[:12] != rn.U1C_SHA:
        raise C8pnRefused(f"{p} is not (m) U1c's record {rn.U1C_SHA}")
    return json.loads(p.read_text())


def _items(k: int = rn.K):
    from core import library
    return library.load("val", k, context="C8′ (n1) read on val")


def _record(model, tok, device, it, arm, s, n_states) -> dict:
    from trackC_writeup import c2_dose as cd
    hs, ids = cm.states_text(model, tok, it.text, device)
    rec = cd.record(hs, ids, it.key, n_states)
    rec.update(arm=arm, step=s, source=str(CKPT[arm] / "ckpt" / f"step{s}"), item_sha=it.sha256,
               code=code_sha())
    return rec


def ka(a) -> int:
    from core.records import write_record
    torch, device, tok, cr = cm._setup()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ref = u1c()
    src = DATA / Path(rn.U1C).parent
    items = _items()[:KA_N]
    rows = []
    for s in rm.states("BKL"):
        model = cr.load_local(ckpt("BKL", s), device)
        n_states = model.config.num_hidden_layers + 1
        for it in items:
            mine = _record(model, tok, device, it, "BKL", s, n_states)
            theirs = json.loads(cm.rec_path(src, "BKL", s, it.key).read_text())
            err = float(np.max(np.abs(np.subtract(mine["e1c"], theirs["e1c"])) / np.abs(theirs["e1c"])))
            if mine["ids_sha"] != theirs["ids_sha"] or err > cm.KA_RTOL:
                raise C8pnRefused(f"known answer: BKL {s} {it.key}: ids {mine['ids_sha']} vs "
                                  f"{theirs['ids_sha']}, e1c rel err {err:.2e}")
            f = rec_path(out / "ka", "BKL", s, it.key)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(mine) + "\n")  # json-writer: one forward pass's raw record, read back by S
            rows.append({"step": s, "item": it.key, "e1c_rel_err": err})
        del model
        torch.cuda.empty_cache()
    write_record(out / "ka.json", {"code": code_sha(), "u1c": rn.U1C_SHA, "rtol": cm.KA_RTOL,
                                   "rows": rows, "max_rel_err": max(r["e1c_rel_err"] for r in rows)},
                 require=("rows",), allow_constant={"rows": "an exact reproduction gives 0 everywhere"})
    print(json.dumps({"ka": "pass", "max_rel_err": max(r["e1c_rel_err"] for r in rows)}))
    return 0


def records(a) -> int:
    from core import library
    out = Path(a.out).resolve()
    kaj = out / "ka.json"
    if not kaj.exists() or json.loads(kaj.read_text())["code"] != code_sha():
        raise C8pnRefused("no known answer under this code: run `ka` first")
    bad = set(a.arms) - set(rn.ARMS_RECORD)
    if bad:
        raise C8pnRefused(f"(n1) records only {rn.ARMS_RECORD}; {sorted(bad)} come from U1c")
    items = _items()
    lib = library.library_hash("val", rn.K)
    if lib != u1c()["inputs"]["library_hash"]:
        raise C8pnRefused("the library's val prefix is not the one U1c read")
    torch, device, tok, cr = cm._setup()
    first = True
    for arm in a.arms:
        for s in rn.states(arm):
            for it in items:
                f = rec_path(out, arm, s, it.key)
                if f.exists():
                    _check_rec(json.loads(f.read_text()), arm, s, it.sha256, f)
            todo = [it for it in items if not rec_path(out, arm, s, it.key).exists()]
            if not todo:
                continue
            model = cr.load_local(ckpt(arm, s), device)
            n_states = model.config.num_hidden_layers + 1
            for it in todo:
                rec = _record(model, tok, device, it, arm, s, n_states)
                f = rec_path(out, arm, s, it.key)
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(rec) + "\n")  # json-writer: one forward pass's raw record, read back by S
                if first:
                    print(f"first record populated: {arm} {s} {it.key} n {rec['n']} "
                          f"e1c[0] {rec['e1c'][0]:.6f}", flush=True)
                    first = False
            del model
            torch.cuda.empty_cache()
    return 0


def _check_rec(rec: dict, arm: str, step: int, item_sha: Optional[str], f: Path) -> None:
    if rec.get("code") != code_sha() or rec.get("arm") != arm or rec.get("step") != step \
            or Path(rec.get("source", "")).resolve() != (CKPT[arm] / "ckpt" / f"step{step}").resolve() \
            or (item_sha is not None and rec.get("item_sha") != item_sha):
        raise C8pnRefused(f"{f}: made under other code, from another checkpoint or for another item")


def per_item_S(root: Path, arm: str, keys, taus, shas) -> dict:
    """S per τ over items, (k)'s statistic (as `c8pm.per_item_S`, on this file's records)."""
    from core.metrics import energy_violation_severity
    from trackC_writeup import c8pk_rules as pk
    st = rn.states(arm)
    S = {k: [] for k in taus}
    for key in keys:
        recs = []
        for s in st:
            f = rec_path(root, arm, s, key)
            r = json.loads(f.read_text())
            _check_rec(r, arm, s, shas.get(key), f)
            recs.append(r)
        for k in taus:
            vio = np.zeros((len(st), len(recs[0]["e1c"]) - 1), int)
            for i, r in enumerate(recs):
                for layer in energy_violation_severity(list(r["e1c"]), rel_tol=float(k))["violation_layers"]:
                    vio[i, layer - 1] = 1
            S[k].append(int(pk.outside_count(vio).sum()))
    return S


def read(a) -> int:
    from core import library
    from core.records import write_record
    from trackC_writeup import c4pdf_read as pr
    out = Path(a.out).resolve()
    ref = u1c()
    items = _items()
    if library.library_hash("val", rn.K) != ref["inputs"]["library_hash"]:
        raise C8pnRefused("the library's val prefix is not the one U1c read")
    keys, shas = [it.key for it in items], {it.key: it.sha256 for it in items}
    taus = list(pr.gated_arms())
    if tuple(taus) != rn.TAUS or tuple(ref["gated"]) != rn.TAUS:
        raise C8pnRefused(f"gate τ {taus}, U1c's {ref['gated']}, not the rule's {rn.TAUS}")
    S = {arm: {k: list(ref["S"][arm][k]) for k in taus} for arm in rn.ARMS_REUSED}
    ka_S = per_item_S(out / "ka", "BKL", keys[:KA_N], taus, shas)
    if any(ka_S[k] != S["BKL"][k][:KA_N] for k in taus):
        raise C8pnRefused("BKL's S from (n1)'s ka records differs from U1c's on the same items")
    for arm in rn.ARMS_RECORD:
        S[arm] = per_item_S(out, arm, keys, taus, shas)
    res = rn.read(S, taus)
    body = {"design": "trackC_writeup/design-C8pn.md", "rules": rn.code_sha(), "code": code_sha(),
            "deps": cm.deps(), "u1c": rn.U1C_SHA, "split": "val", "k": rn.K,
            "library_hash": ref["inputs"]["library_hash"], "ckpt": {x: str(CKPT[x]) for x in rn.ARMS_RECORD},
            "gated": taus, "S": S, **res}
    write_record(out / "reading.json", body, require_each=(("S",),),
                 require=(("pairs", "M", "per_tau"), ("pairs", "M_R", "per_tau")))
    print(json.dumps({"pass": res["pass"], "R": res["R"], "R_n": res["R_n"], "orders": res["orders"],
                      "cells": {n: v["cell"] for n, v in res["pairs"].items()}}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="c8pn")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("ka", "read"):
        sub.add_parser(name).add_argument("--out", required=True)
    q = sub.add_parser("records")
    q.add_argument("--out", required=True)
    q.add_argument("--arms", nargs="+", required=True)
    a = ap.parse_args(argv)
    return {"ka": ka, "records": records, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
