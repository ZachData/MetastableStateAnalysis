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
clean ``done.json``), **cached records included** (C8′'s harness list, CodeRabbit on #426). Each new
record carries ``deps``, the producers it was made with beyond this file and its rules, and a cached
record is read only under the same producers. (n1) U1's records predate that: they are accepted
only with their producing code ``LEGACY["code"]`` and while every producer (n1) recorded is
unchanged (``LEGACY["deps"]``, its `reading.json`'s ``deps``). `test` is never opened here.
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
#: the producers a record depends on beyond this file and its rules (C8′'s harness list, #426)
DEPS = cm.DEPS + ("trackC_writeup/c8pm.py", "trackC_writeup/c8pm_rules.py", "trackC_writeup/c4pdf_read.py")
#: (n1) U1's records (2026-12-02), made before records carried ``deps``: their code, and every
#: producer in ``DEPS`` as it was then. The first four are what (n1)'s `reading.json`
#: (`39873f8ac5c4`) recorded; the last three it did not record, and git shows them unchanged from
#: before (n1)'s records (`c949b09`) to this pin (last change `eab54f9`; /challenge-pr on #432, 1)
LEGACY = {"code": "87209d5ba649",
          "deps": {"trackC_writeup/c2_dose.py": "4fe4da48bcfd", "core/metrics.py": "efe4de85d5e3",
                   "trackC_writeup/c8pk_rules.py": "9be00c71a095", "trackC_writeup/c4pdf_rules.py": "e086bf4331d0",
                   "trackC_writeup/c8pm.py": "2b23b7893425", "trackC_writeup/c8pm_rules.py": "b4e5daa0a90c",
                   "trackC_writeup/c4pdf_read.py": "71a326256a75"}}


class C8pnRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8pn.py", "trackC_writeup/c8pn_rules.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


def deps() -> dict:
    return {f: cm.file_sha(f) for f in DEPS}


def readable(arm: str, s: int) -> None:
    """A new arm's step must have a clean finish at or past it, whether or not its records are cached."""
    if arm in rn.ARMS_NEW:
        tg.check_readable(CKPT[arm], s)


def ckpt(arm: str, s: int) -> Path:
    if arm in rn.ARMS_NEW:
        tg.check_readable(CKPT[arm], s)
    return CKPT[arm] / "ckpt" / f"step{s}"


def use_root(root: Optional[str]) -> None:
    """Read the new arms from the root ``c8pn_train train --root`` wrote them to (default ``nt.ROOT``;
    CodeRabbit on #428, #439)."""
    if root is not None:
        CKPT.update({a: nt.arm_dir(Path(root), a) for a in rn.ARMS_NEW})


def rec_path(out: Path, arm: str, s: int, key: str) -> Path:
    return out / "records" / arm / f"step{s}_{key}.json"


def _write_raw(f: Path, rec: dict) -> None:
    """One forward pass's raw record, written whole or not at all: a stop mid-write leaves a ``.tmp``,
    never a truncated record that the cache check would parse (CodeRabbit on #427, #433)."""
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec) + "\n")  # json-writer: one forward pass's raw record, read back by S
    os.replace(tmp, f)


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
               code=code_sha(), deps=deps())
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
            _write_raw(rec_path(out / "ka", "BKL", s, it.key), mine)
            rows.append({"step": s, "item": it.key, "e1c_rel_err": err})
        del model
        torch.cuda.empty_cache()
    write_record(out / "ka.json", {"code": code_sha(), "deps": deps(), "u1c": rn.U1C_SHA, "rtol": cm.KA_RTOL,
                                   "rows": rows, "max_rel_err": max(r["e1c_rel_err"] for r in rows)},
                 require=("rows",), allow_constant={"rows": "an exact reproduction gives 0 everywhere"})
    print(json.dumps({"ka": "pass", "max_rel_err": max(r["e1c_rel_err"] for r in rows)}))
    return 0


def records(a) -> int:
    from core import library
    out = Path(a.out).resolve()
    use_root(a.root)
    kaj = out / "ka.json"
    k0 = json.loads(kaj.read_text()) if kaj.exists() else {}
    if k0.get("code") != code_sha() or k0.get("deps") != deps():
        raise C8pnRefused("no known answer under this code and these producers: run `ka` first")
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
            readable(arm, s)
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
                _write_raw(rec_path(out, arm, s, it.key), rec)
                if first:
                    print(f"first record populated: {arm} {s} {it.key} n {rec['n']} "
                          f"e1c[0] {rec['e1c'][0]:.6f}", flush=True)
                    first = False
            del model
            torch.cuda.empty_cache()
    return 0


def producers_ok(rec: dict) -> bool:
    """The record was made with today's producers: its own ``deps``, or, for (n1) U1's records,
    the pinned legacy code with every producer unchanged since they were made."""
    if "deps" in rec:
        return rec.get("code") == code_sha() and rec["deps"] == deps()
    now = {f: cm.file_sha(f) for f in LEGACY["deps"]}
    return rec.get("code") == LEGACY["code"] and now == LEGACY["deps"]


def _check_rec(rec: dict, arm: str, step: int, item_sha: Optional[str], f: Path) -> None:
    if not producers_ok(rec):
        raise C8pnRefused(f"{f}: made under other code or other producers")
    if rec.get("arm") != arm or rec.get("step") != step \
            or Path(rec.get("source", "")).resolve() != (CKPT[arm] / "ckpt" / f"step{step}").resolve() \
            or (item_sha is not None and rec.get("item_sha") != item_sha):
        raise C8pnRefused(f"{f}: made under other code, from another checkpoint or for another item")


def per_item_S(root: Path, arm: str, keys, taus, shas) -> dict:
    """S per τ over items, (k)'s statistic (as `c8pm.per_item_S`, on this file's records)."""
    from core.metrics import energy_violation_severity
    from trackC_writeup import c8pk_rules as pk
    st = rn.states(arm)
    for s in st:
        readable(arm, s)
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
    use_root(a.root)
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
            "deps": deps(), "u1c": rn.U1C_SHA, "split": "val", "k": rn.K,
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
    sub.add_parser("ka").add_argument("--out", required=True)
    for name in ("records", "read"):
        q = sub.add_parser(name)
        q.add_argument("--out", required=True)
        q.add_argument("--root", default=None, help="the new arms' training root (default c8pn_train.ROOT)")
        if name == "records":
            q.add_argument("--arms", nargs="+", required=True)
    a = ap.parse_args(argv)
    return {"ka": ka, "records": records, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
