"""
trackC_writeup/c8popp.py — C8′ (o″): BK_R's records on library ``val`` and the read on both data orders
(`design-C8popp.md`; rules and labels in `c8popp_rules.py`).

    export METS_DATA=/run/media/system/WDS_500/Mets/data
    python -m trackC_writeup.c8popp ka --out "$METS_DATA/trackC/c8p/<date>-opp"       # GPU, ≈ 1 min
    python -m trackC_writeup.c8popp records --out …                                   # GPU, ≈ 9 min
    python -m trackC_writeup.c8popp read --out …                                      # CPU, seconds

**Known answers first, refusing.** ``ka``: this file's forward path reproduces (m) U1c's BKL records
(as (o′)'s). ``read``: every arm's counts through `c8po` (records checked, six-state S re-derived =
stored); B_K's through (o′)'s `c8pop.bk_counts` on (o′)'s records (their code and producers checked
there); BK_R's from this file's records, each step through ``check_readable``; the twin checks
(`c8pop_twin.twin_ok`) for every arm against its own order's twin. `test` is never opened.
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
from trackC_writeup import c8popp_rules as rq

DATA = Path(os.environ.get("METS_DATA", "/run/media/system/WDS_500/Mets/data"))
#: (o′)'s records of B_K and its twin check (`status-C.md` "C8′ (o′) and (q) on one page")
OP_OUT = DATA / "trackC/c8p/2026-12-06-op"
KA_N = 8
DEPS = ("trackC_writeup/c2_dose.py", "core/metrics.py", "trackC_writeup/c8pk_rules.py",
        "trackC_writeup/c8pm.py", "trackC_writeup/c8po.py", "trackC_writeup/c8po_rules.py",
        "trackC_writeup/c8pm_rules.py", "trackC_writeup/c8pop.py", "trackC_writeup/c8pop_rules.py",
        "trackC_writeup/c8pop_twin.py")


class C8poppRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8popp.py", "trackC_writeup/c8popp_rules.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


def deps() -> dict:
    from trackC_writeup import c8pm as cm
    return {f: cm.file_sha(f) for f in DEPS}


def bkr_root() -> Path:
    from trackC_writeup import c8popp_train as pt
    return pt.ROOT / pt.ARM


def rec_path(out: Path, s: int, key: str) -> Path:
    return out / "records" / "BK_R" / f"step{s}_{key}.json"


def _record(model, tok, device, it, arm: str, s: int, src: Path, n_states: int) -> dict:
    from trackC_writeup import c2_dose as cd
    from trackC_writeup import c8pm as cm
    hs, ids = cm.states_text(model, tok, it.text, device)
    rec = cd.record(hs, ids, it.key, n_states)
    rec.update(arm=arm, step=s, source=str(src), item_sha=it.sha256, code=code_sha(), deps=deps())
    return rec


def _items():
    from core import library
    from trackC_writeup import c8pn_rules as rn
    return library.load("val", rn.K, context="C8′ (o″) BK_R on val")


def ka(a) -> int:
    from core.records import write_record
    from trackC_writeup import c8pm as cm
    from trackC_writeup import c8pm_rules as rm
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8po as co
    out = Path(a.out).resolve()
    co._pinned(rn.U1C, rn.U1C_SHA)
    src = DATA / Path(rn.U1C).parent
    torch, device, tok, cr = cm._setup()
    items = _items()[:KA_N]
    rows = []
    for s in rm.states("BKL"):
        ck = cm.CKPT["BKL"] / "ckpt" / f"step{s}"
        model = cr.load_local(ck, device)
        n_states = model.config.num_hidden_layers + 1
        for it in items:
            mine = _record(model, tok, device, it, "BKL", s, ck, n_states)
            theirs = json.loads(cm.rec_path(src, "BKL", s, it.key).read_text())
            err = float(np.max(np.abs(np.subtract(mine["e1c"], theirs["e1c"])) / np.abs(theirs["e1c"])))
            if mine["ids_sha"] != theirs["ids_sha"] or err > cm.KA_RTOL:
                raise C8poppRefused(f"known answer: BKL {s} {it.key}: ids {mine['ids_sha']} vs "
                                    f"{theirs['ids_sha']}, e1c rel err {err:.2e}")
            rows.append({"step": s, "item": it.key, "e1c_rel_err": err})
        del model
        torch.cuda.empty_cache()
    write_record(out / "ka.json", {"code": code_sha(), "deps": deps(), "u1c": rn.U1C_SHA, "rtol": cm.KA_RTOL,
                                   "rows": rows, "max_rel_err": max(r["e1c_rel_err"] for r in rows)},
                 require=("rows",), allow_constant={"rows": "an exact reproduction gives 0 everywhere"})
    print(json.dumps({"ka": "pass", "max_rel_err": max(r["e1c_rel_err"] for r in rows)}))
    return 0


def _check_rec(r: dict, s: int, item_sha: str, f: Path) -> None:
    if r.get("code") != code_sha() or r.get("deps") != deps() or r.get("arm") != "BK_R" or r.get("step") != s \
            or Path(r.get("source", "")).resolve() != (bkr_root() / "ckpt" / f"step{s}").resolve() \
            or r.get("item_sha") != item_sha:
        raise C8poppRefused(f"{f}: made under other code or producers, from another checkpoint or item")


def records(a) -> int:
    from core import library
    from trackC_writeup import c8pm as cm
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8po as co
    out = Path(a.out).resolve()
    k0 = json.loads((out / "ka.json").read_text()) if (out / "ka.json").exists() else {}
    if k0.get("code") != code_sha() or k0.get("deps") != deps():
        raise C8poppRefused("no known answer under this code and these producers: run `ka` first")
    u1c = co._pinned(rn.U1C, rn.U1C_SHA)
    if library.library_hash("val", rn.K) != u1c["inputs"]["library_hash"]:
        raise C8poppRefused("the library's val prefix is not the one U1c read")
    root = bkr_root()
    for s in rq.BKR_STATES:
        tg.check_readable(root, s)
    items = _items()
    torch, device, tok, cr = cm._setup()
    first = True
    for s in rq.BKR_STATES:
        for it in items:
            f = rec_path(out, s, it.key)
            if f.exists():
                _check_rec(json.loads(f.read_text()), s, it.sha256, f)
        todo = [it for it in items if not rec_path(out, s, it.key).exists()]
        if not todo:
            continue
        ck = root / "ckpt" / f"step{s}"
        model = cr.load_local(ck, device)
        n_states = model.config.num_hidden_layers + 1
        for it in todo:
            rec = _record(model, tok, device, it, "BK_R", s, ck, n_states)
            f = rec_path(out, s, it.key)
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec) + "\n")  # json-writer: one forward pass's raw record, read back by read
            os.replace(tmp, f)
            if first:
                print(f"first record populated: BK_R {s} {it.key} n {rec['n']} e1c[0] {rec['e1c'][0]:.6f}",
                      flush=True)
                first = False
        del model
        torch.cuda.empty_cache()
    return 0


def bkr_counts(out: Path, items, taus) -> dict:
    from core.metrics import energy_violation_severity
    from trackC_writeup import c8pk_rules as pk
    root = bkr_root()
    for s in rq.BKR_STATES:
        tg.check_readable(root, s)
    CB = {k: np.zeros((len(items), len(rq.BKR_STATES)), int) for k in taus}
    for j, it in enumerate(items):
        for i, s in enumerate(rq.BKR_STATES):
            f = rec_path(out, s, it.key)
            r = json.loads(f.read_text())
            _check_rec(r, s, it.sha256, f)
            for k in taus:
                vio = np.zeros((1, len(r["e1c"]) - 1), int)
                for layer in energy_violation_severity(list(r["e1c"]), rel_tol=float(k))["violation_layers"]:
                    vio[0, layer - 1] = 1
                CB[k][j, i] = int(pk.outside_count(vio)[0])
    return CB


def twins() -> dict:
    from trackC_writeup import c8pm as cm
    from trackC_writeup import c8pn as cn
    from trackC_writeup import c8pop_twin as tw
    roots = {"BKR": cm.CKPT["BKR"], **{a: cn.CKPT[a] for a in ("BKM_R", "BKX_R", "BKL_R")}}
    return {"K": tw.all_twins(), "R": {a: tw.twin_ok(a, r, bkr_root()) for a, r in roots.items()}}


def losses_r() -> dict:
    """(q) on BKR's order, described only: each arm's loss minus BK_R's over (o′)'s spans."""
    from trackC_writeup import c8pm as cm
    from trackC_writeup import c8pn as cn
    from trackC_writeup import c8pop as cp
    roots = {"BKR": cm.CKPT["BKR"], **{a: cn.CKPT[a] for a in ("BKM_R", "BKX_R", "BKL_R")}}
    bk = {r["step"]: r["loss"] for r in cp._log(bkr_root()) if "step" in r}
    out = {}
    for arm, root in roots.items():
        lg = {r["step"]: r["loss"] for r in cp._log(root) if "step" in r}
        w = cp.WINDOW[arm]
        row = {}
        for lo, hi in cp.Q_SPANS:
            st = [s for s in range(w + lo, w + hi + 1) if s in lg and s in bk]
            if st:
                row[f"+{lo}..+{hi}"] = {"n": len(st), "minus_BK_R": float(np.mean([lg[s] - bk[s] for s in st]))}
        out[arm] = row
    return out


def read(a) -> int:
    from core import library
    from core.records import write_record
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8po as co
    from trackC_writeup import c8po_rules as ro
    from trackC_writeup import c8pop as cp
    out = Path(a.out).resolve()
    pr = co.producers()
    if library.library_hash("val", rn.K) != pr["library_hash"]:
        raise C8poppRefused("the library's val prefix is not the one U1c and (n1) read")
    if tuple(pr["gated"]) != rq.TAUS:
        raise C8poppRefused(f"U1c's gated τ {pr['gated']}, not the rule's {rq.TAUS}")
    cp.bk_ok()
    tw = twins()
    items = library.load("val", rn.K, context="C8′ (o″) read")
    taus = list(rq.TAUS)
    C, kas = {}, {}
    for arm in rq.ARMS_K + rq.ARMS_R:
        root, code, ck, stored = pr["arms"][arm]
        C[arm] = co.counts(root, code, ck, arm, items, taus)
        if any(ro.s_six(C, arm, k).tolist() != list(stored[k]) for k in taus):
            raise C8poppRefused(f"{arm}: six-state S re-derived from its records differs from the stored S")
        kas[arm] = "six-state S equal at every τ"
    CB = cp.bk_counts(OP_OUT, items, taus)
    CBR = bkr_counts(out, items, taus)
    res = rq.read(C, CB, CBR, taus)
    body = {"design": "trackC_writeup/design-C8popp.md", "rules": rq.code_sha(), "code": code_sha(),
            "deps": deps(), "u1c": rn.U1C_SHA, "n1": co.N1_SHA, "split": "val", "k": rn.K,
            "library_hash": pr["library_hash"], "gated": taus, "bk_r_root": str(bkr_root()),
            "known_answer": kas, "twins": tw,
            "ka_json_sha": hashlib.sha256((out / "ka.json").read_bytes()).hexdigest()[:12],
            "D": {n: {k: v["mean"] for k, v in p["per_tau"].items()} for n, p in res["pairs"].items()},
            "G_R": {k: rq.rp.g_age(rq.bk_cols(CBR), k).tolist() for k in taus}, **res, "q_losses_R": losses_r()}
    write_record(out / "reading.json", body, require_each=(("D",),),
                 require=(("pairs", "M_eR", "per_tau"), ("pairs", "X_eR", "per_tau"), ("G_R",)),
                 allow_constant={"twins": "identical starts give 0 at 257"})
    print(json.dumps({"pass": res["pass"], "R_opp": res["R_opp"], "R_age_R": res["R_age_R"],
                      "checks": {o: v["checks"] for o, v in res["checks"].items()},
                      "cells": {n: v["cell"] for n, v in res["pairs"].items()}}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="c8popp")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("ka", "records", "read"):
        sub.add_parser(name).add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"ka": ka, "records": records, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
