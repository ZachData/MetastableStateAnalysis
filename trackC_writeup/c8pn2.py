"""
trackC_writeup/c8pn2.py — C8′ (n2): the third order's records on library ``val`` and the read
(`design-C8pn2.md`; rules and labels in `c8pn2_rules.py`).

    export METS_DATA=/run/media/system/WDS_500/Mets/data
    python -m trackC_writeup.c8pn2 ka --out "$METS_DATA/trackC/c8p/<date>-n2"                 # GPU, ≈ 1 min
    python -m trackC_writeup.c8pn2 records --out … --arms BK_3 BKM_3                          # GPU, ≈ 9 min an arm
    python -m trackC_writeup.c8pn2 read --out …                                               # CPU

**Known answers first, refusing.** ``ka``: this file's forward path reproduces (m) U1c's BKL records.
``read``: (o″)'s inputs re-assembled through (o″)'s own checked path (`c8popp`), and (o″)'s rule on them
must give the pinned ``reading.json``'s cells and D; every third-order step read through
``check_readable``; ``twins3``, the twin check with #468's two gaps closed (BK_3's own lr, every arm's
``perm_sha256``). `test` is never opened.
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
from trackC_writeup import c8pn2_rules as r3
from trackC_writeup import c8pn2_train as t3

DATA = Path(os.environ.get("METS_DATA", "/run/media/system/WDS_500/Mets/data"))
#: (o″)'s output: its BK_R records and its reading (pinned)
OPP_OUT = DATA / "trackC/c8p/2026-12-06-opp"
OPP_READING_SHA = "2f9c56a91189"
BKR_PERM = "83bd16f5e932"                       # BKR's order (c8pm_train seed 1), from its meta.json
KA_N = 8
DEPS = ("trackC_writeup/c2_dose.py", "core/metrics.py", "trackC_writeup/c8pk_rules.py",
        "trackC_writeup/c8pm.py", "trackC_writeup/c8po.py", "trackC_writeup/c8po_rules.py",
        "trackC_writeup/c8pm_rules.py", "trackC_writeup/c8pop.py", "trackC_writeup/c8pop_rules.py",
        "trackC_writeup/c8pop_twin.py", "trackC_writeup/c8popp.py", "trackC_writeup/c8popp_rules.py")


class C8pn2Refused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8pn2.py", "trackC_writeup/c8pn2_rules.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


def deps() -> dict:
    from trackC_writeup import c8pm as cm
    return {f: cm.file_sha(f) for f in DEPS}


def arm_root(arm: str) -> Path:
    return t3.ROOT / arm


def states(arm: str):
    from trackC_writeup import c8po_rules as ro
    from trackC_writeup import c8popp_rules as rq
    return rq.BKR_STATES if arm == "BK_3" else ro.steps(r3.NAME[arm])


def rec_path(out: Path, arm: str, s: int, key: str) -> Path:
    return out / "records" / arm / f"step{s}_{key}.json"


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
    return library.load("val", rn.K, context="C8′ (n2) on val")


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
                raise C8pn2Refused(f"known answer: BKL {s} {it.key}: ids {mine['ids_sha']} vs "
                                   f"{theirs['ids_sha']}, e1c rel err {err:.2e}")
            rows.append({"step": s, "item": it.key, "e1c_rel_err": err})
        del model
        torch.cuda.empty_cache()
    write_record(out / "ka.json", {"code": code_sha(), "deps": deps(), "u1c": rn.U1C_SHA, "rtol": cm.KA_RTOL,
                                   "rows": rows, "max_rel_err": max(r["e1c_rel_err"] for r in rows)},
                 require=("rows",), allow_constant={"rows": "an exact reproduction gives 0 everywhere"})
    print(json.dumps({"ka": "pass", "max_rel_err": max(r["e1c_rel_err"] for r in rows)}))
    return 0


def _check_rec(r: dict, arm: str, s: int, item_sha: str, f: Path) -> None:
    if r.get("code") != code_sha() or r.get("deps") != deps() or r.get("arm") != arm or r.get("step") != s \
            or Path(r.get("source", "")).resolve() != (arm_root(arm) / "ckpt" / f"step{s}").resolve() \
            or r.get("item_sha") != item_sha:
        raise C8pn2Refused(f"{f}: made under other code or producers, from another checkpoint or item")


def records(a) -> int:
    from core import library
    from trackC_writeup import c8pm as cm
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8po as co
    out = Path(a.out).resolve()
    k0 = json.loads((out / "ka.json").read_text()) if (out / "ka.json").exists() else {}
    if k0.get("code") != code_sha() or k0.get("deps") != deps():
        raise C8pn2Refused("no known answer under this code and these producers: run `ka` first")
    u1c = co._pinned(rn.U1C, rn.U1C_SHA)
    if library.library_hash("val", rn.K) != u1c["inputs"]["library_hash"]:
        raise C8pn2Refused("the library's val prefix is not the one U1c read")
    for arm in a.arms:
        for s in states(arm):
            tg.check_readable(arm_root(arm), s)
    items = _items()
    torch, device, tok, cr = cm._setup()
    first = True
    for arm in a.arms:
        for s in states(arm):
            for it in items:
                f = rec_path(out, arm, s, it.key)
                if f.exists():
                    _check_rec(json.loads(f.read_text()), arm, s, it.sha256, f)
            todo = [it for it in items if not rec_path(out, arm, s, it.key).exists()]
            if not todo:
                continue
            ck = arm_root(arm) / "ckpt" / f"step{s}"
            model = cr.load_local(ck, device)
            n_states = model.config.num_hidden_layers + 1
            for it in todo:
                rec = _record(model, tok, device, it, arm, s, ck, n_states)
                f = rec_path(out, arm, s, it.key)
                f.parent.mkdir(parents=True, exist_ok=True)
                tmp = f.with_suffix(".tmp")
                tmp.write_text(json.dumps(rec) + "\n")  # json-writer: one forward pass's raw record, read back by read
                os.replace(tmp, f)
                if first:
                    print(f"first record populated: {arm} {s} {it.key} n {rec['n']} e1c[0] {rec['e1c'][0]:.6f}",
                          flush=True)
                    first = False
            del model
            torch.cuda.empty_cache()
    return 0


def counts3(out: Path, items, taus) -> tuple:
    """(C3, CB3): per-state outside counts of the three arms (items, 6) and of BK_3 (items, 9)."""
    from core.metrics import energy_violation_severity
    from trackC_writeup import c8pk_rules as pk
    res = {}
    for arm in ("BK_3",) + r3.ARMS3:
        st = states(arm)
        for s in st:
            tg.check_readable(arm_root(arm), s)
        c = {k: np.zeros((len(items), len(st)), int) for k in taus}
        for j, it in enumerate(items):
            for i, s in enumerate(st):
                f = rec_path(out, arm, s, it.key)
                r = json.loads(f.read_text())
                _check_rec(r, arm, s, it.sha256, f)
                for k in taus:
                    vio = np.zeros((1, len(r["e1c"]) - 1), int)
                    for layer in energy_violation_severity(list(r["e1c"]), rel_tol=float(k))["violation_layers"]:
                        vio[0, layer - 1] = 1
                    c[k][j, i] = int(pk.outside_count(vio)[0])
        res[arm] = c
    return {a: res[a] for a in r3.ARMS3}, res["BK_3"]


def _log(root: Path) -> dict:
    return {r["step"]: r for r in (json.loads(x) for x in (root / "train_log.jsonl").read_text().splitlines()
                                   if x.strip()) if "step" in r}


def twins3() -> dict:
    """Each arm shares BK_3's start and differs only in its window; BK_3 is flat at the peak; all four on
    one order, not BKR's (#468, finding 4, closed here)."""
    from trackC_writeup import c8pop as cp
    from trackC_writeup import c8pop_twin as tw
    bk = _log(arm_root("BK_3"))
    if sorted(bk) != list(range(257, t3.until("BK_3") + 1)) or any(r["lr"] != cp.PEAK for r in bk.values()):
        raise C8pn2Refused("BK_3's log does not cover 257–384 at the peak rate")
    perms, out = {}, {}
    for arm in ("BK_3",) + r3.ARMS3:
        root = arm_root(arm)
        meta, hook = json.loads((root / "meta.json").read_text()), json.loads((root / "hook.json").read_text())
        if list(meta.get("init", [])[:2]) != ["A0", 256] or meta.get("seed_order") != t3.SEED_ORDER3:
            raise C8pn2Refused(f"{arm}: init {meta.get('init')}, seed {meta.get('seed_order')}")
        if meta["perm_sha256"] != hook["perm_sha256"]:
            raise C8pn2Refused(f"{arm}: meta and hook name different orders")
        perms[arm] = meta["perm_sha256"]
        if arm == "BK_3":
            continue
        lg = _log(root)
        d0 = abs(lg[257]["loss"] - bk[257]["loss"])
        if d0 > tw.LOSS0_TOL:
            raise C8pn2Refused(f"{arm}: loss at 257 differs from BK_3's by {d0:.2e}")
        w = t3.RECIPE[arm][3]
        win = {s: lg[s]["lr"] for s in range(w + 1, w + t3.SPAN + 1)}
        off = [s for s in lg if s not in win and lg[s]["lr"] != cp.PEAK]
        if off or len(set(win.values())) != 1 or min(win.values()) <= cp.PEAK:
            raise C8pn2Refused(f"{arm}: lr off the peak outside its window at {off[:5]}, or window "
                               f"{sorted(set(win.values()))}")
        pre = [s for s in range(257, w + 1)]
        res = {"loss257_diff": d0, "window": [w + 1, w + t3.SPAN], "window_lr": win[w + 1]}
        if pre:
            res["max_pre_window_loss_diff"] = max(abs(lg[s]["loss"] - bk[s]["loss"]) for s in pre)
        out[arm] = res
    if len(set(perms.values())) != 1 or BKR_PERM in perms.values():
        raise C8pn2Refused(f"orders {perms}: not one order, or BKR's")
    return {"arms": out, "perm_sha256": perms["BK_3"]}


def losses3() -> dict:
    """(q) on the third order, described only: each arm's loss minus BK_3's over (o′)'s spans."""
    from trackC_writeup import c8pop as cp
    bk = {s: r["loss"] for s, r in _log(arm_root("BK_3")).items()}
    out = {}
    for arm in r3.ARMS3:
        lg = {s: r["loss"] for s, r in _log(arm_root(arm)).items()}
        w = t3.RECIPE[arm][3]
        row = {}
        for lo, hi in cp.Q_SPANS:
            st = [s for s in range(w + lo, w + hi + 1) if s in lg and s in bk]
            if st:
                row[f"+{lo}..+{hi}"] = {"n": len(st), "minus_BK_3": float(np.mean([lg[s] - bk[s] for s in st]))}
        out[arm] = row
    return out


def opp_inputs(items, taus) -> tuple:
    """(o″)'s C, CB, CBR through (o″)'s own checked path (as `c8popp.read`), and its rule on them."""
    from trackC_writeup import c8po as co
    from trackC_writeup import c8po_rules as ro
    from trackC_writeup import c8pop as cp
    from trackC_writeup import c8popp as cq
    from trackC_writeup import c8popp_rules as rq
    pinned = co._pinned(str((OPP_OUT / "reading.json").relative_to(DATA)), OPP_READING_SHA)
    if pinned.get("code") != cq.code_sha() or pinned.get("deps") != cq.deps():
        raise C8pn2Refused("(o″)'s reading was made under other code or producers")
    pr = co.producers()
    cp.bk_ok()
    cq.twins()
    C = {}
    for arm in rq.ARMS_K + rq.ARMS_R:
        root, code, ck, stored = pr["arms"][arm]
        C[arm] = co.counts(root, code, ck, arm, items, taus)
        if any(ro.s_six(C, arm, k).tolist() != list(stored[k]) for k in taus):
            raise C8pn2Refused(f"{arm}: six-state S re-derived differs from the stored S")
    CB = cp.bk_counts(cq.OP_OUT, items, taus)
    CBR = cq.bkr_counts(OPP_OUT, items, taus)
    res = rq.read(C, CB, CBR, taus)
    for n, p in res["pairs"].items():
        if p["cell"] != pinned["pairs"][n]["cell"] or \
                any(p["per_tau"][k]["mean"] != pinned["D"][n][k] for k in taus):
            raise C8pn2Refused(f"(o″)'s {n} re-read differs from its pinned reading")
    if res["R_opp"] != pinned["R_opp"]:
        raise C8pn2Refused("(o″)'s label re-read differs from its pinned reading")
    return C, CB, CBR, pr, res


def read(a) -> int:
    from core import library
    from core.records import write_record
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8po_rules as ro
    from trackC_writeup import c8pop_rules as rp
    from trackC_writeup import c8popp_rules as rq
    out = Path(a.out).resolve()
    k0 = json.loads((out / "ka.json").read_text())
    if k0.get("code") != code_sha() or k0.get("deps") != deps():
        raise C8pn2Refused("ka.json was made under other code or producers")
    items = library.load("val", rn.K, context="C8′ (n2) read")
    taus = list(r3.TAUS)
    tw = twins3()
    C, CB, CBR, pr, opp = opp_inputs(items, taus)
    if library.library_hash("val", rn.K) != pr["library_hash"]:
        raise C8pn2Refused("the library's val prefix is not the one U1c, (n1) and (o″) read")
    C3, CB3 = counts3(out, items, taus)
    res = r3.read(C3, CB3, taus)
    cbr = rq.bk_cols(CBR)
    D = {"K": {k: rp.d_pair(C, CB, "BKM", "BKL", k) for k in taus},
         "R": {k: rp.d_pair(C, cbr, "BKM_R", "BKL_R", k) for k in taus},
         "3": {k: r3.d3(C3, CB3, k) for k in taus}}
    G = {"K": {k: rp.g_age(CB, k) for k in taus}, "R": {k: rp.g_age(cbr, k) for k in taus},
         "3": {k: r3.g3(CB3, k) for k in taus}}
    rec3 = r3.as_recipes(C3)
    S_up = {"BKup": {k: ro.s_six(C, "BKup", k) for k in taus}, "BKR": {k: ro.s_six(C, "BKR", k) for k in taus},
            "BKup_3": {k: ro.s_six(rec3, "BKup", k) for k in taus}}
    body = {"design": "trackC_writeup/design-C8pn2.md", "rules": r3.code_sha(), "code": code_sha(),
            "deps": deps(), "u1c": rn.U1C_SHA, "opp_reading": OPP_READING_SHA, "split": "val", "k": rn.K,
            "library_hash": pr["library_hash"], "gated": taus, "root": str(t3.ROOT), "twins": tw,
            "ka_json_sha": hashlib.sha256((out / "ka.json").read_bytes()).hexdigest()[:12],
            "opp_reread": {"R_opp": opp["R_opp"], "cells": {n: p["cell"] for n, p in opp["pairs"].items()}},
            "D3": {k: v["mean"] for k, v in res["pair"]["M_e3"]["per_tau"].items()},
            "G_3": {k: G["3"][k].tolist() for k in taus}, **res,
            "beside": r3.beside(D, G, S_up, CB3, taus), "q_losses_3": losses3()}
    write_record(out / "reading.json", body, require_each=(("D3",),),
                 require=(("pair", "M_e3", "per_tau"), ("G_3",)),
                 allow_constant={"twins": "identical starts give 0 at 257"})
    print(json.dumps({"pass": res["pass"], "R_n2": res["R_n2"], "R_age_3": res["R_age_3"],
                      "checks": res["checks"]["checks"], "cell": res["pair"]["M_e3"]["cell"], "D3": body["D3"]}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="c8pn2")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("ka", "records", "read"):
        q = sub.add_parser(name)
        q.add_argument("--out", required=True)
        if name == "records":
            q.add_argument("--arms", nargs="+", required=True, choices=("BK_3",) + r3.ARMS3)
    a = ap.parse_args(argv)
    return {"ka": ka, "records": records, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
