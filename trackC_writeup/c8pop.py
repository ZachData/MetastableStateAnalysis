"""
trackC_writeup/c8pop.py — C8′ (o′): B_K, the arms' no-overshoot twin, on library ``val``, and (q), the
arms' logged losses (`design-C8pop.md`; rules and labels in `c8pop_rules.py`).

    export METS_DATA=/run/media/system/WDS_500/Mets/data
    python -m trackC_writeup.c8pop ka --out "$METS_DATA/trackC/c8p/<date>-op"        # GPU, ≈ 1 min
    python -m trackC_writeup.c8pop records --out …                                   # GPU, ≈ 20 min
    python -m trackC_writeup.c8pop read --out …                                      # CPU, seconds

**Known answers first, refusing.** ``ka``: this file's forward path and record (`c8pm.states_text` +
`c2_dose.record`, as (n1)) on BKL's six states for the first ``KA_N`` `val` items must reproduce
(m) U1c's records, every e1c to `c8pm.KA_RTOL` and the ids exactly; ``records`` refuses without it
under today's code. ``read`` takes the arms' per-state counts through C8′ (o)'s reader
(`c8po.producers`, `c8po.counts`: each record's arm, step, source, item and producing code checked,
each arm's six-state S re-derived and compared with the stored S) and B_K's from this file's records.

**B_K's provenance** (``bk_ok``, refusing): `meta.json` names init A0 at 256 and the peak rate flat;
the log reaches 384 with lr at peak on every update after 256; every state in ``BK_STATES`` is saved.
`test` is never opened.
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
from trackC_writeup import c8pop_rules as rp

DATA = Path(os.environ.get("METS_DATA", "/run/media/system/WDS_500/Mets/data"))
#: B_K (`c4pdf_bk.py`, STATE Blocked 174 (a)): A0's 256, flat at the peak rate to 384, no window
BK_ROOT = Path("/run/media/system/HDD_1TB/mets_data/c4pdf/BK")
PEAK = 1e-3
KA_N = 8
DEPS = ("trackC_writeup/c2_dose.py", "core/metrics.py", "trackC_writeup/c8pk_rules.py",
        "trackC_writeup/c8pm.py", "trackC_writeup/c8po.py", "trackC_writeup/c8po_rules.py",
        "trackC_writeup/c8pm_rules.py")


class C8popRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8pop.py", "trackC_writeup/c8pop_rules.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


def deps() -> dict:
    from trackC_writeup import c8pm as cm
    return {f: cm.file_sha(f) for f in DEPS}


def rec_path(out: Path, arm: str, s: int, key: str) -> Path:
    return out / "records" / arm / f"step{s}_{key}.json"


def _log(root: Path) -> list:
    return [json.loads(x) for x in (root / "train_log.jsonl").read_text().splitlines() if x.strip()]


def bk_ok(root: Path = BK_ROOT) -> dict:
    meta = json.loads((root / "meta.json").read_text())
    if meta.get("rate") != "peak flat" or list(meta.get("init", [])[:2]) != ["A0", 256]:
        raise C8popRefused(f"{root}: meta names rate {meta.get('rate')!r}, init {meta.get('init')}, "
                           "not A0's 256 at the peak rate flat")
    steps = {r["step"]: r for r in _log(root) if "step" in r}
    if max(steps, default=0) < max(rp.BK_STATES):
        raise C8popRefused(f"{root}: the log stops at {max(steps, default=0)}")
    off = [s for s in range(257, max(rp.BK_STATES) + 1) if s not in steps or steps[s]["lr"] != PEAK]
    if off:
        raise C8popRefused(f"{root}: lr not {PEAK} (or no log line) at steps {off[:5]}…")
    gone = [s for s in rp.BK_STATES if not (root / "ckpt" / f"step{s}").is_dir()]
    if gone:
        raise C8popRefused(f"{root}: no checkpoint at {gone}")
    return {"rate": meta["rate"], "init": meta["init"], "code": meta.get("code")}


def _items():
    from core import library
    from trackC_writeup import c8pn_rules as rn
    return library.load("val", rn.K, context="C8′ (o′) B_K on val")


def _record(model, tok, device, it, arm: str, s: int, src: Path, n_states: int) -> dict:
    from trackC_writeup import c2_dose as cd
    from trackC_writeup import c8pm as cm
    hs, ids = cm.states_text(model, tok, it.text, device)
    rec = cd.record(hs, ids, it.key, n_states)
    rec.update(arm=arm, step=s, source=str(src), item_sha=it.sha256, code=code_sha(), deps=deps())
    return rec


def _write_raw(f: Path, rec: dict) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec) + "\n")  # json-writer: one forward pass's raw record, read back by read
    os.replace(tmp, f)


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
                raise C8popRefused(f"known answer: BKL {s} {it.key}: ids {mine['ids_sha']} vs "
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
    if r.get("code") != code_sha() or r.get("deps") != deps() or r.get("arm") != "BK" or r.get("step") != s \
            or Path(r.get("source", "")).resolve() != (BK_ROOT / "ckpt" / f"step{s}").resolve() \
            or r.get("item_sha") != item_sha:
        raise C8popRefused(f"{f}: made under other code or producers, from another checkpoint or item")


def records(a) -> int:
    from core import library
    from trackC_writeup import c8pm as cm
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8po as co
    out = Path(a.out).resolve()
    k0 = json.loads((out / "ka.json").read_text()) if (out / "ka.json").exists() else {}
    if k0.get("code") != code_sha() or k0.get("deps") != deps():
        raise C8popRefused("no known answer under this code and these producers: run `ka` first")
    bk_ok()
    u1c = co._pinned(rn.U1C, rn.U1C_SHA)
    if library.library_hash("val", rn.K) != u1c["inputs"]["library_hash"]:
        raise C8popRefused("the library's val prefix is not the one U1c read")
    items = _items()
    torch, device, tok, cr = cm._setup()
    first = True
    for s in rp.BK_STATES:
        for it in items:
            f = rec_path(out, "BK", s, it.key)
            if f.exists():
                _check_rec(json.loads(f.read_text()), s, it.sha256, f)
        todo = [it for it in items if not rec_path(out, "BK", s, it.key).exists()]
        if not todo:
            continue
        ck = BK_ROOT / "ckpt" / f"step{s}"
        model = cr.load_local(ck, device)
        n_states = model.config.num_hidden_layers + 1
        for it in todo:
            rec = _record(model, tok, device, it, "BK", s, ck, n_states)
            _write_raw(rec_path(out, "BK", s, it.key), rec)
            if first:
                print(f"first record populated: BK {s} {it.key} n {rec['n']} e1c[0] {rec['e1c'][0]:.6f}",
                      flush=True)
                first = False
        del model
        torch.cuda.empty_cache()
    return 0


def bk_counts(out: Path, items, taus) -> dict:
    """CB[τ]: (items, len(BK_STATES)) per-state outside counts, as `c8po.counts`."""
    from core.metrics import energy_violation_severity
    from trackC_writeup import c8pk_rules as pk
    CB = {k: np.zeros((len(items), len(rp.BK_STATES)), int) for k in taus}
    for j, it in enumerate(items):
        for i, s in enumerate(rp.BK_STATES):
            f = rec_path(out, "BK", s, it.key)
            r = json.loads(f.read_text())
            _check_rec(r, s, it.sha256, f)
            for k in taus:
                vio = np.zeros((1, len(r["e1c"]) - 1), int)
                for layer in energy_violation_severity(list(r["e1c"]), rel_tol=float(k))["violation_layers"]:
                    vio[0, layer - 1] = 1
                CB[k][j, i] = int(pk.outside_count(vio)[0])
    return CB


#: (q): each arm's window start (the update before its first c × peak step) and its log's root
WINDOW = {"BKup": 256, "BKD": 256, "BKM": 256, "BKX": 256, "BKL": 288,
          "BKR": 256, "BKM_R": 256, "BKX_R": 256, "BKL_R": 288}
Q_SPANS = ((1, 16), (17, 32), (33, 64), (65, 96), (97, 128))


def losses() -> dict:
    """(q), described only: per arm, the mean logged loss over spans after its window's start, and on
    B_K↑'s order the same minus B_K's at the same updates (the twin differences out the step)."""
    from trackC_writeup import c8pm as cm
    from trackC_writeup import c8pn as cn
    roots = {**{a: cm.CKPT[a] for a in ("BKup", "BKD", "BKM", "BKX", "BKL", "BKR")},
             **{a: cn.CKPT[a] for a in ("BKM_R", "BKX_R", "BKL_R")}}
    bk = {r["step"]: r["loss"] for r in _log(BK_ROOT) if "step" in r}
    out = {}
    for arm, root in roots.items():
        lg = {r["step"]: r["loss"] for r in _log(root) if "step" in r}
        w = WINDOW[arm]
        row = {"root": str(root), "window": [w + 1, w + 16], "spans": {}}
        for lo, hi in Q_SPANS:
            st = [s for s in range(w + lo, w + hi + 1) if s in lg]
            if not st:
                continue
            ent = {"steps": [st[0], st[-1]], "n": len(st), "loss": float(np.mean([lg[s] for s in st]))}
            if arm in rp.ARMS and all(s in bk for s in st):
                ent["minus_BK"] = float(np.mean([lg[s] - bk[s] for s in st]))
            row["spans"][f"+{lo}..+{hi}"] = ent
        peak = max((s for s in lg if w < s <= w + 32), key=lambda s: lg[s])
        row["peak"] = {"step": peak, "loss": lg[peak]}
        out[arm] = row
    return out


def read(a) -> int:
    from core import library
    from core.records import write_record
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8po as co
    from trackC_writeup import c8po_rules as ro
    out = Path(a.out).resolve()
    pr = co.producers()
    if library.library_hash("val", rn.K) != pr["library_hash"]:
        raise C8popRefused("the library's val prefix is not the one U1c and (n1) read")
    if tuple(pr["gated"]) != rp.TAUS:
        raise C8popRefused(f"U1c's gated τ {pr['gated']}, not the rule's {rp.TAUS}")
    bk = bk_ok()
    items = library.load("val", rn.K, context="C8′ (o′) read")
    taus = list(rp.TAUS)
    C, kas = {}, {}
    for arm in rp.ARMS:
        root, code, ck, stored = pr["arms"][arm]
        C[arm] = co.counts(root, code, ck, arm, items, taus)
        if any(ro.s_six(C, arm, k).tolist() != list(stored[k]) for k in taus):
            raise C8popRefused(f"{arm}: six-state S re-derived from its records differs from the stored S")
        kas[arm] = "six-state S equal at every τ"
    CB = bk_counts(out, items, taus)
    res = rp.read(C, CB, taus)
    body = {"design": "trackC_writeup/design-C8pop.md", "rules": rp.code_sha(), "code": code_sha(),
            "deps": deps(), "u1c": rn.U1C_SHA, "n1": co.N1_SHA, "split": "val", "k": rn.K,
            "library_hash": pr["library_hash"], "gated": taus, "bk": {**bk, "root": str(BK_ROOT)},
            "known_answer": kas, "ka_json_sha": hashlib.sha256((out / "ka.json").read_bytes()).hexdigest()[:12],
            "D": {n: {k: rp.d_pair(C, CB, x, y, k).tolist() for k in taus} for n, (x, y) in rp.PAIRS.items()},
            "G": {k: rp.g_age(CB, k).tolist() for k in taus}, **res, "q_losses": losses()}
    write_record(out / "reading.json", body, require_each=(("D",),),
                 require=(("pairs", "M_e", "per_tau"), ("pairs", "X_e", "per_tau"), ("G",)))
    print(json.dumps({"pass": res["pass"], "checks": res["checks"], "R_op": res["R_op"], "R_age": res["R_age"],
                      "cells": {n: v["cell"] for n, v in res["pairs"].items()}, "age": res["age"]["cell"]}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="c8pop")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("ka", "records", "read"):
        sub.add_parser(name).add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"ka": ka, "records": records, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
