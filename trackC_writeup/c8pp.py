"""
trackC_writeup/c8pp.py — C8′ (p)'s records and read (`design-C8pp.md`, rules `c8pp_rules.py`).

Records come from (n2)'s producer unchanged (``c8pn2._record``: each record carries ``c8pn2``'s code
hash and producers), so they are checked against (n2)'s ``ka.json`` and are comparable with BK_3's,
BKM_3's and BKup_3's records by construction. The read re-derives (n2)'s pinned reading from (n2)'s
records before it reads anything new.

    python -m trackC_writeup.c8pp records --out <dir> --arms BKd146_3     # ≈ 8 GPU-min an arm
    python -m trackC_writeup.c8pp read --out <dir>                         # CPU seconds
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
from trackC_writeup import c8pn2 as n2
from trackC_writeup import c8pp_rules as rpp
from trackC_writeup import c8pp_train as tp

DATA = n2.DATA
N2_OUT = DATA / "trackC/c8p/2026-12-06-n2"
N2_READING_SHA = "e9296bdfe37b"


class C8ppRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8pp.py", "trackC_writeup/c8pp_rules.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


def arm_root(arm: str) -> Path:
    return (tp.ROOT if arm in tp.ARMS else n2.t3.ROOT) / arm


def states(arm: str):
    return tp.EARLY6


def _ka_ok() -> dict:
    k0 = json.loads((N2_OUT / "ka.json").read_text())
    if k0.get("code") != n2.code_sha() or k0.get("deps") != n2.deps():
        raise C8ppRefused("(n2)'s ka.json was made under other code or producers than the records' producer")
    return k0


def _check_rec(r: dict, arm: str, s: int, item_sha: str, f: Path) -> None:
    if r.get("code") != n2.code_sha() or r.get("deps") != n2.deps() or r.get("arm") != arm or r.get("step") != s \
            or Path(r.get("source", "")).resolve() != (arm_root(arm) / "ckpt" / f"step{s}").resolve() \
            or r.get("item_sha") != item_sha:
        raise C8ppRefused(f"{f}: made under other code or producers, from another checkpoint or item")


def records(a) -> int:
    from core import library
    from trackC_writeup import c8pm as cm
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8po as co
    out = Path(a.out).resolve()
    _ka_ok()
    u1c = co._pinned(rn.U1C, rn.U1C_SHA)
    if library.library_hash("val", rn.K) != u1c["inputs"]["library_hash"]:
        raise C8ppRefused("the library's val prefix is not the one U1c read")
    for arm in a.arms:
        for s in states(arm):
            tg.check_readable(arm_root(arm), s)
    items = n2._items()
    torch, device, tok, cr = cm._setup()
    first = True
    for arm in a.arms:
        for s in states(arm):
            for it in items:
                f = n2.rec_path(out, arm, s, it.key)
                if f.exists():
                    _check_rec(json.loads(f.read_text()), arm, s, it.sha256, f)
            todo = [it for it in items if not n2.rec_path(out, arm, s, it.key).exists()]
            if not todo:
                continue
            ck = arm_root(arm) / "ckpt" / f"step{s}"
            model = cr.load_local(ck, device)
            n_states = model.config.num_hidden_layers + 1
            for it in todo:
                rec = n2._record(model, tok, device, it, arm, s, ck, n_states)
                f = n2.rec_path(out, arm, s, it.key)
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


def counts_new(out: Path, items, taus) -> dict:
    """Per-state outside counts (items, 6) of the two dose arms, from this unit's records."""
    from core.metrics import energy_violation_severity
    from trackC_writeup import c8pk_rules as pk
    res = {}
    for arm in tp.ARMS:
        st = states(arm)
        for s in st:
            tg.check_readable(arm_root(arm), s)
        c = {k: np.zeros((len(items), len(st)), int) for k in taus}
        for j, it in enumerate(items):
            for i, s in enumerate(st):
                f = n2.rec_path(out, arm, s, it.key)
                r = json.loads(f.read_text())
                _check_rec(r, arm, s, it.sha256, f)
                for k in taus:
                    vio = np.zeros((1, len(r["e1c"]) - 1), int)
                    for layer in energy_violation_severity(list(r["e1c"]), rel_tol=float(k))["violation_layers"]:
                        vio[0, layer - 1] = 1
                    c[k][j, i] = int(pk.outside_count(vio)[0])
        res[arm] = c
    return res


def twins() -> dict:
    """Each dose arm shares BK_3's start and order, and runs at factor × peak over 257–272 only."""
    from trackC_writeup import c8pop as cp
    from trackC_writeup import c8pop_twin as tw
    bk = n2._log(arm_root("BK_3"))
    bk_perm = json.loads((arm_root("BK_3") / "meta.json").read_text())["perm_sha256"]
    out = {}
    for arm in tp.ARMS:
        root = arm_root(arm)
        meta, hook = json.loads((root / "meta.json").read_text()), json.loads((root / "hook.json").read_text())
        if list(meta.get("init", [])[:2]) != ["A0", 256] or meta.get("seed_order") != tp.SEED_ORDER3 \
                or meta["perm_sha256"] != hook["perm_sha256"] or meta["perm_sha256"] != bk_perm:
            raise C8ppRefused(f"{arm}: init {meta.get('init')}, seed {meta.get('seed_order')}, order "
                              f"{meta['perm_sha256']} (BK_3's {bk_perm})")
        lg = n2._log(root)
        if sorted(lg) != list(range(257, tp.until(arm) + 1)):
            raise C8ppRefused(f"{arm}: log does not cover 257–{tp.until(arm)}")
        d0 = abs(lg[257]["loss"] - bk[257]["loss"])
        if d0 > tw.LOSS0_TOL:
            raise C8ppRefused(f"{arm}: loss at 257 differs from BK_3's by {d0:.2e}")
        want = {s: (tp.FACTOR[arm] if s <= 256 + tp.SPAN else 1.0) * cp.PEAK for s in lg}
        bad = [s for s in lg if not np.isclose(lg[s]["lr"], want[s], rtol=1e-9, atol=0)]
        if bad:
            raise C8ppRefused(f"{arm}: lr not factor × peak over 257–272 and the peak after, at {bad[:5]}")
        out[arm] = {"loss257_diff": d0, "window_lr": lg[257]["lr"], "perm_sha256": meta["perm_sha256"]}
    return out


def n2_reread(items, taus) -> tuple:
    """(n2)'s C3, CB3 through its own checked path, and its rule on them, against its pinned reading."""
    from trackC_writeup import c8po as co
    pinned = co._pinned(str((N2_OUT / "reading.json").relative_to(DATA)), N2_READING_SHA)
    if pinned.get("code") != n2.code_sha() or pinned.get("deps") != n2.deps():
        raise C8ppRefused("(n2)'s reading was made under other code or producers")
    C3, CB3 = n2.counts3(N2_OUT, items, taus)
    res = n2.r3.read(C3, CB3, taus)
    D3 = {k: v["mean"] for k, v in res["pair"]["M_e3"]["per_tau"].items()}
    ok = D3 == pinned["D3"] and res["R_n2"] == pinned["R_n2"] and res["pass"] == pinned["pass"]
    return C3, CB3, ok, {"D3": D3, "R_n2": res["R_n2"]}


def _loss_excess() -> dict:
    """(q) on the dose ladder, described only: each arm's logged loss minus BK_3's over (o′)'s spans."""
    from trackC_writeup import c8pop as cp
    bk = {s: r["loss"] for s, r in n2._log(arm_root("BK_3")).items()}
    out = {}
    for arm in rpp.ARMS:
        lg = {s: r["loss"] for s, r in n2._log(arm_root(arm)).items()}
        row = {}
        for lo, hi in cp.Q_SPANS:
            st = [s for s in range(256 + lo, 256 + hi + 1) if s in lg and s in bk]
            if st:
                row[f"+{lo}..+{hi}"] = {"n": len(st), "minus_BK_3": float(np.mean([lg[s] - bk[s] for s in st]))}
        out[arm] = row
    return out


def read(a) -> int:
    from core import library
    from core.records import write_record
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8pop_rules as rp
    from trackC_writeup import c8popp_rules as rq
    out = Path(a.out).resolve()
    _ka_ok()
    items = library.load("val", rn.K, context="C8′ (p) read")
    taus = list(rpp.TAUS)
    tw = twins()
    C3, CB3, n2_ok, n2_re = n2_reread(items, taus)
    cb = rq.bk_cols(CB3)
    Cn = counts_new(out, items, taus)
    counts = {"BKM_3": C3["BKM_3"], "BKup_3": C3["BKup_3"], **Cn}
    # every early arm is read at the same six states as the BKM recipe, so (o′)'s excess reads it as "BKM"
    E = {arm: {k: rp.excess({"BKM": c}, cb, "BKM", k) for k in taus} for arm, c in counts.items()}
    res = rpp.read(E, n2_ok, taus)
    body = {"design": "trackC_writeup/design-C8pp.md", "rules": rpp.code_sha(), "code": code_sha(),
            "producer": {"c8pn2": n2.code_sha(), "deps": n2.deps()}, "n2_reading": N2_READING_SHA,
            "n2_reread": n2_re, "split": "val", "k": rn.K, "library_hash": library.library_hash("val", rn.K),
            "gated": taus, "root": str(tp.ROOT), "twins": tw,
            "S": {arm: {k: rpp.s_of(E, arm, k).tolist() for k in taus} for arm in rpp.ARMS},
            **res, "q_losses": _loss_excess()}
    write_record(out / "reading.json", body, require=(("steps",), ("S",)),
                 allow_constant={"twins": "identical starts give 0 at 257"})
    print(json.dumps({"pass": res["pass"], "R_onset": res["R_onset"], "R_top": res["R_top"],
                      "checks": res["checks"]["checks"],
                      "steps": {n: [s["cell"], round(s["mean_at_bar"], 3), s["class"]] for n, s in res["steps"].items()}}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="c8pp")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("records", "read"):
        q = sub.add_parser(name)
        q.add_argument("--out", required=True)
        if name == "records":
            q.add_argument("--arms", nargs="+", required=True, choices=tp.ARMS)
    a = ap.parse_args(argv)
    return {"records": records, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
