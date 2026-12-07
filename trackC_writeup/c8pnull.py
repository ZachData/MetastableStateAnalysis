"""
trackC_writeup/c8pnull.py — C8′ (p‴)'s records and read (`design-C8pnull.md`, rules `c8pnull_rules.py`).

BK_3b is BK_3 re-run by ``c8pn2_train`` unchanged into ``ROOT/BK_3`` (its directory keeps the module's
arm name; its records are labelled BK_3b). Records come from (n2)'s producer unchanged
(``c8pn2._record``), at BK_3's nine states, so they compare with BK_3's records by construction. The
read first re-derives (p″)'s pinned reading through (p″)'s own functions (which re-derive (n2) and
(p)), and refuses if the re-run is not BK_3's recipe.

    python -m trackC_writeup.c8pnull records --out <dir>     # ≈ 15 GPU-min
    python -m trackC_writeup.c8pnull read --out <dir>        # CPU seconds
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
from trackC_writeup import c8pnull_rules as rz
from trackC_writeup import c8pp as pp
from trackC_writeup import c8pppp as q4

DATA = n2.DATA
ROOT = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p/pnull")
ARM = "BK_3b"
PP_OUT = DATA / "trackC/c8p/2026-12-07-pp"
PP_READING_SHA = "b68cf78802c0"
#: the fields of BK_3's meta.json the re-run must share (all but "design", which the module writes)
SAME = ("code", "recipe_of", "factor", "window", "rate", "seed_order", "perm_sha256", "n_micro", "compile",
        "attn", "amp", "tf32", "device", "torch", "transformers", "init", "data", "until", "saves")


class C8pnullRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8pnull.py", "trackC_writeup/c8pnull_rules.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


def b_root() -> Path:
    return ROOT / "BK_3"


def t_root() -> Path:
    return n2.t3.ROOT / "BK_3"


def rerun_check() -> dict:
    """Refuses unless BK_3b is BK_3's recipe: meta.json's fields, the lr, the loss at 257, done, no refusal."""
    from trackC_writeup import c8pop as cp
    from trackC_writeup import c8pop_twin as tw
    b, t = b_root(), t_root()
    if tg.refusal(b) is not None:
        raise C8pnullRefused(f"{b} was refused by its guard: {tg.refusal(b)}")
    for s in rz.STATES:
        tg.check_readable(b, s)
    mb, mt = (json.loads((r / "meta.json").read_text()) for r in (b, t))
    diff = [f for f in SAME if mb.get(f) != mt.get(f)]
    if diff:
        raise C8pnullRefused(f"BK_3b's meta.json differs from BK_3's at {diff}")
    lb, lt = n2._log(b), n2._log(t)
    if sorted(lb) != list(range(257, 385)) or sorted(lt) != list(range(257, 385)):
        raise C8pnullRefused("a log does not cover 257–384")
    bad = [s for s in lb if not np.isclose(lb[s]["lr"], cp.PEAK, rtol=1e-9, atol=0)]
    if bad:
        raise C8pnullRefused(f"BK_3b's lr is not the peak at {bad[:5]}")
    d0 = abs(lb[257]["loss"] - lt[257]["loss"])
    if d0 > tw.LOSS0_TOL:
        raise C8pnullRefused(f"BK_3b's loss at 257 differs from BK_3's by {d0:.2e}")
    dl = {s: abs(lb[s]["loss"] - lt[s]["loss"]) for s in lb}
    first = next((s for s in sorted(dl) if dl[s] > 1e-6), None)
    return {"loss257_diff": d0, "max_abs_loss_diff": max(dl.values()),
            "at": max(dl, key=dl.get), "first_over_1e-6": first,
            "mean_abs_loss_diff_by_span": {f"{lo}-{hi}": float(np.mean([dl[s] for s in range(lo, hi + 1)]))
                                           for lo, hi in ((257, 288), (289, 320), (321, 352), (353, 384))},
            "perm_sha256": mb["perm_sha256"], "code": mb["code"]}


def _check_rec(r: dict, s: int, item_sha: str, f: Path) -> None:
    if r.get("code") != n2.code_sha() or r.get("deps") != n2.deps() or r.get("arm") != ARM or r.get("step") != s \
            or Path(r.get("source", "")).resolve() != (b_root() / "ckpt" / f"step{s}").resolve() \
            or r.get("item_sha") != item_sha:
        raise C8pnullRefused(f"{f}: made under other code or producers, from another checkpoint or item")


def records(a) -> int:
    from core import library
    from trackC_writeup import c8pm as cm
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8po as co
    out = Path(a.out).resolve()
    pp._ka_ok()
    u1c = co._pinned(rn.U1C, rn.U1C_SHA)
    if library.library_hash("val", rn.K) != u1c["inputs"]["library_hash"]:
        raise C8pnullRefused("the library's val prefix is not the one U1c read")
    rerun_check()
    items = n2._items()
    torch, device, tok, cr = cm._setup()
    first = True
    for s in rz.STATES:
        for it in items:
            f = n2.rec_path(out, ARM, s, it.key)
            if f.exists():
                _check_rec(json.loads(f.read_text()), s, it.sha256, f)
        todo = [it for it in items if not n2.rec_path(out, ARM, s, it.key).exists()]
        if not todo:
            continue
        ck = b_root() / "ckpt" / f"step{s}"
        model = cr.load_local(ck, device)
        n_states = model.config.num_hidden_layers + 1
        for it in todo:
            rec = n2._record(model, tok, device, it, ARM, s, ck, n_states)
            f = n2.rec_path(out, ARM, s, it.key)
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec) + "\n")  # json-writer: one forward pass's raw record, read back by read
            os.replace(tmp, f)
            if first:
                print(f"first record populated: {ARM} {s} {it.key} n {rec['n']} e1c[0] {rec['e1c'][0]:.6f}",
                      flush=True)
                first = False
        del model
        torch.cuda.empty_cache()
    return 0


def counts_b(out: Path, items, taus) -> dict:
    """BK_3b's outside counts per τ, (items, 9) in ``rz.STATES`` order, from this unit's records."""
    from core.metrics import energy_violation_severity
    from trackC_writeup import c8pk_rules as pk
    for s in rz.STATES:
        tg.check_readable(b_root(), s)
    c = {k: np.zeros((len(items), len(rz.STATES)), int) for k in taus}
    for j, it in enumerate(items):
        for i, s in enumerate(rz.STATES):
            f = n2.rec_path(out, ARM, s, it.key)
            r = json.loads(f.read_text())
            _check_rec(r, s, it.sha256, f)
            for k in taus:
                vio = np.zeros((1, len(r["e1c"]) - 1), int)
                for layer in energy_violation_severity(list(r["e1c"]), rel_tol=float(k))["violation_layers"]:
                    vio[0, layer - 1] = 1
                c[k][j, i] = int(pk.outside_count(vio)[0])
    return c


def pp_reread(items, taus) -> tuple:
    """(p″)'s S through (p″)'s own path, against its pinned reading; also BK_3's nine-state counts."""
    from trackC_writeup import c8po as co
    from trackC_writeup import c8pop_rules as rp
    from trackC_writeup import c8popp_rules as rq
    from trackC_writeup import c8pppp_rules as rq4
    pinned = co._pinned(str((PP_OUT / "reading.json").relative_to(DATA)), PP_READING_SHA)
    C3, CB3, n2_ok, _ = pp.n2_reread(items, taus)
    cb = rq.bk_cols(CB3)
    Cp = pp.counts_new(q4.P_OUT, items, taus)
    Cn = q4.counts_new(PP_OUT, rq4.NEW, items, taus)
    E = {"BKL_3": {k: rp.excess({"BKL": C3["BKL_3"]}, cb, "BKL", k) for k in taus},
         rq4.EARLY_MATCH: {k: rp.excess({"BKM": Cp[rq4.EARLY_MATCH]}, cb, "BKM", k) for k in taus},
         **{arm: {k: rp.excess({"BKL": c}, cb, "BKL", k) for k in taus} for arm, c in Cn.items()}}
    p_ok, _ = q4.p_reread(items, taus, E[rq4.EARLY_MATCH])
    S = {arm: {k: rq4.s_of(E, arm, k).tolist() for k in taus} for arm in E}
    same = S == pinned["S"]
    return S, CB3, bool(n2_ok and p_ok and same), {"n2": bool(n2_ok), "p": bool(p_ok), "pp_S": bool(same)}


def read(a) -> int:
    from core import library
    from core.records import write_record
    from trackC_writeup import c8po as co
    from trackC_writeup import c8pn_rules as rn
    out = Path(a.out).resolve()
    pp._ka_ok()
    items = library.load("val", rn.K, context="C8′ (p‴) read")
    taus = list(rz.TAUS)
    rerun = rerun_check()
    S, CB3, pp_ok, pp_re = pp_reread(items, taus)
    Cb = counts_b(out, items, taus)
    p_pinned = co._pinned(str((q4.P_OUT / "reading.json").relative_to(DATA)), q4.P_READING_SHA)
    res = rz.read(S, Cb, CB3, pp_ok, True, taus, S_early=p_pinned["S"])
    body = {"design": "trackC_writeup/design-C8pnull.md", "rules": rz.code_sha(), "code": code_sha(),
            "producer": {"c8pn2": n2.code_sha(), "deps": n2.deps()}, "pp_reading": PP_READING_SHA,
            "pp_reread": pp_re, "p_reading": q4.P_READING_SHA, "split": "val", "k": rn.K,
            "library_hash": library.library_hash("val", rn.K), "gated": taus, "root": str(b_root()),
            "rerun": rerun, "S": S,
            "N_L": {k: rz.null_sum(Cb, CB3, k, rz.LATE_STEPS).tolist() for k in taus}, **res}
    write_record(out / "reading.json", body, require=(("S",), ("N_L",)),
                 allow_constant={"rerun": "identical starts give 0 at 257",
                                 "N_L": "an identical re-run gives 0 at every item (R_ppp's IDENT row; CodeRabbit on #471)"})
    print(json.dumps({"pass": res["pass"], "R_ppp": res["R_ppp"], "R_bar": res["R_bar"], "b_L": res["b_L"],
                      "identical": res["identical"], "checks": res["checks"]["checks"],
                      "known": res["checks"]["known"],
                      "presence": {arm: [p["cell"], round(p["mean_at_bar"], 3), p["class"]]
                                   for arm, p in res["presence"].items()}}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="c8pnull")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("records", "read"):
        q = sub.add_parser(name)
        q.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"records": records, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
