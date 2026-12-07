"""
trackC_writeup/c8parm.py — C8′ (p⁗)'s records and read (`design-C8parm.md`, rules `c8parm_rules.py`).

BKLd170_3b is BKLd170_3 re-run by ``c8pppp_train`` unchanged into ``ROOT/BKLd170_3`` (its directory
keeps the module's arm name; its records are labelled BKLd170_3b). Records from (n2)'s producer
unchanged at BKL_3's six late states. The read first re-derives (p‴)'s pinned reading through (p‴)'s
own functions (which re-derive (n2), (p), (p″)), and refuses if the re-run is not the arm's recipe.

    python -m trackC_writeup.c8parm records --out <dir>     # ≈ 6 GPU-min
    python -m trackC_writeup.c8parm read --out <dir>        # CPU seconds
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
from trackC_writeup import c8parm_rules as ra
from trackC_writeup import c8pn2 as n2
from trackC_writeup import c8pnull as z
from trackC_writeup import c8pnull_rules as rz
from trackC_writeup import c8pppp as q4
from trackC_writeup import c8pppp_train as tq

DATA = n2.DATA
ROOT = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p/parm")
PNULL_OUT = DATA / "trackC/c8p/2026-12-07-pnull"
PNULL_READING_SHA = "3492af02098a"


class C8parmRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8parm.py", "trackC_writeup/c8parm_rules.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


def b_root() -> Path:
    return ROOT / ra.ARM


def a_root() -> Path:
    return tq.ROOT / ra.ARM


def states():
    return q4.states(ra.ARM)


def refused() -> bool:
    return tg.refusal(b_root()) is not None


def rerun_check() -> dict:
    """Refuses unless BKLd170_3b is BKLd170_3's recipe (a refused run passes here and is read as refused)."""
    from trackC_writeup import c8pop as cp
    from trackC_writeup import c8pop_twin as tw
    b, a = b_root(), a_root()
    mb, ma = (json.loads((r / "meta.json").read_text()) for r in (b, a))
    diff = sorted(f for f in set(mb) | set(ma) if mb.get(f) != ma.get(f))
    if diff:
        raise C8parmRefused(f"the re-run's meta.json differs from the arm's at {diff}")
    lb, la = n2._log(b), n2._log(a)
    last = tq.until(ra.ARM) if not refused() else max(lb, default=256)
    if sorted(lb) != list(range(257, last + 1)):
        raise C8parmRefused(f"the re-run's log does not cover 257–{last}")
    bad = [s for s in lb if not np.isclose(lb[s]["lr"], tq.rate(ra.ARM, s) * cp.PEAK, rtol=1e-9, atol=0)]
    if bad:
        raise C8parmRefused(f"the re-run's lr is not factor × peak over 289–304 and the peak elsewhere at {bad[:5]}")
    d0 = abs(lb[257]["loss"] - la[257]["loss"]) if 257 in lb else None
    if d0 is not None and d0 > tw.LOSS0_TOL:
        raise C8parmRefused(f"the re-run's loss at 257 differs from the arm's by {d0:.2e}")
    if not refused():
        for s in states():
            tg.check_readable(b, s)
    bk = n2._log(z.t_root())

    def gap(x, y, lo, hi):
        st = [s for s in range(lo, hi + 1) if s in x and s in y]
        return float(np.mean([abs(x[s]["loss"] - y[s]["loss"]) for s in st])) if st else None
    spans = ((257, 288), (289, 304), (305, 320), (321, 352), (353, 384))
    return {"loss257_diff": d0, "refused": refused(), "last_logged": last,
            "mean_abs_loss_gap": {f"{lo}-{hi}": {"rerun_vs_arm": gap(lb, la, lo, hi),
                                                  "rerun_vs_twin": gap(lb, bk, lo, hi),
                                                  "arm_vs_twin": gap(la, bk, lo, hi)} for lo, hi in spans}}


def _check_rec(r: dict, s: int, item_sha: str, f: Path) -> None:
    if r.get("code") != n2.code_sha() or r.get("deps") != n2.deps() or r.get("arm") != ra.RERUN \
            or r.get("step") != s or r.get("item_sha") != item_sha \
            or Path(r.get("source", "")).resolve() != (b_root() / "ckpt" / f"step{s}").resolve():
        raise C8parmRefused(f"{f}: made under other code or producers, from another checkpoint or item")


def records(a) -> int:
    from core import library
    from trackC_writeup import c8pm as cm
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8po as co
    from trackC_writeup import c8pp as pp
    out = Path(a.out).resolve()
    pp._ka_ok()
    u1c = co._pinned(rn.U1C, rn.U1C_SHA)
    if library.library_hash("val", rn.K) != u1c["inputs"]["library_hash"]:
        raise C8parmRefused("the library's val prefix is not the one U1c read")
    if refused():
        raise C8parmRefused("the re-run was refused by its guard: it has no records (read as refused)")
    rerun_check()
    items = n2._items()
    torch, device, tok, cr = cm._setup()
    first = True
    for s in states():
        for it in items:
            f = n2.rec_path(out, ra.RERUN, s, it.key)
            if f.exists():
                _check_rec(json.loads(f.read_text()), s, it.sha256, f)
        todo = [it for it in items if not n2.rec_path(out, ra.RERUN, s, it.key).exists()]
        if not todo:
            continue
        ck = b_root() / "ckpt" / f"step{s}"
        model = cr.load_local(ck, device)
        n_states = model.config.num_hidden_layers + 1
        for it in todo:
            rec = n2._record(model, tok, device, it, ra.RERUN, s, ck, n_states)
            f = n2.rec_path(out, ra.RERUN, s, it.key)
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec) + "\n")  # json-writer: one forward pass's raw record, read back by read
            os.replace(tmp, f)
            if first:
                print(f"first record populated: {ra.RERUN} {s} {it.key} n {rec['n']} e1c[0] {rec['e1c'][0]:.6f}",
                      flush=True)
                first = False
        del model
        torch.cuda.empty_cache()
    return 0


def counts_b(out: Path, items, taus) -> dict:
    """The re-run's outside counts per τ, (items, 6) in ``states()`` order."""
    from core.metrics import energy_violation_severity
    from trackC_writeup import c8pk_rules as pk
    st = states()
    c = {k: np.zeros((len(items), len(st)), int) for k in taus}
    for j, it in enumerate(items):
        for i, s in enumerate(st):
            f = n2.rec_path(out, ra.RERUN, s, it.key)
            r = json.loads(f.read_text())
            _check_rec(r, s, it.sha256, f)
            for k in taus:
                vio = np.zeros((1, len(r["e1c"]) - 1), int)
                for layer in energy_violation_severity(list(r["e1c"]), rel_tol=float(k))["violation_layers"]:
                    vio[0, layer - 1] = 1
                c[k][j, i] = int(pk.outside_count(vio)[0])
    return c


def pnull_reread(items, taus) -> tuple:
    """(p‴)'s S and N_L through its own path, against its pinned reading."""
    from trackC_writeup import c8po as co
    pinned = co._pinned(str((PNULL_OUT / "reading.json").relative_to(DATA)), PNULL_READING_SHA)
    S, CB3, pp_ok, _ = z.pp_reread(items, taus)
    Cb = z.counts_b(PNULL_OUT, items, taus)
    NL = {k: rz.null_sum(Cb, CB3, k, rz.LATE_STEPS).tolist() for k in taus}
    ok = bool(pp_ok and S == pinned["S"] and NL == pinned["N_L"])
    return S, CB3, float(pinned["b_L"]), ok


def read(a) -> int:
    from core import library
    from core.records import write_record
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8pop_rules as rp
    from trackC_writeup import c8popp_rules as rq
    out = Path(a.out).resolve()
    items = library.load("val", rn.K, context="C8′ (p⁗) read")
    taus = list(ra.TAUS)
    rerun = rerun_check()
    S0, CB3, b_L, pp_ok = pnull_reread(items, taus)
    ref = refused()
    S = {x: S0[x] for x in (ra.ARM, "BKL_3", ra.EARLY_MATCH)}
    if not ref:
        cb = rq.bk_cols(CB3)
        Cb = counts_b(out, items, taus)
        S[ra.RERUN] = {k: rp.excess({"BKL": Cb}, cb, "BKL", k).sum(axis=1).tolist()
                       for k in taus}
    res = ra.read(S, b_L, pp_ok, True, ref, taus)
    body = {"design": "trackC_writeup/design-C8parm.md", "rules": ra.code_sha(), "code": code_sha(),
            "producer": {"c8pn2": n2.code_sha(), "deps": n2.deps()}, "pnull_reading": PNULL_READING_SHA,
            "split": "val", "k": rn.K, "library_hash": library.library_hash("val", rn.K), "gated": taus,
            "root": str(b_root()), "rerun": rerun, "S": S, **res}
    write_record(out / "reading.json", body, require=(("S",),),
                 allow_constant={"rerun": "identical starts give 0 at 257"})
    print(json.dumps({"pass": res["pass"], "R_pq": res["R_pq"], "R_spread": res["R_spread"],
                      "b_L": res.get("b_L"), "b_A": res.get("b_A"), "b_star": res.get("b_star"),
                      "checks": res["checks"]["checks"], "known": res["checks"].get("known"),
                      "presence": {x: [p["cell"], round(p["mean_at_bar"], 3), p["class"]]
                                   for x, p in res.get("presence", {}).items()}}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="c8parm")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("records", "read"):
        q = sub.add_parser(name)
        q.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"records": records, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
