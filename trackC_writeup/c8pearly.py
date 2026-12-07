"""
trackC_writeup/c8pearly.py — C8′ (p⁵): BKM_3's own re-run noise (`design-C8pearly.md`). The rules are
the pure functions ``r_spread_e``, ``r_rep_m`` and ``read_rules`` here (tested in
`tests/test_trackC_c8pearly.py`). BKM_3b is BKM_3 re-run by ``c8pn2_train`` unchanged into
``ROOT/BKM_3``; its records are labelled BKM_3b.

    python -m trackC_writeup.c8pearly records --out <dir>   # ≈ 6 GPU-min
    python -m trackC_writeup.c8pearly read --out <dir>      # CPU seconds
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np

from core import train_guard as tg
from trackA_force.a1a import REPO
from trackC_writeup import c8pm_rules as rm
from trackC_writeup import c8pn2 as n2
from trackC_writeup import c8pnull_rules as rz

DATA = n2.DATA
ROOT = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p/pearly")
ARM, RERUN = "BKM_3", "BKM_3b"
TAUS, BAR_TAU = rz.TAUS, rz.BAR_TAU
PRESENT = rz.PRESENT
SP_UP = "the early arm parts from its re-run by more than the twin does (> 2×)"
SP_SAME = "the early arm parts from its re-run comparably to the twin (within 2×)"
REP = "BKM_3's early excess replicates above both runs' spread"
NOREP = "BKM_3's early excess does not replicate"
WITHIN = "BKM_3's early excess is within the arm's spread"
CHECK_FAILED = rz.CHECK_FAILED


class C8pearlyRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8pearly.py").read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- the rules (pure)

def r_spread_e(ok: bool, b_M: float, b_E: float) -> str:
    if not ok:
        return CHECK_FAILED
    return SP_UP if b_M > 2 * b_E else SP_SAME


def r_rep_m(ok: bool, ca: str, cb: str) -> str:
    if not ok:
        return CHECK_FAILED
    return {2: REP, 1: NOREP, 0: WITHIN}[(ca == PRESENT) + (cb == PRESENT)]


def read_rules(Sa: Mapping[str, Sequence[float]], Sb: Mapping[str, Sequence[float]], b_E: float,
               ok: bool, taus) -> dict:
    if tuple(taus) != TAUS:
        raise C8pearlyRefused(f"τ {tuple(taus)}")
    if not (np.isfinite(b_E) and b_E > 0):
        raise C8pearlyRefused(f"b_E {b_E}")
    M = {k: np.asarray(Sb[k], float) - np.asarray(Sa[k], float) for k in taus}
    if len({len(v) for v in M.values()}) != 1:
        raise C8pearlyRefused("item counts differ")
    bm = rz.bar_of(M[BAR_TAU])
    bstar = max(b_E, bm["bar"])
    pa, pb = rz.presence(Sa, bstar, taus), rz.presence(Sb, bstar, taus)
    return {"b_E": b_E, "b_M": bm["bar"], "b_star": bstar, "M": {k: {"mean": float(M[k].mean()),
            "ci": list(rm.boot_ci(M[k])), "cell": rz.ro.sign_cell(M[k])["cell"]} for k in taus},
            "presence": {ARM: pa, RERUN: pb},
            "R_spreadE": r_spread_e(ok, bm["bar"], b_E), "R_repM": r_rep_m(ok, pa["class"], pb["class"])}


# ---------------------------------------------------------------- records and read

def b_root() -> Path:
    return ROOT / ARM


def a_root() -> Path:
    return n2.t3.ROOT / ARM


def states():
    return tuple(n2.states(ARM))


def rerun_check() -> dict:
    from trackC_writeup import c8pop as cp
    from trackC_writeup import c8pop_twin as tw
    b, a = b_root(), a_root()
    if tg.refusal(b) is not None:
        raise C8pearlyRefused(f"the re-run was refused: {tg.refusal(b)}")
    for s in states():
        tg.check_readable(b, s)
    mb, ma = (json.loads((r / "meta.json").read_text()) for r in (b, a))
    diff = sorted(f for f in set(mb) | set(ma) if mb.get(f) != ma.get(f))
    if diff:
        raise C8pearlyRefused(f"the re-run's meta.json differs from BKM_3's at {diff}")
    lb, la = n2._log(b), n2._log(a)
    if sorted(lb) != sorted(la):
        raise C8pearlyRefused("the logs cover different updates")
    bad = [s for s in lb if not np.isclose(lb[s]["lr"], n2.t3.rate(ARM, s) * cp.PEAK, rtol=1e-9, atol=0)]
    if bad:
        raise C8pearlyRefused(f"lr not 1.4227 × peak over 257–272 and the peak elsewhere at {bad[:5]}")
    d0 = abs(lb[257]["loss"] - la[257]["loss"])
    if d0 > tw.LOSS0_TOL:
        raise C8pearlyRefused(f"loss at 257 differs by {d0:.2e}")

    def gap(lo, hi):
        st = [s for s in range(lo, hi + 1) if s in lb and s in la]
        return float(np.mean([abs(lb[s]["loss"] - la[s]["loss"]) for s in st])) if st else None
    return {"loss257_diff": d0, "mean_abs_loss_gap": {f"{lo}-{hi}": gap(lo, hi) for lo, hi in
                                                      ((257, 272), (273, 288), (289, 320), (321, 352))}}


def _check_rec(r: dict, s: int, item_sha: str, f: Path) -> None:
    if r.get("code") != n2.code_sha() or r.get("deps") != n2.deps() or r.get("arm") != RERUN \
            or r.get("step") != s or r.get("item_sha") != item_sha \
            or Path(r.get("source", "")).resolve() != (b_root() / "ckpt" / f"step{s}").resolve():
        raise C8pearlyRefused(f"{f}: made under other code or producers, from another checkpoint or item")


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
        raise C8pearlyRefused("the library's val prefix is not the one U1c read")
    rerun_check()
    items = n2._items()
    torch, device, tok, cr = cm._setup()
    first = True
    for s in states():
        todo = []
        for it in items:
            f = n2.rec_path(out, RERUN, s, it.key)
            if f.exists():
                _check_rec(json.loads(f.read_text()), s, it.sha256, f)
            else:
                todo.append(it)
        if not todo:
            continue
        ck = b_root() / "ckpt" / f"step{s}"
        model = cr.load_local(ck, device)
        n_states = model.config.num_hidden_layers + 1
        for it in todo:
            rec = n2._record(model, tok, device, it, RERUN, s, ck, n_states)
            f = n2.rec_path(out, RERUN, s, it.key)
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec) + "\n")  # json-writer: one forward pass's raw record, read back by read
            os.replace(tmp, f)
            if first:
                print(f"first record populated: {RERUN} {s} {it.key} n {rec['n']} e1c[0] {rec['e1c'][0]:.6f}",
                      flush=True)
                first = False
        del model
        torch.cuda.empty_cache()
    return 0


def counts_b(out: Path, items, taus) -> dict:
    from core.metrics import energy_violation_severity
    from trackC_writeup import c8pk_rules as pk
    st = states()
    c = {k: np.zeros((len(items), len(st)), int) for k in taus}
    for j, it in enumerate(items):
        for i, s in enumerate(st):
            f = n2.rec_path(out, RERUN, s, it.key)
            r = json.loads(f.read_text())
            _check_rec(r, s, it.sha256, f)
            for k in taus:
                vio = np.zeros((1, len(r["e1c"]) - 1), int)
                for layer in energy_violation_severity(list(r["e1c"]), rel_tol=float(k))["violation_layers"]:
                    vio[0, layer - 1] = 1
                c[k][j, i] = int(pk.outside_count(vio)[0])
    return c


def read(a) -> int:
    from core import library
    from core.records import write_record
    from trackC_writeup import c8parm as pa_
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8po as co
    from trackC_writeup import c8pop_rules as rp
    from trackC_writeup import c8popp_rules as rq
    from trackC_writeup import c8pp as pp
    from trackC_writeup import c8pppp as q4
    out = Path(a.out).resolve()
    items = library.load("val", rn.K, context="C8′ (p⁵) read")
    taus = list(TAUS)
    rerun = rerun_check()
    S0, CB3, b_L, pnull_ok = pa_.pnull_reread(items, taus)
    pnull = co._pinned(str((pa_.PNULL_OUT / "reading.json").relative_to(DATA)), pa_.PNULL_READING_SHA)
    b_E = float(pnull["beside"]["b_E"])
    C3, CB3b, _, _ = pp.n2_reread(items, taus)
    cb = rq.bk_cols(CB3)
    Sa = {k: rp.excess({"BKM": C3[ARM]}, cb, "BKM", k).sum(axis=1).tolist() for k in taus}
    p_pinned = co._pinned(str((q4.P_OUT / "reading.json").relative_to(DATA)), q4.P_READING_SHA)
    sa_ok = Sa == p_pinned["S"][ARM]
    Cb = counts_b(out, items, taus)
    Eb = {k: rp.excess({"BKM": Cb}, cb, "BKM", k) for k in taus}
    Ea = {k: rp.excess({"BKM": C3[ARM]}, cb, "BKM", k) for k in taus}
    Sb = {k: Eb[k].sum(axis=1).tolist() for k in taus}
    # the designed beside, missing from the first reading (`/challenge-pr` on #471, round 4, finding 2)
    m_off = {k: dict(zip(map(str, rp.OFFSETS), (Eb[k] - Ea[k]).mean(axis=0).tolist())) for k in taus}
    ok = bool(pnull_ok and sa_ok)
    res = read_rules(Sa, Sb, b_E, ok, taus)
    SL = S0["BKL_3"]
    d3 = {k: {"with BKM_3": float(np.mean(np.asarray(Sa[k]) - np.asarray(SL[k]))),
              "with BKM_3b": float(np.mean(np.asarray(Sb[k]) - np.asarray(SL[k])))} for k in taus}
    body = {"design": "trackC_writeup/design-C8pearly.md", "code": code_sha(),
            "producer": {"c8pn2": n2.code_sha(), "deps": n2.deps()}, "pnull_reading": pa_.PNULL_READING_SHA,
            "p_reading": q4.P_READING_SHA, "checks": {"pnull_reread": bool(pnull_ok), "S_a_equals_p": bool(sa_ok)},
            "pass": ok, "split": "val", "k": rn.K, "gated": taus, "root": str(b_root()), "rerun": rerun,
            "S": {ARM: Sa, RERUN: Sb}, **res, "beside": {"D3_M_pair": d3, "M_E_per_offset": m_off}}
    write_record(out / "reading.json", body, require=(("S",),),
                 allow_constant={"rerun": "identical starts give 0 at 257"})
    print(json.dumps({"pass": ok, "R_spreadE": res["R_spreadE"], "R_repM": res["R_repM"], "b_E": b_E,
                      "b_M": res["b_M"], "M": res["M"][BAR_TAU], "presence": {x: [p["cell"],
                      round(p["mean_at_bar"], 3), p["class"]] for x, p in res["presence"].items()}, "D3": d3[BAR_TAU]}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="c8pearly")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("records", "read"):
        sub.add_parser(name).add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"records": records, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
