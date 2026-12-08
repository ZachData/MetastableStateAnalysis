"""
trackC_writeup/c8ps2b.py — C8′ (s2′b): (s2)'s gradient statistics on the first data order
(`design-C8ps2b.md`). Runs `c8ps2.train` unchanged with order 1 (C4's own batches), the twin B_K's
recipe (T1) and B_K↑'s (E1, 1.5054 over 257–272); reads R_co (``r_co``, tested in
`tests/test_trackC_c8ps2b.py`). The code hash in every meta is that of `c8ps2.py` and this file.

    python -m trackC_writeup.c8ps2b train --run T1     # ≈ 29 GPU-min
    python -m trackC_writeup.c8ps2b train --run E1     # ≈ 29 GPU-min
    python -m trackC_writeup.c8ps2b read --out <dir>   # CPU
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8ps2 as s2

ROOT = s2.HDD / "s2b"
C4PDF = Path("/run/media/system/HDD_1TB/mets_data/c4pdf")
U2 = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8/u2")
U3 = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8/u3")
FACTOR = {"T1": 1.0, "E1": 1.5054}
WINDOW = {"T1": None, "E1": (257, 272)}
START = {"T1": 256, "E1": 256}
SAVES = {"T1": (288, 320), "E1": (288, 320)}
ORIG = {"T1": C4PDF / "BK", "E1": U3 / "BKup_c1.5054"}
RERUN_TWIN = U2 / "BK2"
W_IN = (262, 272)
W_E = (258, 272)
TAU = 0.26885403618847614           # (s2′)'s τ, `2026-12-07-s2p/calibration.json`
KAPPA_BKUP = -0.4710                # (s2′)'s κ_in for B_K↑ (`reading.json`, 4 d.p.)
KAPPA_TOL = 0.01                    # placed: the early window's re-run pairs agree to ≤ 0.003
DCG = 0.1                           # placed in (s2) (BOUNCE)
SPANS = ((258, 261), (262, 272), (273, 288), (290, 304), (305, 320))

ALL = "c_g and B_simple go with ‖g‖"
ONE = "one goes with ‖g‖: {}"
GONLY = "‖g‖ only"
NOCALM = "no calm on the re-run"
CHECK_FAILED = s2.CHECK_FAILED


class C8ps2bRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8ps2.py", "trackC_writeup/c8ps2b.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


# ---------------------------------------------------------------- the rule (pure)

def r_co(ok: bool, kappa: float, dcg: float, beta: float) -> str:
    if not ok:
        return CHECK_FAILED
    if kappa >= -TAU:
        return NOCALM
    a, b = dcg > DCG, beta > 0
    if a and b:
        return ALL
    if a or b:
        return ONE.format("c_g" if a else "B_simple")
    return GONLY


def stats(T: Mapping[int, Mapping], E: Mapping[int, Mapping], w=W_IN) -> dict:
    rng = range(w[0], w[1] + 1)
    kappa = float(np.mean([math.log(E[t]["g_norm"] / T[t]["g_norm"]) for t in rng]))
    dcg = s2.window_mean(E, "c_g", w) - s2.window_mean(T, "c_g", w)
    df = s2.window_mean(E, "f", w) - s2.window_mean(T, "f", w)
    bE, bT = (float(np.median([X[t]["B_simple"] for t in rng])) for X in (E, T))
    if not (bE > 0 and bT > 0):
        raise C8ps2bRefused(f"median B_simple {bE}, {bT} over {w}: not positive")
    return {"kappa": kappa, "dcg": dcg, "df": df, "beta": math.log(bE / bT), "B_med_E": bE, "B_med_T": bT}


# ---------------------------------------------------------------- the wiring

def identity_perm():
    from trackC_writeup import c8pm_train as mt
    return mt.order(None)


def perm_sha(perm) -> str:
    return hashlib.sha256(np.asarray(perm, np.int64).tobytes()).hexdigest()


def check_batches(rows, perm) -> dict:
    """Check 1: the wrapper's batch for every update 257–320 is C4's own, bit for bit."""
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c8pm_train as mt
    for s in range(257, s2.UNTIL + 1):
        if not np.array_equal(mt.batch_of(rows, perm, s - 1), ct.batch_of(rows, s - 1)):
            raise C8ps2bRefused(f"update {s}: the batch is not C4's")
    return {"perm_sha256": perm_sha(perm), "batches_equal_c4": True}


def check_origs() -> dict:
    out = {}
    for run, root in ORIG.items():
        m = json.loads((root / "meta.json").read_text())
        ok = list(m.get("init", [])[:2]) == ["A0", 256] and m.get("n_micro") == 512 and m.get("compile") is True
        ok = ok and ("perm_sha256" not in m or m["perm_sha256"] is None)
        if run == "T1":
            ok = ok and m.get("rate") == "peak flat"
        else:
            ok = ok and float(m.get("factor", -1)) == FACTOR[run] and str(m.get("rate", "")).startswith("1.5054 x peak for 257-272")
        if not ok:
            raise C8ps2bRefused(f"{root}/meta.json is not order 1's {run} recipe: {m.get('init')}, {m.get('rate')}")
        out[run] = {"perm_sha256": perm_sha(identity_perm()), "n_micro": 512, "compile": True}
    return out


def install() -> None:
    """Point `c8ps2.train` at order 1. In-process only; every function reads these globals at call time."""
    from trackC_writeup import c8pm_train as mt
    from trackC_writeup import c8pn2_train as t3
    s2.ROOT = ROOT
    s2.FACTOR, s2.WINDOW, s2.START, s2.SAVES, s2.ORIG = FACTOR, WINDOW, START, SAVES, ORIG
    s2.code_sha = code_sha
    s2.check_origs = lambda: check_origs()
    t3.order3 = identity_perm
    mt.check_hook = lambda rows, perm, **kw: check_batches(rows, perm)


# ---------------------------------------------------------------- read

def _log(root: Path) -> dict:
    return s2._orig_log(root)


def checks(T, E) -> dict:
    from trackC_writeup import c8pop_twin as tw
    oT, oE, rr = _log(ORIG["T1"]), _log(ORIG["E1"]), _log(RERUN_TWIN)
    res = {}
    for name, lg in (("T1", T), ("E1", E)):
        want = list(range(257, s2.UNTIL + 1))
        if sorted(lg) != want:
            raise C8ps2bRefused(f"{name}: log covers {min(lg)}–{max(lg)}")
        res[f"lr_{name}"] = all(math.isclose(lg[s]["lr"], 1e-3 * (FACTOR[name] if WINDOW[name] and
                                WINDOW[name][0] <= s <= WINDOW[name][1] else 1.0), rel_tol=1e-9, abs_tol=0.0)
                                for s in want)
        res[f"gn_{name}"] = all(abs(lg[s]["g_norm"] - lg[s]["grad_norm"]) <= s2.GN_RTOL * lg[s]["grad_norm"]
                                for s in want)
    bar = float(np.mean([abs(rr[s]["loss"] - oT[s]["loss"]) for s in range(257, 289)]))
    gaps = {"T1": float(np.mean([abs(T[s]["loss"] - oT[s]["loss"]) for s in range(257, 289)])),
            "E1": float(np.mean([abs(E[s]["loss"] - oE[s]["loss"]) for s in range(257, 289)]))}
    res["loss257_T1"] = abs(T[257]["loss"] - oT[257]["loss"]) <= tw.LOSS0_TOL
    res["loss257_E1"] = abs(E[257]["loss"] - oE[257]["loss"]) <= tw.LOSS0_TOL
    res["gap_T1"] = gaps["T1"] <= s2.GAP_X * bar
    res["gap_E1"] = gaps["E1"] <= s2.GAP_X * bar
    return {"checks": res, "loss_gap": gaps, "bar_BK2_257_288": bar}


def read(a) -> int:
    from core import train_guard as tg
    from core.records import write_record
    for r in ("T1", "E1"):
        tg.check_readable(ROOT / r, s2.UNTIL)
        m = json.loads((ROOT / r / "meta.json").read_text())
        if m.get("code") != code_sha():
            raise C8ps2bRefused(f"{r} trained by code {m.get('code')}, not {code_sha()}")
    T, E = _log(ROOT / "T1"), _log(ROOT / "E1")
    c = checks(T, E)
    st = stats(T, E)
    c["checks"]["kappa_reproduces"] = abs(st["kappa"] - KAPPA_BKUP) <= KAPPA_TOL
    ok = all(c["checks"].values())
    spans = {f"{a}-{b}": {r: {k: float(np.median([X[t][k] for t in range(a, b + 1) if k in X[t]]))
                              for k in ("c_g", "g_norm", "B_simple", "f")} for r, X in (("T1", T), ("E1", E))}
             for a, b in SPANS}
    body = {"design": "trackC_writeup/design-C8ps2b.md", "code": code_sha(), "pass": ok, **c,
            "W_in": list(W_IN), "stats_W_in": st, "stats_W_E": stats(T, E, W_E),
            "R_co": r_co(ok, st["kappa"], st["dcg"], st["beta"]),
            "beside": {"spans": spans, "twin_cg_290_304": s2.window_mean(T, "c_g", (290, 304)),
                       "per_update": {r: {str(t): {k: v for k, v in row.items() if k != "step"} for t, row in X.items()}
                                      for r, X in (("T1", T), ("E1", E))}}}
    write_record(Path(a.out) / "reading.json", body, require=(("stats_W_in",),),
                 allow_constant={"checks": "every check is True when it passes"})
    print(json.dumps({k: body[k] for k in ("pass", "checks", "R_co", "stats_W_in")}))
    print(json.dumps(spans))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="c8ps2b")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train").add_argument("--run", required=True, choices=tuple(FACTOR))
    sub.add_parser("read").add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "train":
        install()
        return s2.train(a)
    return read(a)


if __name__ == "__main__":
    raise SystemExit(main())
