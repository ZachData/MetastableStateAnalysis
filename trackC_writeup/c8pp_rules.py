"""
trackC_writeup/c8pp_rules.py — C8′ (p), the dose curve in the overshoot's size at early timing, on the
third data order (`design-C8pp.md`). Pure (no torch); pushed before any (p) record.

**Statistic.** Per early arm and item, S = Σ_o E(256 + o) over o ∈ ``rp.OFFSETS`` (32, 48, 64, 96),
E = the arm's outside count minus BK_3's at the same step (`c8pop_rules.excess`). The ladder:
BKM_3 1.4227, BKd146_3 1.4640, BKup_3 1.5054, BKd158_3 1.58 (BK_3, c = 1, has S ≡ 0).

**A step** a → b: per-item S_b − S_a, `c8po_rules.sign_cell` per τ, ``over_tau`` across τ, then the
run-noise bar ``BAR`` at ``BAR_TAU``: up = "A above" and mean > BAR; down = "B above" and mean < −BAR;
else flat.

**R_onset** on steps b (1.4227 → 1.4640) and c (1.4640 → 1.5054); **R_top** on step d (1.5054 → 1.58).
**Checks:** (n2)'s pinned reading re-derived (``n2_ok``, from the reader); BKd158_3's excess at +32 "A
above" at every τ.
"""
from __future__ import annotations

import hashlib
from typing import Mapping

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8pm_rules as rm
from trackC_writeup import c8po_rules as ro
from trackC_writeup import c8pop_rules as rp

TAUS = rp.TAUS
OFFSETS = rp.OFFSETS
#: the early arms on the third order, in dose order, with their factors over 257–272
LADDER = (("BKM_3", 1.4227), ("BKd146_3", 1.4640), ("BKup_3", 1.5054), ("BKd158_3", 1.58))
ARMS = tuple(a for a, _ in LADDER)
NEW = ("BKd146_3", "BKd158_3")
STEPS = {"b": ("BKM_3", "BKd146_3"), "c": ("BKd146_3", "BKup_3"), "d": ("BKup_3", "BKd158_3")}
#: one same-order, same-recipe re-run's difference on S, upper CI end (B_K↑ − BKD, 0.13 [0.06, 0.19],
#: τ 9.61e-5; `status-C.md` "C8′ (n2) on one page", finding 2)
BAR = 0.19
BAR_TAU = "9.61e-05"
POS_ARM = "BKd158_3"

A, B, NS, MIXED = ro.A, ro.B, ro.NS, ro.MIXED
UP, DOWN, FLAT = "up", "down", "flat"
CHECK_FAILED = ro.CHECK_FAILED
NOT_MONOTONE = "not monotone inside 1.4227–1.5054"
GRADED = "graded through 1.4227–1.5054"
LOW = "the rise sits in 1.4227–1.4640"
HIGH = "the rise sits in 1.4640–1.5054"
NO_STEP = "no single step carries the rise (each under the bar)"
TOP_UP = "still rising at 1.58"
TOP_FLAT = "no further rise from 1.5054 to 1.58"
TOP_DOWN = "lower at 1.58 than at 1.5054"


class C8ppRuleRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8pp_rules.py").read_bytes()).hexdigest()[:12]


def _check_E(E: Mapping[str, Mapping[str, np.ndarray]], taus) -> None:
    missing = set(ARMS) - set(E)
    if missing:
        raise C8ppRuleRefused(f"missing arms {sorted(missing)}")
    n = None
    for a in ARMS:
        for k in taus:
            e = np.asarray(E[a][k])
            if e.ndim != 2 or e.shape[1] != len(OFFSETS):
                raise C8ppRuleRefused(f"{a} at {k}: excess of shape {e.shape}, not (items, {len(OFFSETS)})")
            if n is None:
                n = e.shape[0]
            elif e.shape[0] != n:
                raise C8ppRuleRefused(f"{a} at {k}: {e.shape[0]} items, not {n}")


def s_of(E, arm: str, k: str) -> np.ndarray:
    return np.asarray(E[arm][k], float).sum(axis=1)


def step_class(cell: str, mean_at_bar: float, bar: float = BAR) -> str:
    if cell == A and mean_at_bar > bar:
        return UP
    if cell == B and mean_at_bar < -bar:
        return DOWN
    return FLAT


def step(E, a: str, b: str, taus) -> dict:
    per = {k: ro.sign_cell(s_of(E, b, k) - s_of(E, a, k)) for k in taus}
    cell = ro.over_tau({k: v["cell"] for k, v in per.items()})
    m = per[BAR_TAU]["mean"]
    return {"from": a, "to": b, "per_tau": per, "cell": cell, "mean_at_bar": m, "class": step_class(cell, m)}


def r_onset(ok: bool, b: str, c: str) -> str:
    if not ok:
        return CHECK_FAILED
    if DOWN in (b, c):
        return NOT_MONOTONE
    return {(UP, UP): GRADED, (UP, FLAT): LOW, (FLAT, UP): HIGH, (FLAT, FLAT): NO_STEP}[(b, c)]


def r_top(ok: bool, d: str) -> str:
    if not ok:
        return CHECK_FAILED
    return {UP: TOP_UP, FLAT: TOP_FLAT, DOWN: TOP_DOWN}[d]


def checks(E, n2_ok: bool, taus) -> dict:
    j = OFFSETS.index(rp.POS_OFFSET)
    per = {k: ro.sign_cell(np.asarray(E[POS_ARM][k], float)[:, j]) for k in taus}
    pos = {"per_tau": per, "cell": ro.over_tau({k: v["cell"] for k, v in per.items()})}
    ok = {"n2_reread": bool(n2_ok), "positive": pos["cell"] == A}
    return {"positive": pos, "checks": ok, "pass": all(ok.values())}


def beside(E, taus) -> dict:
    """Described only: the ladder's mean S, per-offset E, the +32 column and the +64 + +96 re-rise."""
    j32 = OFFSETS.index(32)
    late = [OFFSETS.index(o) for o in (64, 96)]
    out = {}
    for a, c in LADDER:
        row = {"factor": c, "log_factor": float(np.log(c))}
        for k in taus:
            e = np.asarray(E[a][k], float)
            row[k] = {"S": {"mean": float(e.sum(axis=1).mean()), "ci": list(rm.boot_ci(e.sum(axis=1)))},
                      "per_offset": dict(zip((f"+{o}" for o in OFFSETS), e.mean(axis=0).tolist())),
                      "at_32": float(e[:, j32].mean()), "at_64_96": float(e[:, late].sum(axis=1).mean())}
        out[a] = row
    return out


def read(E, n2_ok: bool, taus) -> dict:
    if tuple(taus) != TAUS:
        raise C8ppRuleRefused(f"τ {tuple(taus)}, not {TAUS}")
    _check_E(E, taus)
    chk = checks(E, n2_ok, taus)
    st = {n: step(E, a, b, taus) for n, (a, b) in STEPS.items()}
    return {"checks": chk, "pass": chk["pass"], "offsets": list(OFFSETS), "bar": BAR, "bar_tau": BAR_TAU,
            "steps": st, "R_onset": r_onset(chk["pass"], st["b"]["class"], st["c"]["class"]),
            "R_top": r_top(chk["pass"], st["d"]["class"]), "beside": beside(E, taus)}
