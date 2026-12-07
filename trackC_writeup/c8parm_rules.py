"""
trackC_writeup/c8parm_rules.py — C8′ (p⁗), the late arm's own re-run noise (`design-C8parm.md`).
Pure (no torch); pushed before any (p⁗) record.

**Statistics** per item and τ over the late steps (``c8pnull_rules.LATE_STEPS``): S_a, S_b = the
excess of BKLd170_3 and of its re-run BKLd170_3b over BK_3; **M = S_b − S_a** (the twin cancels).
**The arm's bar** b_A = max(|lo|, |hi|) of M's bootstrap CI at ``BAR_TAU``; **b\\* = max(b_L, b_A)**,
b_L from (p‴). **Presence** against b\\* (``c8pnull_rules.presence``). **R_pq** on the two runs'
classes; **R_spread** on b_A against b_L.
"""
from __future__ import annotations

import hashlib
from typing import Mapping, Sequence

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8pm_rules as rm
from trackC_writeup import c8pnull_rules as rz

TAUS = rz.TAUS
BAR_TAU, BAR0 = rz.BAR_TAU, rz.BAR0
ARM, RERUN = "BKLd170_3", "BKLd170_3b"
EARLY_MATCH = rz.EARLY_MATCH
PRESENT, ABSENT, BELOW = rz.PRESENT, rz.ABSENT, rz.BELOW
CHECK_FAILED = rz.CHECK_FAILED
DIVERGED = "the re-run diverged: not read"
REP = "1.70's late excess replicates in a re-run of the arm, above both runs' spread"
NOREP = "1.70's late excess does not replicate in a re-run of the arm"
WITHIN = "1.70's late excess is within the arm's run spread"
SPREAD_UP = "the arm parts from its re-run by more than the twin does"
SPREAD_NOT = "the arm parts from its re-run by no more than the twin does"


class C8parmRuleRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8parm_rules.py").read_bytes()).hexdigest()[:12]


def r_pq(ok: bool, refused: bool, ca: str, cb: str) -> str:
    if not ok:
        return CHECK_FAILED
    if refused:
        return DIVERGED
    n = (ca == PRESENT) + (cb == PRESENT)
    return {2: REP, 1: NOREP, 0: WITHIN}[n]


def r_spread(ok: bool, refused: bool, b_A: float, b_L: float) -> str:
    if not ok:
        return CHECK_FAILED
    if refused:
        return DIVERGED
    return SPREAD_UP if b_A > b_L else SPREAD_NOT


def _arr(x) -> np.ndarray:
    a = np.asarray(x, float)
    if a.ndim != 1:
        raise C8parmRuleRefused(f"per-item S of shape {a.shape}")
    return a


def read(S: Mapping[str, Mapping[str, Sequence[float]]], b_L: float, pp_ok: bool, rerun_ok: bool,
         refused: bool, taus) -> dict:
    """``S``: per-item S against BK_3 per τ for BKLd170_3, BKL_3, BKd158_3 and (unless ``refused``)
    BKLd170_3b; ``b_L`` the twin's late bar from (p‴)'s pinned reading."""
    if tuple(taus) != TAUS:
        raise C8parmRuleRefused(f"τ {tuple(taus)}, not {TAUS}")
    need = {ARM, "BKL_3", EARLY_MATCH} | (set() if refused else {RERUN})
    if set(S) != need:
        raise C8parmRuleRefused(f"S for {sorted(S)}, not {sorted(need)}")
    n = {len(_arr(S[a][k])) for a in S for k in taus}
    if len(n) != 1:
        raise C8parmRuleRefused(f"item counts differ: {sorted(n)}")
    if not (np.isfinite(b_L) and b_L > 0):
        raise C8parmRuleRefused(f"b_L {b_L}")
    known_lo = rz.presence(S["BKL_3"], BAR0, taus)["class"]
    if refused:
        chk = {"pp_reread": bool(pp_ok), "rerun_recipe": bool(rerun_ok), "known_answers": known_lo == ABSENT}
        ok = all(chk.values())
        return {"checks": {"checks": chk, "pass": ok}, "pass": ok, "refused": True,
                "R_pq": r_pq(ok, True, "", ""), "R_spread": r_spread(ok, True, 0.0, b_L)}
    M = {k: _arr(S[RERUN][k]) - _arr(S[ARM][k]) for k in taus}
    bA = rz.bar_of(M[BAR_TAU])
    b_star = max(b_L, bA["bar"])
    pres = {a: rz.presence(S[a], b_star, taus) for a in (ARM, RERUN)}
    known = {EARLY_MATCH: rz.presence(S[EARLY_MATCH], b_star, taus)["class"], "BKL_3": known_lo}
    chk = {"pp_reread": bool(pp_ok), "rerun_recipe": bool(rerun_ok),
           "known_answers": known == {EARLY_MATCH: PRESENT, "BKL_3": ABSENT}}
    ok = all(chk.values())
    return {"checks": {"known": known, "checks": chk, "pass": ok}, "pass": ok, "refused": False,
            "b_L": b_L, "b_A": bA["bar"], "b_star": b_star, "bar_tau": BAR_TAU, "presence": pres,
            "R_pq": r_pq(ok, False, pres[ARM]["class"], pres[RERUN]["class"]),
            "R_spread": r_spread(ok, False, bA["bar"], b_L),
            "beside": {
                "M": {k: {"mean": float(M[k].mean()), "ci": list(rm.boot_ci(M[k])),
                          "cell": rz.ro.sign_cell(M[k])["cell"]} for k in taus},
                "S_rerun": {k: {"mean": float(_arr(S[RERUN][k]).mean()),
                                "ci": list(rm.boot_ci(_arr(S[RERUN][k])))} for k in taus},
                "BKL_3_vs_b_star": rz.presence(S["BKL_3"], b_star, taus)["class"]}}
