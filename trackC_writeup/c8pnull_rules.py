"""
trackC_writeup/c8pnull_rules.py — C8′ (p‴), a late-step null for the late arms' bar (`design-C8pnull.md`).
Pure (no torch); pushed before any (p‴) record.

**The null.** BK_3b is BK_3 re-run (same module, order and flags). Per item and τ,
N_L = Σ_s [count_BK_3b(s) − count_BK_3(s)] over the late steps 288 + (32, 48, 64, 96), exactly (p″)'s
S_L with BK_3b in the arm's place; beside, N_E over 256 + (32, 48, 64, 96).

**The late bar** b_L = max(|lo|, |hi|) of N_L's bootstrap CI at ``BAR_TAU`` (``c8pm_rules.boot_ci``).

**Presence** of a late arm: (p″)'s, with b_L in place of 0.19 (``c8pppp_rules.presence_class``). The
twin stays BK_3. **R_ppp** on the three late arms' classes, **R_bar** on b_L against 0.19.
**Checks:** (p″)'s pinned reading re-derived (``pp_ok``, from the reader); the re-run is BK_3's recipe
(``rerun_ok``; the reader refuses before this on a mismatch); BKd158_3 present against b_L and BKL_3
absent against 0.19, through the same code.
"""
from __future__ import annotations

import hashlib
from typing import Mapping, Sequence

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8pm_rules as rm
from trackC_writeup import c8po_rules as ro
from trackC_writeup import c8popp_rules as rq
from trackC_writeup import c8pppp_rules as rq4

TAUS = rq4.TAUS
OFFSETS = rq4.OFFSETS                                   # 32, 48, 64, 96
STATES = rq.BKR_STATES                                  # BK_3's nine states, the columns of every count
LATE_STEPS = tuple(288 + o for o in OFFSETS)            # 320, 336, 352, 384
EARLY_STEPS = tuple(256 + o for o in OFFSETS)           # 288, 304, 320, 352
LADDER = rq4.LADDER                                     # BKL_3 1.5054, BKLd158_3 1.58, BKLd170_3 1.70
EARLY_MATCH = rq4.EARLY_MATCH                           # BKd158_3
BAR0, BAR_TAU = rq4.BAR, rq4.BAR_TAU                    # (p)'s 0.19 at 9.61e-05

A, B, NS, MIXED = ro.A, ro.B, ro.NS, ro.MIXED
PRESENT, ABSENT, BELOW = rq4.PRESENT, rq4.ABSENT, rq4.BELOW
CHECK_FAILED = ro.CHECK_FAILED
IDENT = "the re-run is identical at the late steps: no run noise to set a bar; (p″) stands as read against 0.19"
FLAT = "late flat through 1.70 against a late-step re-run of the twin"
ONLY170 = "a late excess at 1.70 only, above a late-step re-run"
P158 = "late present from 1.58 against a late-step re-run ((p″)'s \"flat\" was the bar's)"
OTHER = "late classes against the late-step re-run: as listed, no wording"
BAR_UP = "the late-step bar exceeds early's"
BAR_NOT = "the late-step bar does not exceed early's"


class C8pnullRuleRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8pnull_rules.py").read_bytes()).hexdigest()[:12]


def _cols(C: Mapping[str, np.ndarray], k: str, want: Sequence[int], who: str) -> np.ndarray:
    c = np.asarray(C[k])
    if c.ndim != 2 or c.shape[1] != len(STATES):
        raise C8pnullRuleRefused(f"{who} at {k}: counts of shape {c.shape}, not (items, {len(STATES)})")
    return c[:, [STATES.index(s) for s in want]].astype(float)


def null_sum(Cb, C3, k: str, want: Sequence[int]) -> np.ndarray:
    """Per item, Σ over ``want`` of BK_3b's count minus BK_3's."""
    b, t = _cols(Cb, k, want, "BK_3b"), _cols(C3, k, want, "BK_3")
    if b.shape != t.shape:
        raise C8pnullRuleRefused(f"at {k}: BK_3b {b.shape}, BK_3 {t.shape}")
    return (b - t).sum(axis=1)


def identical(Cb, C3, taus) -> bool:
    return all(np.array_equal(_cols(Cb, k, LATE_STEPS, "BK_3b"), _cols(C3, k, LATE_STEPS, "BK_3")) for k in taus)


def bar_of(n_l: Sequence[float]) -> dict:
    """The CI's larger end in magnitude: a re-run pair's sign is arbitrary."""
    lo, hi = rm.boot_ci(n_l)
    return {"mean": float(np.mean(n_l)), "ci": [lo, hi], "bar": float(max(abs(lo), abs(hi)))}


def presence(S_by_tau: Mapping[str, Sequence[float]], bar: float, taus) -> dict:
    per = {k: ro.sign_cell(np.asarray(S_by_tau[k], float)) for k in taus}
    cell = ro.over_tau({k: v["cell"] for k, v in per.items()})
    m = per[BAR_TAU]["mean"]
    return {"per_tau": per, "cell": cell, "mean_at_bar": m, "bar": bar,
            "class": rq4.presence_class(cell, m, bar)}


def r_ppp(ok: bool, ident: bool, cls: Mapping[str, str]) -> str:
    """In the design's order: check, identical, flat, 1.70 only, from 1.58, otherwise."""
    if set(cls) != {a for a, _ in LADDER}:
        raise C8pnullRuleRefused(f"classes for {sorted(cls)}, not the ladder")
    if not ok:
        return CHECK_FAILED
    if ident:
        return IDENT
    c15, c158, c170 = (cls[a] for a, _ in LADDER)
    if not ({c15, c158, c170} & {PRESENT, BELOW}):
        return FLAT
    if c170 == PRESENT and c15 != PRESENT and c158 != PRESENT:
        return ONLY170
    if c158 == PRESENT:
        return P158
    return OTHER


def r_bar(ok: bool, ident: bool, bar: float) -> str:
    """Binary, as the design writes it (an identical re-run has bar 0: "does not exceed"; CodeRabbit on #471)."""
    if not ok:
        return CHECK_FAILED
    return BAR_UP if bar > BAR0 else BAR_NOT


def read(S: Mapping[str, Mapping[str, Sequence[float]]], Cb, C3, pp_ok: bool, rerun_ok: bool, taus,
         S_early: Mapping[str, Mapping[str, Sequence[float]]] = None) -> dict:
    """``S``: (p″)'s per-item S against BK_3 for the three late arms and BKd158_3 (early 1.58), per τ.
    ``Cb``, ``C3``: BK_3b's and BK_3's counts per τ, (items, 9) in ``STATES`` order. ``S_early``: (p)'s
    early arms' S, classed beside against the early bar b_E."""
    if tuple(taus) != TAUS:
        raise C8pnullRuleRefused(f"τ {tuple(taus)}, not {TAUS}")
    if not S_early:            # a beside row the design names; refuse rather than leave it empty (#471 review, 4)
        raise C8pnullRuleRefused("no early arms for the early-bar beside row")
    need = {a for a, _ in LADDER} | {EARLY_MATCH}
    if set(S) != need:
        raise C8pnullRuleRefused(f"S for {sorted(S)}, not {sorted(need)}")
    n = {len(S[a][k]) for a in S for k in taus} | {np.asarray(Cb[k]).shape[0] for k in taus} \
        | {np.asarray(C3[k]).shape[0] for k in taus}
    if len(n) != 1:
        raise C8pnullRuleRefused(f"item counts differ: {sorted(n)}")
    NL = {k: null_sum(Cb, C3, k, LATE_STEPS) for k in taus}
    NE = {k: null_sum(Cb, C3, k, EARLY_STEPS) for k in taus}
    ident = identical(Cb, C3, taus)
    bars = {k: bar_of(NL[k]) for k in taus}
    bL = 0.0 if ident else bars[BAR_TAU]["bar"]
    pres = {a: presence(S[a], bL, taus) for a, _ in LADDER}
    known = {EARLY_MATCH: presence(S[EARLY_MATCH], bL, taus)["class"],
             "BKL_3": presence(S["BKL_3"], BAR0, taus)["class"]}
    chk = {"pp_reread": bool(pp_ok), "rerun_recipe": bool(rerun_ok),
           "known_answers": known == {EARLY_MATCH: PRESENT, "BKL_3": ABSENT}}
    ok = all(chk.values())
    cls = {a: p["class"] for a, p in pres.items()}
    # beside: each late arm against the other twin (BK_3b in BK_3's place: S − N_L), classed against b_L
    other = {a: presence({k: np.asarray(S[a][k], float) - NL[k] for k in taus}, bL, taus) for a, _ in LADDER}
    eb = bar_of(NE[BAR_TAU])["bar"]
    return {"checks": {"known": known, "checks": chk, "pass": ok}, "pass": ok, "identical": ident,
            "late_steps": list(LATE_STEPS), "early_steps": list(EARLY_STEPS), "bar_tau": BAR_TAU,
            "bar0": BAR0, "b_L": bL, "bars_by_tau": bars, "presence": pres,
            "R_ppp": r_ppp(ok, ident, cls), "R_bar": r_bar(ok, ident, bL),
            "beside": {
                "N_L": {k: {"mean": float(NL[k].mean()), "ci": list(rm.boot_ci(NL[k])),
                            "per_step": dict(zip(map(str, LATE_STEPS),
                                                 (_cols(Cb, k, LATE_STEPS, "BK_3b")
                                                  - _cols(C3, k, LATE_STEPS, "BK_3")).mean(axis=0).tolist()))}
                        for k in taus},
                "N_E": {k: {"mean": float(NE[k].mean()), "ci": list(rm.boot_ci(NE[k])),
                            "per_step": dict(zip(map(str, EARLY_STEPS),
                                                 (_cols(Cb, k, EARLY_STEPS, "BK_3b")
                                                  - _cols(C3, k, EARLY_STEPS, "BK_3")).mean(axis=0).tolist()))}
                        for k in taus},
                "b_E": eb,
                "against_BK_3b": {a: {"class": p["class"], "cell": p["cell"], "mean_at_bar": p["mean_at_bar"]}
                                  for a, p in other.items()},
                "early_arms_vs_b_E": {a: {"class": (p := presence(s, eb, taus))["class"],
                                          "mean_at_bar": p["mean_at_bar"]}
                                      for a, s in S_early.items()}}}
