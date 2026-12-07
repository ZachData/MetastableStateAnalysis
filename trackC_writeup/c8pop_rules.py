"""
trackC_writeup/c8pop_rules.py — C8′ (o′), the age term from the arms' no-overshoot twin (`design-C8pop.md`;
STATE Blocked 199 (c), corrected: B_K, not A0). Pure (no torch); pushed before any B_K record on `val`.

**The question.** (m), (n1) and (o) read early (overshoot 257–272) against late (289–304) at matched
offsets, so the late arm is read 32 updates older, and (o)'s shared-step read needed two assumptions
(A-fade, additive age) that a post hoc bound contradicts jointly on B_K↑'s order. Every arm on B_K↑'s
order is B_K (A0's 256, B_K's moments, the peak rate flat, the same rows) **plus** one 16-update window
at c × peak; B_K is the same run without the window. So per item, the arm's count minus B_K's at the
same step is the overshoot's **excess** with age (the step) differenced out exactly under additive age,
and A-fade is no longer needed: excesses are compared at matched offsets.

**Statistic** per item and τ, for a pair (early A, late B):
D = Σ_o [E_A(256 + o) − E_B(288 + o)], E_arm(s) = count_arm(s) − count_BK(s),
o ∈ ``OFFSETS`` (the offsets at which the early arm, the late arm and B_K all hold a state).
**Cell, sign only** (`c8po_rules.sign_cell`, unchanged). Over τ one cell everywhere → it, else "mixed".

**R_op** (``r_op``), in this order: a check failed → descriptive; either pair "B above" → ``LATE``;
both "A above" → ``BOTH``; one → ``ONE``; else ``NOT_SHOWN``. On B_K↑'s order only (BKR's has no
no-overshoot twin).

**R_age** (``r_age``, the age term itself): G = Σ_o [count_BK(288 + o) − count_BK(256 + o)]: "B above"
(B_K's count falls with step) → ``AGE_FALLS`` (age alone would put early above late at matched
offsets); "A above" → ``AGE_RISES`` (age works against early above late); else ``AGE_FLAT``.
Identity, checked: matched-offset contrast Σ_o [C_A − C_B] = D − G item for item.

**Checks** (a failure makes the read descriptive): positive control, B_K↑'s excess at offset 32
(step 288, 16 updates after its full overshoot) "A above" at every τ; planted null, random per-item
sign swaps of the positive pair's D (B_K↑ − BKL), share separated ≤ ``PLANT_MAX`` at every τ; the
identity above. The known answers (records re-derive stored S; the forward path reproduces U1c's
BKL records) are the reader's and refuse.

**Input** ``C[arm][τ]``: (items, 6) per-state counts in ``c8po_rules.steps(arm)`` order (as (o));
``CB[τ]``: (items, len(``BK_STATES``)) B_K's counts in ``BK_STATES`` order.
"""
from __future__ import annotations

import hashlib
from typing import Mapping, Sequence

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8pm_rules as rm
from trackC_writeup import c8po_rules as ro

#: B_K's saved states on (k)'s grid (`c4pdf/BK/ckpt`; no 312, no 368), and the offsets from each
#: overshoot's start (early 256, late 288) at which the early arm, the late arm and B_K all hold one
BK_STATES = (280, 288, 304, 320, 336, 352, 384)
EARLY0, LATE0 = 256, 288
OFFSETS = (32, 48, 64, 96)
TAUS = ro.TAUS
ALPHA = ro.ALPHA
PAIRS = {"M_e": ("BKM", "BKL"), "X_e": ("BKX", "BKL")}       # B_K↑'s order only
POS_ARM, POS_OFFSET = "BKup", 32
POS_PAIR = ("BKup", "BKL")                                   # the planted null's pair
REP_PAIR = ("BKup", "BKD")                                   # beside: the same-recipe re-run
ARMS = ("BKup", "BKD", "BKM", "BKX", "BKL")                  # the arms B_K is the twin of
N_PLANT, N_FLIP_PLANT, PLANT_MAX, SEED_PLANT = rm.N_PLANT, rm.N_FLIP_PLANT, rm.PLANT_MAX, rm.SEED_PLANT

A, B, NS, MIXED = ro.A, ro.B, ro.NS, ro.MIXED
CHECK_FAILED = ro.CHECK_FAILED
LATE = "late's excess over B_K above early's in at least one pair"
BOTH = "early's excess over B_K above late's at matched offsets in both pairs (B_K↑'s order)"
ONE = "early's excess over B_K above late's at matched offsets in one pair only"
NOT_SHOWN = "early's excess above late's not shown"
AGE_FALLS = "B_K's count falls with step: age alone would put early above late"
AGE_RISES = "B_K's count rises with step: age works against early above late"
AGE_FLAT = "B_K's count not separated across the 32-update shift"
AGE_MIXED = "B_K's age term mixed over τ"


class C8popRuleRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8pop_rules.py").read_bytes()).hexdigest()[:12]


def early_steps():
    return tuple(EARLY0 + o for o in OFFSETS)


def late_steps():
    return tuple(LATE0 + o for o in OFFSETS)


def _bk(CB, k: str, want: Sequence[int]) -> np.ndarray:
    c = np.asarray(CB[k])
    if c.ndim != 2 or c.shape[1] != len(BK_STATES):
        raise C8popRuleRefused(f"B_K at {k}: counts of shape {c.shape}, not (items, {len(BK_STATES)})")
    missing = [s for s in want if s not in BK_STATES]
    if missing:
        raise C8popRuleRefused(f"B_K has no state {missing}")
    return c[:, [BK_STATES.index(s) for s in want]]


def _arm(C, arm: str, k: str, want: Sequence[int]) -> np.ndarray:
    c = np.asarray(C[arm][k])
    if c.ndim != 2 or c.shape[1] != 6:
        raise C8popRuleRefused(f"{arm} at {k}: counts of shape {c.shape}, not (items, 6)")
    return c[:, ro._cols(arm, want)]


def is_late(arm: str) -> bool:
    return ro.steps(arm)[0] - 24 == LATE0


def arm_steps(arm: str):
    return late_steps() if is_late(arm) else early_steps()


def excess(C, CB, arm: str, k: str) -> np.ndarray:
    """(items, len(OFFSETS)): the arm's count minus B_K's at the same step, at each offset."""
    st = arm_steps(arm)
    return _arm(C, arm, k, st).astype(float) - _bk(CB, k, st)


def d_pair(C, CB, a: str, b: str, k: str) -> np.ndarray:
    return excess(C, CB, a, k).sum(axis=1) - excess(C, CB, b, k).sum(axis=1)


def g_age(CB, k: str) -> np.ndarray:
    return _bk(CB, k, late_steps()).sum(axis=1).astype(float) - _bk(CB, k, early_steps()).sum(axis=1)


def raw_pair(C, a: str, b: str, k: str) -> np.ndarray:
    """The matched-offset contrast over the same offsets, without B_K."""
    return _arm(C, a, k, arm_steps(a)).sum(axis=1).astype(float) - _arm(C, b, k, arm_steps(b)).sum(axis=1)


def _pair(ds: Mapping[str, np.ndarray]) -> dict:
    per = {k: ro.sign_cell(d) for k, d in ds.items()}
    return {"per_tau": per, "cell": ro.over_tau({k: v["cell"] for k, v in per.items()})}


def planted_null(C, CB, taus) -> dict:
    rng = np.random.default_rng(SEED_PLANT)
    out = {}
    for k in taus:
        d = d_pair(C, CB, *POS_PAIR, k)
        sep = 0
        for i in range(N_PLANT):
            s = rng.integers(0, 2, len(d)) * 2 - 1
            sep += ro.sign_cell(s * d, N_FLIP_PLANT, seed=1000 + i, n_boot=0)["cell"] != NS
        out[k] = sep / N_PLANT
    return {"share_separated": out, "pass": all(v <= PLANT_MAX for v in out.values())}


def identity_ok(C, CB, taus) -> bool:
    for k in taus:
        g = g_age(CB, k)
        for a, b in PAIRS.values():
            if not np.array_equal(raw_pair(C, a, b, k), d_pair(C, CB, a, b, k) - g):
                return False
    return True


def checks(C, CB, taus) -> dict:
    j = OFFSETS.index(POS_OFFSET)
    pos = _pair({k: excess(C, CB, POS_ARM, k)[:, j] for k in taus})
    plant = planted_null(C, CB, taus)
    ident = identity_ok(C, CB, taus)
    ok = {"positive": pos["cell"] == A, "planted_null": plant["pass"], "identity": ident}
    return {"positive": pos, "planted_null": plant, "checks": ok, "pass": all(ok.values())}


def r_op(ok: bool, cells: Mapping[str, str]) -> str:
    if not ok:
        return CHECK_FAILED
    if any(cells[n] == B for n in PAIRS):
        return LATE
    n_a = sum(cells[n] == A for n in PAIRS)
    return BOTH if n_a == len(PAIRS) else ONE if n_a else NOT_SHOWN


def r_age(cell: str) -> str:
    return {A: AGE_RISES, B: AGE_FALLS, NS: AGE_FLAT}.get(cell, AGE_MIXED)


def beside(C, CB, taus) -> dict:
    """Described only, no label: per-offset excesses (A-fade within each arm under additive age), the
    raw matched-offset contrast over the same offsets, the same-recipe re-run's D, B_K's per-state mean."""
    per_arm = {a: {"steps": list(arm_steps(a)),
                   "mean_excess": {k: excess(C, CB, a, k).mean(axis=0).tolist() for k in taus}}
               for a in ARMS if a in C}
    raw = {n: _pair({k: raw_pair(C, a, b, k) for k in taus}) for n, (a, b) in PAIRS.items()}
    rep = _pair({k: excess(C, CB, REP_PAIR[0], k).sum(axis=1) - excess(C, CB, REP_PAIR[1], k).sum(axis=1)
                 for k in taus})
    bk = {"steps": list(BK_STATES), "mean": {k: np.asarray(CB[k]).mean(axis=0).tolist() for k in taus}}
    return {"excess_per_offset": per_arm, "raw_matched": raw, "replicate_D": rep, "bk_per_state": bk}


def read(C, CB, taus) -> dict:
    missing = set(ARMS) - set(C)
    if missing:
        raise C8popRuleRefused(f"missing arms {sorted(missing)}")
    if tuple(taus) != TAUS:
        raise C8popRuleRefused(f"τ {tuple(taus)}, not {TAUS}")
    chk = checks(C, CB, taus)
    pairs = {n: _pair({k: d_pair(C, CB, a, b, k) for k in taus}) for n, (a, b) in PAIRS.items()}
    age = _pair({k: g_age(CB, k) for k in taus})
    rop = r_op(chk["pass"], {n: v["cell"] for n, v in pairs.items()})
    return {**chk, "offsets": list(OFFSETS), "pairs": pairs, "R_op": rop, "age": age,
            "R_age": r_age(age["cell"]), "beside": beside(C, CB, taus)}
