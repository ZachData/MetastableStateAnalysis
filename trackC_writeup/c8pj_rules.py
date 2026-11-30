"""
trackC_writeup/c8pj_rules.py — C8′ (j) (ROADMAP §8 C8′ (j); STATE Blocked 189 (a), the user's): the rules
and their constants, pure (no torch), pushed before any (j) output (`design-C8pj.md`). Revised after
`/challenge-pr` on #400 (findings 1–4), before any output.

**The question.** C8′ (h) read "timing" (R_size): BKM, an overshoot over 257–272 whose 16-update step
equals BKL's in absolute distance, gives a transient at every gated τ, where BKL's at 289–304 gives
none. It holds by one prompt at one state (4 of 7 at 304), on B_K↑'s grid, which saves nothing
between 288 and 304. And BKM's step is larger than BKL's on two other scales: by 4.7 % in its extra
over B_K's own step in the same span, and by more on the ratio to it. (j) runs one arm that tests both.

| arm | start | moments | rate | saves | read by |
|---|---|---|---|---|---|
| BKX | A0's step-256 weights | A0's rebuilt moments at 256 (as B_K, B_K↑, BKL, BKM) | c_X · 1e-3 on 257–272, then 1e-3 to 384 | ``F_STATES`` | rule T on ``T_STATES`` (B_K↑'s grid) → R_scale; on ``F_STATES`` → R_grid |

**Placement of c_X** (before any record): trials of 16 updates; the only number read is the trial's
drift at 272 from A0's 256 file. Target ``TARGET_X`` is the smaller of two ways of matching BKL
(#400, finding 3): ``TARGET_ADD`` (B_K's own 256 → 272 step plus BKL's absolute extra over B_K at
289–304; 0.158882) and ``TARGET_RATIO`` (B_K's own 256 → 272 step times BKL's step over B_K's at
289–304; 0.158081). Both are over A0's ‖θ_256‖. The ratio target is the smaller, and the band
``TARGET_X`` ± ``TOL_X`` (``TOL_X`` = ``TOL_X_FRAC`` × (``TARGET_ADD`` − ``TARGET_RATIO``)) lies
wholly below ``TARGET_ADD``. So BKX's step is within 0.13 % of BKL's on the ratio scale and smaller
than BKL's on the additive and absolute scales. First guess: the secant through the two known trials
that bracket the target (U3's c = 1.0, B_K's recipe, and (h)'s accepted c = 1.4227); then the secant
against the nearer known trial on the other side; then the last two own trials. At most ``MAX_TRIALS``.

**H-size_X** (a guard, before rule T is read): BKX's drift at 272, re-measured from the saved file, is
within ``TOL_X`` of ``TARGET_X``. Beside (never read): its step against BKL's on all three scales, and
against BKM's.

**Per τ, the two grids compared** (``compare``; #400, finding 1). Rule T on ``T_STATES`` gives T's
first qualifying run; on ``F_STATES`` (B_K↑'s grid ∪ BKL's, 288 + C4′'s offsets ≤ 96: adds 289, 290,
292, 296, 300, 312, 368) it gives F's. The added states can split a run, lengthen one past
``SPAN_MIN``, or hold a new one, so presence alone does not say the runs are the same.

| T | F | per-τ |
|---|---|---|
| a run | first run with T's onset and T's end | "same" |
| a run | first run with T's onset, an earlier end | "shortened" |
| a run | none, or a first run with another onset | "split" |
| none | a run | "F only" |
| none | none | "neither" |

**R_scale** (rule T on ``T_STATES``, as BKM was read; over the gated τ): every τ → "timing at the
matched size"; none → "none at the matched size"; otherwise "mixed: no label". "refused" if H-size_X
fails; an onset at the branch state (256) on either grid refuses; an empty gate raises.

**R_grid** (over the gated τ): all "same" → "the same run on the finer grid"; all "same" or
"shortened", one or more shortened → "the same onset on the finer grid, a gap inside the run"; all
"split" → "split on the finer grid"; all "F only" → "on the finer grid only"; all "neither" → "none
on either grid"; otherwise "mixed".

**R_j** (tier 1; #400, finding 2: the "none" branch reads the finer grid too):

| R_scale | R_grid | R_j |
|---|---|---|
| timing | the same run | "timing holds: at the matched size and on the finer grid" |
| timing | the same onset, a gap | "timing holds at the matched size; on the finer grid from the same onset, with a gap inside the run" |
| timing | split | "timing on B_K↑'s grid only: the run is not continuous on the finer grid" |
| none | on the finer grid only | "timing on the finer grid only: B_K↑'s grid misses the run at the matched size" |
| none | none on either grid | "not timing at the matched size on either grid: a threshold below BKM's step, run spread, or BKM's own one-prompt pass, not told apart" |
| any other | | "mixed: no label" |
| refused | | "refused" |

**Beside, never read:** at each gated τ and on each grid, the most prompts in the majority (outside
{T1, T2}) at each state, and ``margin``, the fewest prompts whose loss at one state would end the first
qualifying run short (a lower bound when a prompt violates several transitions).
"""
from __future__ import annotations

import hashlib
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c4_close as cc
from trackC_writeup import c4pdf_rules as rl
from trackC_writeup import c8p_rules as r8p
from trackC_writeup import c8ph_rules as rh

BRANCH_FROM = rh.BRANCH_FROM            # 256
UP_AT = rh.UP_AT                         # 272
UNTIL = rh.UNTIL                         # 384
C_M = 1.4227                             # (h)'s accepted factor, BKM (data/trackC/c8p/2026-11-30-h/place.json)
INC_M = 0.1608954776053349               # BKM's drift at 272 (the same file's one trial)
H_PLACE = "374a83773b71"                 # that file's sha256, first 12 (checked in c8pj)

#: B_K's two steps, recomputed from the checkpoints in c8pj (``check_target``) before any trial
STEP_K_EARLY = 28.419816187872666        # ‖θ_K,272 − θ_K,256‖ (B_K starts at A0's 256)
STEP_K_LATE = 28.9599673636395           # ‖θ_K,304 − θ_K,288‖
EXTRA_L_ABS = rh.STEP_L - STEP_K_LATE    # 10.532: BKL's absolute extra over B_K at 289–304
RATIO_L = rh.STEP_L / STEP_K_LATE        # 1.3637: BKL's step over B_K's at 289–304
TARGET_ADD = (STEP_K_EARLY + EXTRA_L_ABS) / rh.NORM_A0_256   # 0.158882
TARGET_RATIO = STEP_K_EARLY * RATIO_L / rh.NORM_A0_256       # 0.158081
TARGET_X = min(TARGET_ADD, TARGET_RATIO)                     # the ratio's (#400, finding 3)
TOL_X_FRAC = 0.25
TOL_X = TOL_X_FRAC * abs(TARGET_ADD - TARGET_RATIO)          # 0.000200
MAX_TRIALS = 5
C_BOUNDS = (1.0, C_M)
KNOWN_TRIALS: Tuple[Tuple[float, float], ...] = tuple(sorted(rh.U3_TRIALS + ((C_M, INC_M),)))

T_STATES = rh.T_STATES
F_STATES = tuple(sorted({BRANCH_FROM + k for k in rl.OFFSETS if BRANCH_FROM + k <= UNTIL}
                        | {r8p.LATE_FROM + k for k in rl.OFFSETS if r8p.LATE_FROM + k <= UNTIL}))


class C8pjRuleRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8pj_rules.py").read_bytes()).hexdigest()[:12]


def saves(arm: str) -> Tuple[int, ...]:
    if arm != "BKX":
        raise C8pjRuleRefused(f"arm {arm}")
    return F_STATES


def rate_factor(s: int, c: float) -> float:
    return rh.rate_factor(s, c)


def _secant(p0, p1, target: float) -> float:
    (c0, d0), (c1, d1) = p0, p1
    if d1 == d0:
        raise C8pjRuleRefused(f"flat secant at c {c0}, {c1}")
    c = c1 + (target - d1) * (c1 - c0) / (d1 - d0)
    return float(min(max(c, C_BOUNDS[0]), C_BOUNDS[1]))


def first_guess(target: float = TARGET_X) -> float:
    for p0, p1 in zip(KNOWN_TRIALS, KNOWN_TRIALS[1:]):
        if p0[1] <= target <= p1[1]:
            return _secant(p0, p1, target)
    raise C8pjRuleRefused(f"target {target} outside the known trials")


def next_c(trials: Sequence[Tuple[float, float]], target: float = TARGET_X) -> float:
    if not trials:
        return first_guess(target)
    if len(trials) == 1:
        c1, d1 = trials[0]
        side = [p for p in KNOWN_TRIALS if (p[1] - target) * (d1 - target) < 0]
        if not side:
            raise C8pjRuleRefused(f"no known trial on the other side of {target} from {trials[0]}")
        return _secant(min(side, key=lambda p: abs(p[0] - c1)), (c1, d1), target)
    return _secant(tuple(trials[-2]), tuple(trials[-1]), target)


def accepted(d: float, target: float = TARGET_X) -> bool:
    return abs(d - target) <= TOL_X


def h_size(inc_x: float) -> dict:
    step_x = inc_x * rh.NORM_A0_256
    return {"inc_X": inc_x, "target": TARGET_X, "tol": TOL_X, "pass": bool(accepted(inc_x)),
            "beside": {"over_BKL_ratio_scale": (step_x / STEP_K_EARLY) / RATIO_L,
                       "over_BKL_additive_scale": (step_x - STEP_K_EARLY) / EXTRA_L_ABS,
                       "over_BKL_absolute": step_x / rh.STEP_L, "over_BKM_absolute": inc_x / INC_M,
                       "target_add": TARGET_ADD, "target_ratio": TARGET_RATIO}}


def compare(t: dict, f: dict) -> str:
    """One τ: T's and F's first qualifying runs (``rl.transient`` outputs), by the table above."""
    if not t["present"]:
        return "F only" if f["present"] else "neither"
    if not f["present"] or f["onset"] != t["onset"]:
        return "split"
    return "same" if f["end"] == t["end"] else "shortened"


def _gate(per: Dict[str, object]) -> None:
    if not per:
        raise C8pjRuleRefused("no arm is gated: rule T has no τ to read")


def r_scale(present: Dict[str, bool], onsets: Dict[str, Optional[int]], h_pass: bool) -> str:
    _gate(present)
    if not h_pass:
        return "refused: H-size_X failed"
    if any(x is not None and x <= BRANCH_FROM for x in onsets.values()):
        return "refused: an onset at the branch state"
    if all(present.values()):
        return "timing at the matched size"
    return "none at the matched size" if not any(present.values()) else "mixed: no label"


def r_grid(cmp: Dict[str, str], f_onsets: Dict[str, Optional[int]]) -> str:
    _gate(cmp)
    if any(x is not None and x <= BRANCH_FROM for x in f_onsets.values()):
        return "refused: an onset at the branch state"
    v = set(cmp.values())
    if v == {"same"}:
        return "the same run on the finer grid"
    if v == {"same", "shortened"} or v == {"shortened"}:
        return "the same onset on the finer grid, a gap inside the run"
    one = {"split": "split on the finer grid", "F only": "on the finer grid only", "neither": "none on either grid"}
    return one[v.pop()] if len(v) == 1 and next(iter(v)) in one else "mixed"


def r_j(scale: str, grid: str) -> str:
    if scale.startswith("refused") or grid.startswith("refused"):
        return "refused"
    table = {("timing", "the same run"): "timing holds: at the matched size and on the finer grid",
             ("timing", "the same onset"): "timing holds at the matched size; on the finer grid from the same "
                                           "onset, with a gap inside the run",
             ("timing", "split"): "timing on B_K↑'s grid only: the run is not continuous on the finer grid",
             ("none", "on the finer grid only"): "timing on the finer grid only: B_K↑'s grid misses the run at "
                                                 "the matched size",
             ("none", "none on either"): "not timing at the matched size on either grid: a threshold below "
                                         "BKM's step, run spread, or BKM's own one-prompt pass, not told apart"}
    for (s, g), lab in table.items():
        if scale.startswith(s) and grid.startswith(g):
            return lab
    return "mixed: no label"


def run_counts(mat: np.ndarray, states: Sequence[int]) -> dict:
    """Beside: at each state, the most prompts on one transition outside {T1, T2}, and the margin of the
    first run long enough for rule T (the fewest prompts whose loss at one state ends it short)."""
    mat = np.asarray(mat)
    top = {int(s): int(max((mat[i][t] for t in range(mat.shape[1]) if t not in rl.END_SET), default=0))
           for i, s in enumerate(states)}
    bar = int(np.floor(cc.MAJORITY)) + 1          # 4 of 7
    tr = rl.transient(mat, states)
    if not tr["present"]:
        return {"top": top, "margin": None}
    st = [s for s in states if tr["onset"] <= s <= tr["end"]]
    marg = None
    for s in st:
        left = [x for x in st if x < s]
        right = [x for x in st if x > s]
        short = all(seg[-1] - seg[0] < rl.SPAN_MIN for seg in (left, right) if seg) or not (left or right)
        if short:
            k = top[s] - bar + 1
            marg = k if marg is None else min(marg, k)
    return {"top": top, "margin": marg}
