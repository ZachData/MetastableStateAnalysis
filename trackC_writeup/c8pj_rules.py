"""
trackC_writeup/c8pj_rules.py — C8′ (j) (ROADMAP §8 C8′ (j); STATE Blocked 189 (a), the user's): the rules
and their constants, pure (no torch), pushed before any (j) output (`design-C8pj.md`).

**The question.** C8′ (h) read "timing" (R_size): BKM, an overshoot over 257–272 whose 16-update step
equals BKL's in absolute distance, gives a transient at every gated τ, where BKL's at 289–304 gives
none. It holds by one prompt at one state (4 of 7 at 304), on B_K↑'s grid, which saves nothing
between 288 and 304. And on D1 (b)'s scale, the extra over B_K's own step in the same span, BKM's is
4.7 % larger than BKL's. (j) runs one arm that tests both.

| arm | start | moments | rate | saves | read by |
|---|---|---|---|---|---|
| BKX | A0's step-256 weights | A0's rebuilt moments at 256 (as B_K, B_K↑, BKL, BKM) | c_X · 1e-3 on 257–272, then 1e-3 to 384 | ``F_STATES`` | rule T on ``T_STATES`` (B_K↑'s grid) → R_scale; on ``F_STATES`` → R_grid |

**Placement of c_X** (before any record): trials of 16 updates; the only number read is the trial's
drift at 272 from A0's 256 file. Target ``TARGET_X``: B_K's own 256 → 272 step plus BKL's absolute
extra over B_K at 289–304, over A0's ‖θ_256‖ (0.158882). So BKX's extra over B_K in its span equals
BKL's in its span, in parameter distance. ``TOL_X`` = ``TOL_X_FRAC`` × (``rh.TARGET`` − ``TARGET_X``):
the accepted band excludes (h)'s target and BKM's realised drift by construction, so BKX's step is
strictly smaller than BKM's. First guess: the secant through the two known trials that bracket the
target (U3's c = 1.0, B_K's recipe, and (h)'s accepted c = 1.4227); then the secant against the
nearer known trial on the other side; then the last two own trials. At most ``MAX_TRIALS``.

**H-size_X** (a guard, before rule T is read): BKX's drift at 272, re-measured from the saved file, is
within ``TOL_X`` of ``TARGET_X``. Beside (never read): its absolute step over BKL's, its extra over
B_K against BKL's and BKM's.

**R_scale** (rule T on ``T_STATES``, B_K↑'s grid, as BKM was read; at each gated τ, then over them):

| BKX by rule T | reads |
|---|---|
| a transient at every gated τ | "timing on D1 (b)'s scale" |
| none at every gated τ | "none on D1 (b)'s scale" |
| otherwise | "mixed: no label" |

"refused" if H-size_X fails; an onset at the branch state (256) refuses; an empty gate raises.

**R_grid** (rule T on ``F_STATES``: B_K↑'s grid ∪ BKL's, 288 + C4′'s offsets ≤ 96, so 289, 290, 292,
296, 300, 312 and 368 are added): "a transient on the finer grid" (every gated τ), "none on the finer
grid" (no τ), "mixed". The added states can only split a run, never join two, since rule T's runs are
of consecutive states. So "none" where R_scale read "timing" means the run on B_K↑'s grid joined
states with a gap between them.

**R_j** (over both; tier 1):

| R_scale | R_grid | R_j |
|---|---|---|
| timing | a transient | "timing holds: at D1 (b)'s scale and on the finer grid" |
| timing | none or mixed | "timing on B_K↑'s grid only: the run is not continuous on the finer grid" |
| none | (any) | "not timing at D1 (b)'s scale: a threshold in the 4.7 % gap, or run noise, not told apart" |
| mixed | (any) | "mixed: no label" |
| refused | (any) | "refused" |

**Beside, never read:** at each gated τ and on each grid, the most prompts in the majority (outside
{T1, T2}) at each state of the onset's run, and ``margin``, the fewest prompts whose loss at one state
would end the run before ``SPAN_MIN``.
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

#: D1 (b)'s scale, recomputed from the checkpoints in c8pj (``check_target``) before any trial
STEP_K_EARLY = 28.419816187872666        # ‖θ_K,272 − θ_K,256‖ (B_K starts at A0's 256)
STEP_K_LATE = 28.9599673636395           # ‖θ_K,304 − θ_K,288‖
EXTRA_L_ABS = rh.STEP_L - STEP_K_LATE    # 10.532: BKL's absolute extra over B_K at 289–304
TARGET_X = (STEP_K_EARLY + EXTRA_L_ABS) / rh.NORM_A0_256     # 0.158882
TOL_X_FRAC = 0.25
TOL_X = TOL_X_FRAC * (rh.TARGET - TARGET_X)                  # 0.000551
MAX_TRIALS = 4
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
            "beside": {"extra_over_BK_abs": step_x - STEP_K_EARLY, "BKL_extra_over_BK_abs": EXTRA_L_ABS,
                       "BKM_extra_over_BK_abs": INC_M * rh.NORM_A0_256 - STEP_K_EARLY,
                       "step_over_BKL_step": step_x / rh.STEP_L, "step_over_BKM_step": inc_x / INC_M}}


def _over(present: Dict[str, bool]) -> str:
    if not present:
        raise C8pjRuleRefused("no arm is gated: rule T has no τ to read")
    if all(present.values()):
        return "every"
    return "none" if not any(present.values()) else "some"


def r_scale(present: Dict[str, bool], onsets: Dict[str, Optional[int]], h_pass: bool) -> str:
    o = _over(present)
    if not h_pass:
        return "refused: H-size_X failed"
    if any(x is not None and x <= BRANCH_FROM for x in onsets.values()):
        return "refused: an onset at the branch state"
    return {"every": "timing on D1 (b)'s scale", "none": "none on D1 (b)'s scale", "some": "mixed: no label"}[o]


def r_grid(present: Dict[str, bool], onsets: Dict[str, Optional[int]]) -> str:
    o = _over(present)
    if any(x is not None and x <= BRANCH_FROM for x in onsets.values()):
        return "refused: an onset at the branch state"
    return {"every": "a transient on the finer grid", "none": "none on the finer grid", "some": "mixed"}[o]


def r_j(scale: str, grid: str) -> str:
    if scale.startswith("refused"):
        return "refused"
    if scale.startswith("mixed"):
        return "mixed: no label"
    if scale.startswith("none"):
        return "not timing at D1 (b)'s scale: a threshold in the 4.7 % gap, or run noise, not told apart"
    if grid.startswith("a transient"):
        return "timing holds: at D1 (b)'s scale and on the finer grid"
    return "timing on B_K↑'s grid only: the run is not continuous on the finer grid"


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
