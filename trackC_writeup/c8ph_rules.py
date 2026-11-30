"""
trackC_writeup/c8ph_rules.py — C8′ (h) (ROADMAP §8 C8′ (h); STATE Blocked 188 (a), taken by Claude on
the user's "do the next 3 items"): the rules and their constants, pure (no torch), pushed before any
(h) output (`design-C8ph.md`).

**The question.** C8′ U1 found that B_K↑'s 1.51× overshoot with kept moments gives a transient at
257–272 and none at 289–304 (BKL). BKL's 16-update increment (0.1553) is smaller than B_K↑'s (0.1695),
so "late" was not told from "a little smaller". (h) runs the one arm that tells them apart, and
re-runs B_K↑ with a save at every update to see its KU between saves.

| arm | start | moments | rate | saves | read by |
|---|---|---|---|---|---|
| BKM | A0's step-256 weights | A0's rebuilt moments at 256 (as B_K, B_K↑, BKL) | c_M · 1e-3 on 257–272, then 1e-3 | ``T_STATES`` ∪ ``DENSE`` | rule T on ``T_STATES`` (B_K↑'s grid) |
| BKD | the same | the same | ``C_UP`` · 1e-3 on 257–272, then 1e-3 to 384 (B_K↑'s recipe) | ``T_STATES`` ∪ ``DENSE`` | KU on ``DENSE``; rule T on ``T_STATES`` → R_rep |

**Placement of c_M** (before any record): trials of 16 updates; the only number read is the trial's
drift at 272 from A0's 256 file, ``‖θ_272 − θ_256‖ / ‖θ_256‖``. Target ``TARGET``: BKL's absolute
288 → 304 step over A0's ‖θ_256‖ (0.16109; over BKL's own ‖θ_288‖ it is U1's 0.15529), so the two
steps are equal in parameter distance (`/challenge-pr` on #397, finding 1). Tolerance ``TOL`` =
``TOL_FRAC`` × (``INC_UP`` − ``INC_K``), U3's fraction (U3 took it of B_P − B_K, within 3.8e-4 of
this gap). First guess: the secant through U3's two trials that
bracket the target; then the secant on this placement's last two trials (the first trial against
U3's nearer bracketing trial). At most ``MAX_TRIALS``; c in ``C_BOUNDS``.

**H-size** (a guard, before rule T is read): BKM's drift at 272, re-measured from the saved files,
is within ``TOL`` of ``TARGET``. It re-measures what placement accepted, so it guards against reading
the wrong file; it is not a test. Beside (never read): its extra over B_K in the same span
(BKL's was 0.0414, B_K↑'s 0.0536) and its share of ``INC_UP``.

**R_size, at each gated τ, then over them** (tier 1):

| BKM by rule T (``c4pdf_rules.transient``) | reads |
|---|---|
| a transient at every gated τ | "timing: an overshoot of BKL's size right after the branch gives one" |
| none at every gated τ | "size: an overshoot of BKL's size gives none right after the branch either" |
| otherwise | "mixed: no label" |

"refused" if H-size fails; an onset at the branch state (256, A0's own) refuses; an empty gate
raises. Rule T's 16-update span: an onset after 368 cannot be seen.

**R_rep** (`/challenge-pr` on #397, finding 3): BKD by rule T on B_K↑'s grid: "replicates" (a
transient at every gated τ), "does not replicate" (none), "partly". The final R_size
(``qualify``) carries a caveat unless BKD replicates, since "timing" and "size" are both read
against B_K↑'s transient, which is one run.

**H-rep** (BKD's manipulation check, before its KU is read): BKD at 272 is within ``REP_FRAC`` ×
(``INC_UP`` − ``INC_K``) of B_K↑'s saved 272 (relative distance), i.e. the re-run is closer to B_K↑
than a tenth of what B_K↑'s overshoot adds over B_K. Beside: KU at B_K↑'s saved states, BKD vs U2.

**R_dense** (tier 1; P-SCH11 is scored and is not re-scored by it): BKD's least KU over updates
257–272 (the branch state 256 is A0's and is not a branch state, as in P-SCH11). "below θ between
saves" if it is < ``THETA`` (P-SCH11's 0.64844), else "not below θ at any update 257–272";
"refused" if H-rep fails or a state is missing.
"""
from __future__ import annotations

import hashlib
from typing import Dict, Optional, Sequence, Tuple

from trackA_force.a1a import REPO
from trackC_writeup import c4pdf_rules as rl
from trackC_writeup import c8p_rules as r8p

BRANCH_FROM = 256
UP_AT = 272                              # the overshoot: updates 257 .. 272
UNTIL = 384
C_UP = 1.5054                            # B_K↑'s accepted factor (U3 place.json); checked in c8ph

#: placement inputs, copied from these files (sha256 first 12, checked in c8ph)
U1F_HCHECK = "85ea6259ae19"              # data/trackC/c8p/2026-11-30-u1f/hcheck.json
U3_PLACE = "de37f5b4d78b"                # data/trackC/c8/2026-11-29-u3/place.json
INC_L = 0.15528614165844287              # BKL's 288 -> 304 increment (hcheck "inc_L"), over ‖θ_L,288‖
INC_UP = 0.16954301132694385             # B_K↑'s drift at 272 from A0's 256 (place.json trial c = 1.5054)
INC_K = 0.11592275275358574              # B_K's drift at 272 (place.json "bk")
U3_TRIALS: Tuple[Tuple[float, float], ...] = ((1.0, INC_K), (1.4658, 0.16569265676448566), (C_UP, INC_UP))
#: the target, on placement's own scale (revised after `/challenge-pr` on #397, finding 1): BKL's absolute
#: step ‖θ_L,304 − θ_L,288‖ = 39.4919 over A0's ‖θ_256‖ = 245.1617, not over BKL's own ‖θ_288‖ = 254.3172
#: (3.7 % larger), so that BKM's 16-update step equals BKL's in parameter distance. Recomputed from the
#: checkpoints in c8ph (``check_target``) before any trial.
NORM_A0_256 = 245.1616745875937
NORM_L_288 = 254.31724476877784
STEP_L = 39.49194369734932
TARGET = STEP_L / NORM_A0_256            # 0.161085
TOL_FRAC = 0.05                          # U3's UP_TOL_FRAC, here on B_K↑ − B_K (U3's was B_P − B_K, 3.8e-4 apart)
TOL = TOL_FRAC * (INC_UP - INC_K)        # 0.00268
MAX_TRIALS = 4
C_BOUNDS = (1.0, C_UP)
REP_FRAC = 0.1
REP_TOL = REP_FRAC * (INC_UP - INC_K)    # 0.00536
THETA = r8p.THETA

DENSE = tuple(range(BRANCH_FROM, UP_AT + 1))
T_STATES = tuple(BRANCH_FROM + k for k in rl.OFFSETS if BRANCH_FROM + k <= UNTIL)


class C8phRuleRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8ph_rules.py").read_bytes()).hexdigest()[:12]


def saves(arm: str) -> Tuple[int, ...]:
    if arm in ("BKM", "BKD"):
        return tuple(sorted(set(T_STATES) | set(DENSE)))
    raise C8phRuleRefused(f"arm {arm}")


def until(arm: str) -> int:
    if arm not in ("BKM", "BKD"):
        raise C8phRuleRefused(f"arm {arm}")
    return UNTIL


def rate_factor(s: int, c: float) -> float:
    """The factor on 1e-3 at update ``s`` (the update that writes checkpoint s)."""
    if s <= BRANCH_FROM:
        raise C8phRuleRefused(f"update {s} is not after the branch")
    return c if s <= UP_AT else 1.0


def _secant(p0: Tuple[float, float], p1: Tuple[float, float], target: float) -> float:
    (c0, d0), (c1, d1) = p0, p1
    if d1 == d0:
        raise C8phRuleRefused(f"flat secant at c {c0}, {c1}")
    c = c1 + (target - d1) * (c1 - c0) / (d1 - d0)
    return float(min(max(c, C_BOUNDS[0]), C_BOUNDS[1]))


def first_guess(target: float = TARGET) -> float:
    pts = sorted(U3_TRIALS)
    for p0, p1 in zip(pts, pts[1:]):
        if p0[1] <= target <= p1[1]:
            return _secant(p0, p1, target)
    raise C8phRuleRefused(f"target {target} outside U3's trials")


def next_c(trials: Sequence[Tuple[float, float]], target: float = TARGET) -> float:
    """After one own trial: the secant against U3's nearer bracketing trial; after two: the last two."""
    if not trials:
        return first_guess(target)
    if len(trials) == 1:
        c1, d1 = trials[0]
        side = [p for p in U3_TRIALS if (p[1] - target) * (d1 - target) < 0]
        if not side:
            raise C8phRuleRefused(f"no U3 trial on the other side of {target} from {trials[0]}")
        p0 = min(side, key=lambda p: abs(p[0] - c1))
        return _secant(p0, (c1, d1), target)
    return _secant(tuple(trials[-2]), tuple(trials[-1]), target)


def accepted(d: float, target: float = TARGET) -> bool:
    return abs(d - target) <= TOL


def h_size(inc_m: float, inc_k_272: float) -> dict:
    """A guard that the file read is the accepted trial's (it re-measures what placement accepted)."""
    return {"inc_M": inc_m, "target": TARGET, "tol": TOL, "pass": bool(accepted(inc_m)),
            "beside": {"extra_over_BK": inc_m - inc_k_272, "BKL_extra_over_BK": 0.041413016096796026,
                       "BKup_extra_over_BK": INC_UP - INC_K, "share_of_inc_up": inc_m / INC_UP,
                       "BKL_relative_own_base": INC_L, "BKM_step_over_BKL_step": inc_m * NORM_A0_256 / STEP_L}}


def r_rep(present: Dict[str, bool]) -> str:
    """BKD, B_K↑'s recipe re-run, by rule T on B_K↑'s grid (`/challenge-pr` on #397, finding 3)."""
    if not present:
        raise C8phRuleRefused("no arm is gated")
    if all(present.values()):
        return "replicates: a transient at every gated τ, as B_K↑"
    if not any(present.values()):
        return "does not replicate: none at any gated τ"
    return "partly: a transient at some gated τ only"


def qualify(r_size_label: str, r_rep_label: str) -> str:
    """R_size stands only beside a B_K↑ that replicates; otherwise it is named with that caveat."""
    if r_size_label.startswith("refused") or r_rep_label.startswith("replicates"):
        return r_size_label
    return f"{r_size_label}; but B_K↑'s re-run {r_rep_label.split(':')[0]}, so the comparison is not read"


def h_rep(rep: float) -> dict:
    return {"BKD_vs_BKup_272": rep, "tol": REP_TOL, "pass": bool(rep <= REP_TOL)}


def r_size(present: Dict[str, bool], onsets: Dict[str, Optional[int]], h_pass: bool) -> str:
    if not present:
        raise C8phRuleRefused("no arm is gated: rule T has no τ to read")
    if not h_pass:
        return "refused"
    if any(o is not None and o <= BRANCH_FROM for o in onsets.values()):
        return "refused: an onset at the branch state"
    if all(present.values()):
        return "timing: an overshoot of BKL's size right after the branch gives one"
    if not any(present.values()):
        return "size: an overshoot of BKL's size gives none right after the branch either"
    return "mixed: no label"


def r_dense(ku: Dict[int, float], h_pass: bool, saved: Sequence[int] = ()) -> dict:
    states = [s for s in DENSE if s > BRANCH_FROM]
    missing = [s for s in states if s not in ku]
    if missing:
        return {"R_dense": "refused", "why": f"KU missing at {missing[:5]}"}
    if not h_pass:
        return {"R_dense": "refused", "why": "H-rep failed"}
    at = min(states, key=lambda s: ku[s])
    lab = "below θ between saves" if ku[at] < THETA else "not below θ at any update 257–272"
    sv = [s for s in saved if s in ku and s > BRANCH_FROM]
    beside = {"min_on_bkup_saved_states": min(ku[s] for s in sv) if sv else None,
              "min_at_a_bkup_saved_state": at in sv}
    return {"R_dense": lab, "KU_min": ku[at], "at": at, "theta": THETA, "beside": beside}
