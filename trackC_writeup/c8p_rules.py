"""
trackC_writeup/c8p_rules.py — C8′ (ROADMAP §8 C8′ (a), (b); Blocked 186 (a)): the rules and their
constants, pure (no torch), pushed before any C8′ output (`design-C8p.md`).

**U1, (a) the late-overshoot control.** One arm, BKL:

| arm | start | moments | rate | states read by rule T |
|---|---|---|---|---|
| BKL | A0's step-256 weights | A0's rebuilt moments at 256 (as B_K, B_K↑) | 1e-3 on 257-288, ``C_LATE`` · 1e-3 on 289-304, then 1e-3 | 256 + C4′'s offsets ≤ 128 (to 384) |

``C_LATE`` is B_K↑'s accepted factor (U3's ``place.json``), so BKL is B_K↑'s overshoot moved 32 updates
later, onto a state B_K reaches with no transient. Through 288 it is B_K's recipe.

**H-late** (the manipulation check, before rule T is read): the overshoot moved BKL further than B_K
over the same 16 updates by more than BKL already differs from B_K at the overshoot's start:
``inc_L − inc_K > d_288``, where ``inc_X`` is the relative drift ‖θ_304 − θ_288‖ / ‖θ_288‖ of arm X
and ``d_288`` is ‖θ_L,288 − θ_K,288‖ / ‖θ_K,288‖. Beside (never read): ``inc_L`` over B_K↑'s first-16
increment ‖θ_272 − θ_256‖ / ‖θ_256‖, and BKL's drift from A0's 256 at 304 against B_P's at 272.

**R_late, at each gated τ, then over them** (tier 1):

| BKL by rule T (``c4pdf_rules.transient``) | reads |
|---|---|
| a transient at every gated τ | "not early: the same overshoot 32 updates later gives one too" |
| none at every gated τ | "early: the same overshoot 32 updates later gives none" |
| otherwise | "mixed: no label" |

"refused" if H-late fails or the gate is empty (the hole CodeRabbit found in ``c8_causal_rules.r_iv``,
fixed here). An onset at or before 288 (before the overshoot, where BKL is B_K's recipe) is reported
and labels "refused: an onset before the overshoot". Rule T's 16-update span: an onset after 368
cannot be seen.

**U2, (b) the collapse's depth** (`design-C8p.md` "U2's draft entry": yours to register or decline
before any KU of these arms is computed). On seven arms ``c8_stats measure`` never read, KU_min is
the least KL from the model's next-token distribution to C4's unigram table (U4's ``tables.npz``) over
the arm's states (``DEPTH_STATES``; branches over states > 256). Prediction: every arm with a
transient has KU_min < ``THETA``, every arm without has KU_min ≥ ``THETA``. ``THETA`` is the midpoint
of U4's gap: the largest transient arm's minimum (F⅒ 0.6122 at 72) and the smallest control's (A0
0.6846 at 128), from U4's ``stats_<arm>.json`` (hashes in ``U4_STATS``). An arm's label is "transient"
if rule T finds one at every gated τ, "none" if at none, and it is left out (beside) otherwise.

**R_depth:** "holds" if every labelled arm is on its side of THETA; "does not hold" if any is not;
"refused" if fewer than ``DEPTH_MIN_ARMS`` arms are labelled, or the gate is empty.
"""
from __future__ import annotations

import hashlib
from typing import Dict, Optional, Sequence

from trackA_force.a1a import REPO

BRANCH_FROM = 256
C_LATE = 1.5054                        # U3's place.json "accepted"; checked against it in c8p
LATE_FROM, LATE_SPAN = 288, 16         # the overshoot: updates 289 .. 304
LATE_TO = LATE_FROM + LATE_SPAN
LATE_UNTIL = 384
UP_AT = 272                            # B_K↑'s overshoot end (beside)

#: U4's minima, for THETA only (values copied from these files, sha256 first 12)
U4_STATS = {"F1": "b7f00149d8d6", "Fh": "06d35fd4dd22", "Ft": "139e20ae7a03", "BP": "eacb393a208b",
            "A0": "765d2b3591bc", "BO": "741cdd1a0e7f", "BK": "423ed36fb04a"}
U4_TRANSIENT_MAX = 0.6122404407696277  # Ft at 72
U4_CONTROL_MIN = 0.6846357725669675    # A0 at 128
THETA = (U4_TRANSIENT_MAX + U4_CONTROL_MIN) / 2   # 0.64844
DEPTH_ARMS = ("Fp", "A0p", "F1p", "Fw", "BKO", "BKup", "BO8")
DEPTH_MIN_ARMS = 5


class C8pRuleRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8p_rules.py").read_bytes()).hexdigest()[:12]


def late_rate_factor(s: int) -> float:
    """BKL's factor on 1e-3 at update ``s`` (the update that writes checkpoint s)."""
    if s <= BRANCH_FROM:
        raise C8pRuleRefused(f"update {s} is not after the branch")
    return C_LATE if LATE_FROM < s <= LATE_TO else 1.0


def h_late(inc_l: float, inc_k: float, d_288: float) -> dict:
    gap = inc_l - inc_k
    return {"inc_L": inc_l, "inc_K": inc_k, "d_288": d_288, "gap": gap, "pass": bool(gap > d_288)}


def r_late(present: Dict[str, bool], onsets: Dict[str, Optional[int]], h_pass: bool) -> str:
    if not present:
        raise C8pRuleRefused("no arm is gated: rule T has no τ to read")
    if not h_pass:
        return "refused"
    if any(o is not None and o <= LATE_FROM for o in onsets.values()):
        return "refused: an onset before the overshoot"
    if all(present.values()):
        return "not early: the same overshoot 32 updates later gives one too"
    if not any(present.values()):
        return "early: the same overshoot 32 updates later gives none"
    return "mixed: no label"


def arm_label(present: Dict[str, bool]) -> Optional[str]:
    if not present:
        raise C8pRuleRefused("no arm is gated")
    if all(present.values()):
        return "transient"
    if not any(present.values()):
        return "none"
    return None


def ku_min(per_step: Dict[int, float], states: Sequence[int]) -> dict:
    missing = [s for s in states if s not in per_step]
    if missing:
        raise C8pRuleRefused(f"KU missing at {missing[:5]}")
    s = min(states, key=lambda t: per_step[t])
    return {"KU_min": per_step[s], "at": s}


def r_depth(labels: Dict[str, Optional[str]], ku: Dict[str, float]) -> dict:
    used = {a: lab for a, lab in labels.items() if lab is not None}
    if len(used) < DEPTH_MIN_ARMS:
        return {"R_depth": "refused", "why": f"{len(used)} labelled arms < {DEPTH_MIN_ARMS}"}
    side = {a: (ku[a] < THETA) == (lab == "transient") for a, lab in used.items()}
    return {"R_depth": "holds" if all(side.values()) else "does not hold", "theta": THETA,
            "on_side": side, "left_out": sorted(set(labels) - set(used))}
