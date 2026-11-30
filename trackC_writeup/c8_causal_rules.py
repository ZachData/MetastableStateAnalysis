"""
trackC_writeup/c8_causal_rules.py — C8 U3, candidate (iv) with (viii): the rule and its constants,
pure (no torch), pushed before any arm of U3 trained (`design-C8.md` "U3 as frozen"; Blocked 184 (a),
the user's).

The arms (`c8_causal`):

| arm | start | moments | rate | states read by rule T |
|---|---|---|---|---|
| Fw | seed 0's init | warmed: ``WARM_K`` updates at rate 0 on rows no arm trains on | 1e-3 flat | grid D ≤ 128 |
| BKup | A0's step-256 weights | A0's rebuilt moments at 256 (as B_K) | c · 1e-3 for updates 257-272, then 1e-3 | 256 + offsets ≤ 128 |
| BO8 | B_O's `resume.pt` at 512 | B_O's own at 512 | A0's (`lr_pythia`) | 256 + offsets to 512 (B_O's own files), grid D in (512, 1000] |

**Choices the design left open, placed here before any output:**

- The warm-up rows: iteration 4001's rows onward (``WARM_FROM``), ``WARM_K`` × 1024 of them. C4's arms
  read rows below ``N_ROWS``, H4 and U2's λ batch read ``HELD_OUT`` (from ``N_ROWS``, 64 rows), C4′ (c)'s
  permutation is inside ``N_ROWS``; ``check_rows`` asserts all three.
- **B_K↑'s tolerance (a deviation from the design, named before any B_K↑ update):** the design asked
  B_K↑'s drift at update 16 to reach B_P's "within the spread between B_P and B_P²". That spread is
  1.3e-8 (0.16991871 against 0.16991870; B_K and BK2 1.2e-5), so no rate factor can be placed to it.
  The tolerance is instead ``UP_TOL_FRAC`` of the gap between B_P and B_K there (0.05 × 0.054 = 0.0027).
- c is placed by secant on the drift at 272 alone (no record, no loss read), from c = 1 (B_K's own
  drift) and the linear guess, at most ``MAX_TRIALS`` 16-update trials; the trial that meets the
  tolerance is continued to 384 and is B_K↑.
- **H-w at s = 1 is not available** on F² (U2's F2), F¹ or F¹′: their grid D starts 0, 4, 8. H-w is
  read at s = 4; s = 1 is beside against C4's F, which saved it. At s = 4 the replicate spread is
  2.8e-8 (F¹ 0.08682541, F¹′ 0.08682539), so H-w tests only that the warm-up changed the first steps at
  all. The size of the change is beside (``rel_diff``).
- Rule T's span (16 updates) means an onset after 112 cannot be seen on F_w to 128, nor after 368 on
  B_K↑ to 384.

**The reading, at each gated τ (the design's table):**

| F_w | B_K↑ | reads |
|---|---|---|
| none | transient | large early steps, not fresh moments as such |
| transient | transient | large early steps at either state |
| none | none | fresh moments themselves |
| transient | none | the init and the trained state differ: no joint claim |

An arm whose check fails gives no reading, and the joint cell is then "no reading". (viii): B_O's
rule T over 256 → 1000, "transient" with its onset, or "none to 1000". **D5:** F_w runs on to 1000
only if H-w passes and it has no transient at any gated τ by 128.

**R_iv** (the draft entry's statement, `design-C8.md` "U3's draft entry"): "holds" if B_K↑ has a
transient at every gated τ; "does not hold" if it has none at some gated τ; "refused" if H-up fails.
"""
from __future__ import annotations

import hashlib
from typing import Dict, Optional, Sequence, Tuple

from trackA_force.a1a import REPO

ROW_BATCH = 1024                       # c4_train.BATCH (restated: no torch import here)
C4_HORIZON = 4000                      # c4_train.HORIZON
N_ROWS = C4_HORIZON * ROW_BATCH        # rows C4's arms read
HELD_OUT = (N_ROWS, N_ROWS + 64)       # c4_train.HELD_OUT
WARM_K = 64                            # the design's k
WARM_FROM = (C4_HORIZON + 1) * ROW_BATCH
WARM_ROWS = (WARM_FROM, WARM_FROM + WARM_K * ROW_BATCH)
BRANCH_FROM = 256
UP_SPAN = 16                           # B_K↑'s overshoot: updates 257 .. 272
UP_AT = BRANCH_FROM + UP_SPAN          # where its drift is placed
UP_TOL_FRAC = 0.05
MAX_TRIALS = 6
C_BOUNDS = (1.0, 4.0)
HW_STEPS = (4,)                        # read; 16, 48 beside (s = 1 is not saved on F², F¹, F¹′)
HW_BESIDE = (16, 48)
UP_SAME = (257, 260)                   # B_K↑ against B_K at updates 1, 4
FW_UNTIL, FW_D5_UNTIL, UP_UNTIL, BO_FROM, BO_UNTIL = 128, 1000, 384, 512, 1000

JOINT = {(False, True): "large early steps, not fresh moments as such",
         (True, True): "large early steps at either state",
         (False, False): "fresh moments themselves",
         (True, False): "the init and the trained state differ: no joint claim"}


class C8CausalRuleRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8_causal_rules.py").read_bytes()).hexdigest()[:12]


def check_rows(n_shard_rows: int) -> dict:
    lo, hi = WARM_ROWS
    out = {"warm_rows": [lo, hi], "below_n_rows": hi <= N_ROWS, "meets_held_out": lo < HELD_OUT[1] and HELD_OUT[0] < hi,
           "in_shard": hi <= n_shard_rows, "n_shard_rows": int(n_shard_rows)}
    out["pass"] = bool(lo >= N_ROWS and not out["meets_held_out"] and out["in_shard"])
    return out


def up_rate_factor(s: int, c: float) -> float:
    """B_K↑'s factor on 1e-3 at update ``s`` (the update that writes checkpoint s)."""
    return c if BRANCH_FROM < s <= UP_AT else 1.0


def up_tol(d_bp: float, d_bk: float) -> float:
    if not d_bp > d_bk:
        raise C8CausalRuleRefused(f"B_P's drift {d_bp} not over B_K's {d_bk}")
    return UP_TOL_FRAC * (d_bp - d_bk)


def next_c(trials: Sequence[Tuple[float, float]], target: float) -> float:
    """Secant on (c, drift at 272) pairs, the last two; clamped to C_BOUNDS."""
    if len(trials) < 2:
        raise C8CausalRuleRefused("the secant needs two points")
    (c0, d0), (c1, d1) = trials[-2], trials[-1]
    if d1 == d0:
        raise C8CausalRuleRefused(f"flat secant at c {c0}, {c1}")
    c = c1 + (target - d1) * (c1 - c0) / (d1 - d0)
    return float(min(max(c, C_BOUNDS[0]), C_BOUNDS[1]))


def first_guess(d_bp: float, d_bk: float) -> float:
    return float(min(max(d_bp / d_bk, C_BOUNDS[0]), C_BOUNDS[1]))


def hw(d_fw: Dict[int, float], d_f2: Dict[int, float], d_f1: Dict[int, float], d_f1r: Dict[int, float]) -> dict:
    """H-w: at s in HW_STEPS, |F_w − F²| over |F¹ − F¹′|; any s passes."""
    per = {}
    for s in HW_STEPS + HW_BESIDE:
        diff, spread = abs(d_fw[s] - d_f2[s]), abs(d_f1[s] - d_f1r[s])
        per[s] = {"Fw": d_fw[s], "F2": d_f2[s], "diff": diff, "spread": spread, "rel_diff": diff / d_f2[s],
                  "read": s in HW_STEPS}
    return {"per_s": per, "pass": any(per[s]["diff"] > per[s]["spread"] for s in HW_STEPS)}


def hup(d_up: Dict[int, float], d_bp: Dict[int, float], d_bk: Dict[int, float], d_bk2: Dict[int, float]) -> dict:
    """H-up: B_K↑'s drift at 272 within the tolerance of B_P's, and apart from B_K's at 257 or 260
    by more than B_K and BK2 are."""
    tol = up_tol(d_bp[UP_AT], d_bk[UP_AT])
    reach = abs(d_up[UP_AT] - d_bp[UP_AT])
    same = {s: {"diff": abs(d_up[s] - d_bk[s]), "spread": abs(d_bk[s] - d_bk2[s])} for s in UP_SAME}
    ok_same = any(v["diff"] > v["spread"] for v in same.values())
    return {"at": UP_AT, "up": d_up[UP_AT], "bp": d_bp[UP_AT], "bk": d_bk[UP_AT], "tol": tol, "reach": reach,
            "reach_ok": reach <= tol, "against_bk": same, "against_bk_ok": ok_same, "pass": bool(reach <= tol and ok_same)}


def joint(fw_present: Optional[bool], up_present: Optional[bool]) -> str:
    if fw_present is None or up_present is None:
        return "no reading"
    return JOINT[(bool(fw_present), bool(up_present))]


def r_iv(up_present: Dict[str, bool], hup_pass: bool) -> str:
    if not hup_pass:
        return "refused"
    return "holds" if all(up_present.values()) else "does not hold"


def viii_label(tr: dict) -> str:
    return f"transient, onset {tr['onset']}" if tr["present"] else "none to 1000"


def d5_runs(hw_pass: bool, fw_present: Dict[str, bool]) -> bool:
    return bool(hw_pass and not any(fw_present.values()))
