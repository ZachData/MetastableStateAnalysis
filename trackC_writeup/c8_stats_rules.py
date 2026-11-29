"""
trackC_writeup/c8_stats_rules.py — C8 U4, candidate (v): the rule and its constants, pure (no torch),
pushed before any (v) output (`design-C8.md` "U4"; "U4 as frozen"). Tier 1 (D4 (a) drafts entries
for U2 and U3 only).

**Measures, per saved state** (`c8_stats measure`), on C4's held-out rows ``EVAL_ROWS`` (no arm trains
on them), every prediction (``EVAL_N × 2048``), float32, eager:

- **KU** = mean over predictions of KL(u ‖ p_θ(·|context)), u the corpus's unigram over targets;
- **KB** = mean over predictions whose input token has a bigram row of KL(b(·|x_t) ‖ p_θ(·|context)),
  b the corpus's bigram rows (no smoothing: the sum runs over b's support, p_θ is a softmax);
- beside: the loss at in-context repeats (target seen earlier in the row) and elsewhere (Edelman
  et al.'s in-context stages), and er_mid on v1's 7 prompts (`c4_beside.stats_of`, `summarise`).

KL(table ‖ model) needs no smoothing; the direction is placed here before any value.

**Tables** (`c8_stats tables`): from C4's iterations 0 .. ``TABLE_ITERS`` − 1 (every arm on C4's
order has read them by its 64th update; the branches' A0 read them before 256). A deviation from the
design's "built from the rows the arm has seen", which would give one table per state: corpus
unigram and bigram frequencies settle within the first batches, and one table keeps the arms
comparable.

**The collapse date t_c** per arm: er_mid's first minimum over the arm's states before its window
(on a branch, over states ≥ 257, so it is the restart's collapse, not A0's).

**The lean to break (ROADMAP C8 (v)), per transient arm (F¹, F½, F⅒, B_P) and gated τ**, with the
window (lo, hi] from U1's reference (`data/trackC/c8/2026-11-27-u1/reference.json`):

- **V-a, "the collapse is the corpus-unigram stage":** the argmin of KU over the same states as t_c
  lies within ``NEAR`` saved states of t_c.
- **V-b, "the transient is the move away from it":** KU(hi) > KU(lo′) and KB(hi) < KB(lo′), where lo′
  is the last saved state ≤ lo.

An arm reads "held" if V-a and V-b hold; the lean is **"held"** if every transient arm reads held at
every gated τ, else **"broken"** (the per-arm cells are kept). The controls A0, B_O, B_K are beside
(the same series, no label). B_P's re-approach (KU falling over its first 32 updates) is part of V-a
on B_P.
"""
from __future__ import annotations

import hashlib
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from trackA_force.a1a import REPO

N_ROWS = 4000 * 1024
EVAL_N = 8                             # placed on cost (the bigram sum's support), before any value
EVAL_ROWS = (N_ROWS, N_ROWS + EVAL_N)  # c4_train.HELD_OUT's first 8 rows
TABLE_ITERS = 64
NEAR = 1                               # saved states
TRANSIENT_ARMS = ("F1", "Fh", "Ft", "BP")
CONTROL_ARMS = ("A0", "BO", "BK")
BRANCHES = ("BP", "BO", "BK")
BRANCH_FROM = 256


class C8StatsRuleRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8_stats_rules.py").read_bytes()).hexdigest()[:12]


def kl_unigram(logp: np.ndarray, u: np.ndarray) -> np.ndarray:
    """KL(u ‖ p) per row of log-probabilities ``logp`` (n, V)."""
    nz = u > 0
    return float(np.sum(u[nz] * np.log(u[nz]))) - logp @ u


def before(states: Sequence[int], lo: int, arm: str) -> list:
    """The states t_c and V-a range over: before the window (≤ lo), and on a branch after 256."""
    st = [s for s in states if s <= lo]
    if arm in BRANCHES:
        st = [s for s in st if s > BRANCH_FROM]
    if not st:
        raise C8StatsRuleRefused(f"{arm}: no state before {lo}")
    return st


def collapse(er: Dict[int, float], states: Sequence[int]) -> int:
    xs = [er[s] for s in states]
    return int(states[int(np.argmin(xs))])


def last_le(states: Sequence[int], t: int) -> int:
    c = [s for s in states if s <= t]
    if not c:
        raise C8StatsRuleRefused(f"no state ≤ {t}")
    return max(c)


def cell(ku: Dict[int, float], kb: Dict[int, float], er: Dict[int, float], states: Sequence[int],
         window: Tuple[int, int], arm: str) -> dict:
    lo, hi = window
    st = before(states, lo, arm)
    t_c = collapse(er, st)
    t_u = int(st[int(np.argmin([ku[s] for s in st]))])
    va = abs(st.index(t_u) - st.index(t_c)) <= NEAR
    lo_ = last_le(states, lo)
    if hi not in ku:
        raise C8StatsRuleRefused(f"{arm}: window end {hi} not a saved state")
    vb = bool(ku[hi] > ku[lo_] and kb[hi] < kb[lo_])
    return {"t_c": t_c, "ku_argmin": t_u, "V-a": bool(va), "lo_state": lo_, "hi": hi,
            "KU": [ku[lo_], ku[hi]], "KB": [kb[lo_], kb[hi]], "V-b": vb, "label": "held" if va and vb else "broken"}


def lean(cells: Dict[str, Dict[str, dict]]) -> str:
    """``cells[tau][arm]``: held only if every transient arm at every gated τ reads held."""
    labels = [c["label"] for d in cells.values() for c in d.values()]
    if not labels:
        raise C8StatsRuleRefused("no cell")
    return "held" if all(x == "held" for x in labels) else "broken"
