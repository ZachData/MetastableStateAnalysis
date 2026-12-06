"""S4′: the Shortformer score's exact content / position split (`trackS_subspace/design-S4p.md`).

WHY THIS EXISTS
---------------
B7′ (c′) left open whether a self pair kept across depth above the next head's offset profile is
content or two heads sharing a positional preference (`trackB_circuit/status-B.md` "B7′ (c′) on one
page"). In 410m (rotary) position and content are mixed inside every score. The toys S4′ trains
use Shortformer positions (TransformerLens; `trackS_subspace/s4.py` `toy_forward`): W_pos is added
to the LayerNorm'd query and key inputs only, never to the residual stream or the values. S4′'s
U3 reads a head's **positional pattern**, softmax over j of the score's position-only part, and
calls a kept pair positional when the next head's positional pattern alone already puts its
partner at that offset. This check fixes, before any toy is read, that the split is exact and
which terms the positional pattern keeps.

WHAT IT SHOWS
-------------
With q_i = (h_i + p_i) W_Q + b_Q and k_j = (h_j + p_j) W_K + b_K (h = LN'd residual, p = W_pos row,
row vectors), M = W_Q W_Kᵀ, the score s_ij = q_i · k_j / √d_head is

1. **an exact sum of four bilinear parts and four bias parts**:
   s_ij √d = h_i M h_jᵀ + h_i M p_jᵀ + p_i M h_jᵀ + p_i M p_jᵀ
            + (h_i + p_i) W_Q b_Kᵀ + b_Q W_Kᵀ (h_j + p_j)ᵀ + b_Q b_Kᵀ.
   Checked symbolically on d = 2, d_head = 2 with free symbols (every entry independent).
2. **Row-constant parts drop from the pattern.** (h_i + p_i) W_Q b_Kᵀ and b_Q b_Kᵀ do not depend on
   j, and softmax over j is invariant to a per-row shift, so the pattern is fixed by
   C_ij = h_i M h_jᵀ + b_Q W_Kᵀ h_jᵀ (content), X_ij = h_i M p_jᵀ + p_i M h_jᵀ (cross) and
   P_ij = p_i M p_jᵀ + b_Q W_Kᵀ p_jᵀ (position). Checked symbolically (the shift) and numerically
   (softmax of the full score equals softmax of C + X + P to 1e-12 on random draws).
3. **P does not depend on the input.** P_ij contains no h, so the positional pattern softmax_j(P_ij)
   (causal mask) is the same for every prompt at a given checkpoint: a property of the head.

WHAT IT DOES NOT SHOW
---------------------
- That softmax(P) predicts the pattern's argmax: softmax is not additive, so a pair can be
  positional in P and still be moved by C + X. U3 reads that as data (agreement of argmax), it is
  not a theorem.
- Anything for rotary (410m): there position multiplies content inside q · k, and no additive
  split of this kind exists. (c′)'s question is answered on the toys only.
- That the cross term X is "content" or "position": U3 reports it apart.

Run: `python tools/math_checks/s4p_shortformer_split.py`
"""

from __future__ import annotations

import numpy as np
import sympy as sp


def _mat(name: str, r: int, c: int) -> sp.Matrix:
    return sp.Matrix(r, c, lambda i, j: sp.Symbol(f"{name}{i}{j}"))


def check_split() -> None:
    d, e = 2, 2
    hi, hj, pi, pj = (_mat(n, 1, d) for n in ("hi", "hj", "pi", "pj"))
    WQ, WK = _mat("WQ", d, e), _mat("WK", d, e)
    bQ, bK = _mat("bQ", 1, e), _mat("bK", 1, e)
    q = (hi + pi) * WQ + bQ
    k = (hj + pj) * WK + bK
    full = (q * k.T)[0, 0]
    M = WQ * WK.T
    parts = (hi * M * hj.T + hi * M * pj.T + pi * M * hj.T + pi * M * pj.T
             + (hi + pi) * WQ * bK.T + bQ * WK.T * (hj + pj).T + bQ * bK.T)[0, 0]
    assert sp.expand(full - parts) == 0, "fact 1: the split is not exact"
    # fact 2: the j-independent parts
    row_const = ((hi + pi) * WQ * bK.T + bQ * bK.T)[0, 0]
    for s in list(hj) + list(pj):
        assert sp.diff(row_const, s) == 0, "fact 2: a dropped part depends on j"
    C = (hi * M * hj.T + bQ * WK.T * hj.T)[0, 0]
    X = (hi * M * pj.T + pi * M * hj.T)[0, 0]
    P = (pi * M * pj.T + bQ * WK.T * pj.T)[0, 0]
    assert sp.expand(full - row_const - C - X - P) == 0, "fact 2: C + X + P + row const != score"
    # fact 3: P has no h
    assert not ({*hi, *hj} & P.free_symbols), "fact 3: P depends on the input"
    print("facts 1-3 symbolic: pass")


def _softmax_causal(s: np.ndarray) -> np.ndarray:
    n = s.shape[0]
    s = np.where(np.tril(np.ones((n, n), bool)), s, -np.inf)
    s = s - s.max(1, keepdims=True)
    a = np.exp(s)
    return a / a.sum(1, keepdims=True)


def check_numeric(seed: int = 0, n: int = 12, d: int = 16, e: int = 4, draws: int = 20) -> None:
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(draws):
        h, p = rng.normal(size=(n, d)), rng.normal(size=(n, d))
        WQ, WK = rng.normal(size=(d, e)), rng.normal(size=(d, e))
        bQ, bK = rng.normal(size=e), rng.normal(size=e)
        q, k = (h + p) @ WQ + bQ, (h + p) @ WK + bK
        full = q @ k.T / np.sqrt(e)
        M = WQ @ WK.T
        C = h @ M @ h.T + np.outer(np.ones(n), h @ (WK @ bQ))
        X = h @ M @ p.T + p @ M @ h.T
        P = p @ M @ p.T + np.outer(np.ones(n), p @ (WK @ bQ))
        worst = max(worst, float(np.abs(_softmax_causal(full)
                                        - _softmax_causal((C + X + P) / np.sqrt(e))).max()))
    assert worst < 1e-12, f"fact 2 numeric: {worst}"
    print(f"fact 2 numeric ({draws} draws): max |Δ pattern| = {worst:.1e}: pass")


if __name__ == "__main__":
    check_split()
    check_numeric()
