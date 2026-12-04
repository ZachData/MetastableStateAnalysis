"""P-I5's control: its per-pair displacement never exceeds the real arm's (draft-P-I5-L0H3.md).

`p7_motifs/p_i5_ablation.py` reads |d(q, k) after − d(q, k) clean| on matched pairs, where
d is a distance between two positions' residuals right after the ablated block. In the
head's d_head-dim slice (before W_O), with clean outputs o_q, o_k and the head mean m:

- real arm (mean ablation): o -> m at both positions; the pair's relative displacement is
  (m - o_q) - (m - o_k) = o_k - o_q, norm |o_q - o_k|.
- control arm: o -> o + r |m - o| with ONE unit direction r for every position; the relative
  displacement is r (|m - o_q| - |m - o_k|), norm ||m - o_q| - |m - o_k||.

Checks (sympy exact, plus a numeric sweep):

1. ||m - o_q| - |m - o_k|| <= |o_q - o_k| (reverse triangle inequality), equality iff
   m - o_q and m - o_k are parallel and same-directed. Shown exactly in 2-D coordinates
   (squared form: (|a| - |b|)^2 <= |a - b|^2  <=>  <a, b> <= |a||b|, Cauchy-Schwarz).
2. Numeric, d_head = 64, 10^4 random (m, o_q, o_k) drawn iid N(0, I): the ratio
   control / real has median 0.075, max 0.42 (seed 0), never above 1.
3. By the triangle inequality the change in a pair's distance is at most the norm of the
   pair's relative displacement after W_O, so the control's bound is the smaller one
   whenever W_O acts alike on the two directions.

What this does NOT prove: that the real arm's |delta d| exceeds the control's on every pair
(a bound is not the value; W_O is not an isometry and r is isotropic while o_k - o_q lies in
the head's output subspace), nor that this is why L4H6 and L5H3 passed in PROJECT.md §3.33.
It shows that the control is not matched to the real arm on the quantity the readout sees.
"""

import numpy as np
import sympy as sp


def main() -> int:
    ok = True
    a1, a2, b1, b2 = sp.symbols("a1 a2 b1 b2", real=True)
    na = sp.sqrt(a1**2 + a2**2)
    nb = sp.sqrt(b1**2 + b2**2)
    # (|a| - |b|)^2 - |a - b|^2 = 2 (<a, b> - |a||b|)
    gap = sp.expand((na - nb) ** 2 - ((a1 - b1) ** 2 + (a2 - b2) ** 2))
    target = sp.expand(2 * (a1 * b1 + a2 * b2 - na * nb))
    c1 = sp.simplify(gap - target) == 0
    print(f"1. (|a|-|b|)^2 - |a-b|^2 == 2(<a,b> - |a||b|): {c1}")
    ok &= c1
    # Cauchy-Schwarz in 2-D: |a|^2|b|^2 - <a,b>^2 is a perfect square
    cs = sp.factor(sp.expand(na**2 * nb**2 - (a1 * b1 + a2 * b2) ** 2))
    c1b = sp.simplify(cs - (a1 * b2 - a2 * b1) ** 2) == 0
    print(f"   |a|^2|b|^2 - <a,b>^2 == (a1 b2 - a2 b1)^2 >= 0: {c1b}")
    ok &= c1b

    rng = np.random.default_rng(0)
    m, oq, ok_ = (rng.standard_normal((10_000, 64)) for _ in range(3))
    real = np.linalg.norm(oq - ok_, axis=1)
    ctrl = np.abs(np.linalg.norm(m - oq, axis=1) - np.linalg.norm(m - ok_, axis=1))
    ratio = ctrl / real
    c2 = bool(ratio.max() <= 1 + 1e-12)
    print(f"2. control/real: median {np.median(ratio):.3f}, max {ratio.max():.3f}, never > 1: {c2}")
    ok &= c2
    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
