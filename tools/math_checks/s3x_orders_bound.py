"""C8′ (s3x): the chance that a candidate "orders" six states under the amended rule |ρ_s| ≥ 0.9
(`trackC_writeup/design-C8ps3x.md` "Stage 1"; the user's amendment, Blocked 255 (b), 2026-12-20).

WHY THIS EXISTS
---------------
The proposal's rule was ρ_s = ±1 over six states (chance ≤ 3 × 2/720 ≈ 0.008 for three candidates). The user loosened
it to |ρ_s| ≥ 0.9 before anything was computed. The design quotes the new bound as 3 × 12/720 = 0.05; this check
enumerates S_6 exactly (Spearman's ρ_s = 1 − 6 Σ d² / (n (n² − 1)), no ties).

WHAT IT SHOWS
-------------
1. Σ d² is always even, so ρ_s takes the values 1 − Σd²/35 on n = 6; the largest below 1 is 1 − 2/35 = 33/35 ≈ 0.943
   (one adjacent swap), the next 1 − 4/35 = 31/35 ≈ 0.886 (two disjoint adjacent swaps, or one 3-cycle of neighbours).
2. Exactly 6 permutations have ρ_s ≥ 0.9 (identity + 5 adjacent swaps), and 6 have ρ_s ≤ −0.9: 12 of 720.
3. Under exchangeability, per candidate P(|ρ_s| ≥ 0.9) = 12/720 = 1/60; the union bound over three candidates is
   3/60 = 0.05 (and |ρ_s| = 1 alone: 2/720, union 0.0083, the proposal's).
4. For reference, |ρ_s| ≥ 0.8 (the option not taken): the count and its bound are printed.

WHAT IT DOES NOT PROVE
----------------------
- That the six S values are exchangeable with a candidate: they are known before the candidates are computed, and
  the candidates were chosen with (s3t)/(s3w)'s readings in mind, so the bound is a description, not a p-value
  (the design says Stage 1 is description for this reason).
- Anything about ties: if a candidate ties two states, Spearman's ρ with average ranks is not covered here.
- The joint probability of the three candidates (they are correlated: K3 is built from K1 and K2's numerators), so
  0.05 is a union bound, not the chance.
"""

from itertools import permutations

import sympy as sp

n = 6
denom = n * (n**2 - 1)  # 210
rhos = []
for p in permutations(range(n)):
    d2 = sum((i - p[i]) ** 2 for i in range(n))
    assert d2 % 2 == 0
    rhos.append(sp.Rational(1) - sp.Rational(6 * d2, denom))

assert len(rhos) == 720
vals = sorted(set(rhos), reverse=True)
assert vals[0] == 1 and vals[1] == sp.Rational(33, 35) and vals[2] == sp.Rational(31, 35), vals[:3]

hi = sum(1 for r in rhos if r >= sp.Rational(9, 10))
lo = sum(1 for r in rhos if r <= -sp.Rational(9, 10))
assert hi == 6 and lo == 6, (hi, lo)
per = sp.Rational(hi + lo, 720)
assert per == sp.Rational(1, 60)
assert 3 * per == sp.Rational(1, 20)

strict = sp.Rational(sum(1 for r in rhos if abs(r) == 1), 720)
assert strict == sp.Rational(2, 720)

c08 = sum(1 for r in rhos if abs(r) >= sp.Rational(8, 10))
print(f"|rho|>=0.9: {hi + lo}/720 per candidate, union over 3 = {3 * per} ({float(3 * per):.4f})")
print(f"|rho|=1:    {strict * 720}/720, union over 3 = {float(3 * strict):.4f}")
print(f"|rho|>=0.8: {c08}/720, union over 3 = {float(3 * sp.Rational(c08, 720)):.4f}")
print("ok")
