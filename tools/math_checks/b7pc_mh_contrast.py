"""B7′ (c): the stratified kept-against-switched contrast of a partner class
(`trackB_circuit/design-B7pc.md` "The statistics").

WHY THIS EXISTS
---------------
B7′ (c) asks whether a partner class (previous token, duplicate, induction, same word, delimiter,
other) is kept from layer l to l + 1 more often than it is switched. Heads differ both in how
often they keep a partner and in which classes they point at, so a pooled share can separate kept
from switched when no head prefers any class. The design uses the Mantel–Haenszel risk difference
over strata (cell, head, prompt). This check fixes, before any row is read, that its numerator is
zero in expectation under the type-blind null, and that the pooled difference is not.

WHAT IT SHOWS
-------------
1. **The MH numerator is unbiased under the type-blind null.** In a stratum of N rows, t of class
   T, with n₁ of the N chosen kept uniformly at random (hypergeometric), E[a] = n₁ t / N and
   E[b] = n₀ t / N, so E[a·n₀ − b·n₁] = 0 exactly; summed over strata, still 0.
2. **The pooled difference is biased under the same null (Simpson).** Two strata, type-blind in
   each: stratum 1 keeps 90 % of its rows and 80 % of them are class T; stratum 2 keeps 10 % and
   20 % are class T. Pooled, T's share among kept minus among switched is 0.48, though in each
   stratum it is 0 in expectation.
3. **With one stratum the MH difference is the plain difference** a/n₁ − b/n₀.
4. **The exact variance of a stratum's numerator under the null** is
   Var(a·n₀ − b·n₁) = n₁ n₀ t (N − t) / (N − 1) (hypergeometric, enumerated at N = 12), so a stratum with N = 1 or with every row of
   one class contributes nothing; the read's "too few" rule (Σ (a + b) < 50) is about the class's
   rows, not this.

5. **The class contrasts at a step sum to zero exactly.** Σ_T a_T = n₁ and Σ_T b_T = n₀ in every
   stratum, so Σ_T (a_T n₀ − b_T n₁) = 0 and Σ_T D_T = 0: the contrasts split one difference across
   classes and are read together, not as independent questions (`/challenge-pr` on #458, finding 2).

WHAT IT DOES NOT SHOW
---------------------
- That the prompt bootstrap's interval holds its level at 7 prompts with dependent strata (the
  same row i enters several head pairs): that is the gate's GN arm, measured, not derived.
- Anything about the real rows: no data is read here.
- That the Wallenius plant of GE reaches its nominal log-odds in small strata (the gate records
  the realised share difference beside).

Run: `python tools/math_checks/b7pc_mh_contrast.py`
"""

from __future__ import annotations

import sympy as sp


def check_unbiased() -> None:
    N, t, n1 = sp.symbols("N t n1", positive=True)
    n0 = N - n1
    Ea = n1 * t / N                                   # hypergeometric mean, kept of class T
    Eb = n0 * t / N                                   # switched of class T = t − a
    assert sp.simplify(Ea + Eb - t) == 0
    assert sp.simplify(Ea * n0 - Eb * n1) == 0
    print("1. E[a n0 - b n1] = 0 under the type-blind null: ok")


def check_simpson() -> None:
    R = sp.Rational
    strata = [(1000, R(9, 10), R(8, 10)), (1000, R(1, 10), R(2, 10))]   # N, keep rate, share T
    A = B = K = S = 0
    num = den = 0
    for N, p, s in strata:
        n1, n0 = N * p, N * (1 - p)
        a, b = n1 * s, n0 * s                         # expected counts, type-blind within stratum
        A, B, K, S = A + a, B + b, K + n1, S + n0
        num += (a * n0 - b * n1) / N
        den += n1 * n0 / N
    pooled = A / K - B / S
    assert num == 0, num
    assert pooled == R(12, 25), pooled
    print(f"2. pooled difference {pooled} (= {float(pooled):.2f}), MH numerator {num}: ok")


def check_one_stratum() -> None:
    a, b, n1, n0 = sp.symbols("a b n1 n0", positive=True)
    N = n1 + n0
    mh = ((a * n0 - b * n1) / N) / (n1 * n0 / N)
    assert sp.simplify(mh - (a / n1 - b / n0)) == 0
    print("3. one stratum: MH = a/n1 - b/n0: ok")


def check_variance() -> None:
    # Var(a) for a ~ Hypergeometric(N, t, n1); the numerator a n0 - b n1 = a N - n1 t.
    N, t, n1 = 12, 5, 7
    from itertools import combinations
    rows = [1] * t + [0] * (N - t)
    vals = []
    for kept in combinations(range(N), n1):
        a = sum(rows[i] for i in kept)
        vals.append(sp.Integer(a * N - n1 * t))
    m = sum(vals) / len(vals)
    v = sum((x - m) ** 2 for x in vals) / len(vals)
    n0 = N - n1
    closed = sp.Rational(N ** 2) * n1 * n0 * t * (N - t) / (N ** 2 * (N - 1))
    assert m == 0 and v == closed, (m, v, closed)
    print(f"4. exact null variance of the numerator at N={N}, t={t}, n1={n1}: {v} = closed form: ok")


def check_sum_zero() -> None:
    K = 7
    a = sp.symbols(f"a0:{K}", nonnegative=True)
    b = sp.symbols(f"b0:{K}", nonnegative=True)
    n1, n0 = sum(a), sum(b)
    N = n1 + n0
    assert sp.simplify(sum((a[k] * n0 - b[k] * n1) / N for k in range(K))) == 0
    print("5. the 7 class numerators sum to 0 in a stratum (so the D_T at a step sum to 0): ok")


if __name__ == "__main__":
    check_unbiased()
    check_simpson()
    check_one_stratum()
    check_variance()
    check_sum_zero()
