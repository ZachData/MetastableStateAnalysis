"""`core.nulls.p_from_null(alternative="two-sided")`: which centre keeps (k+1)/(n+1) valid.

`/challenge-pr` on #434 (2026-12-03) found the two-sided p centred on the median of the n
draws alone. The fix centres on the median of the n draws together with the observation.

Checks (exact, rational arithmetic, unless marked numeric):

1. Pooled centre is valid, conditionally on the pooled sample. Under H0 the observation is
   exchangeable with the draws, so given the pooled multiset of n + 1 values each one is the
   observation with probability 1/(n+1). With a centre that is a symmetric function of the
   pooled set (its median), the distances |z_j - m| are fixed given the set, and the p of
   whichever value is the observation is (rank of its distance from the top)/(n+1) with ties
   counted against it. So #{j : p_j <= k/(n+1)} <= k for every k: checked exhaustively on
   400 random pooled sets of distinct integers at each n = 1..9.
2. Draws-only centre is not: on the same sets, some set and k have #{j : p_j <= k/(n+1)} > k
   (a counterexample is printed). Its centre moves with which value is held out.
3. Numeric: at n = 2000 (Phase 10's four two-sided callers use N_PERMUTATIONS = 2000) the two
   centres' p differ by at most a few draws' worth; the largest |delta p| over 2000 normal
   nulls is printed (expected <= ~5/2001).

What this does NOT prove: validity when the statistic is discrete and the observation ties draws
(ties are counted against the observation, which keeps p conservative, but the floor is then set
by the marginals: see `p_from_null`'s docstring); that a caller's null is exchangeable with its
observation (that is the permutation design's claim, not this function's); anything about power.
"""

from fractions import Fraction
import random
import statistics

import numpy as np


def _p(obs, draws, pooled: bool) -> Fraction:
    pool = list(draws) + [obs] if pooled else list(draws)
    c = Fraction(statistics.median(sorted(pool)))
    d_obs = abs(Fraction(obs) - c)
    k = sum(1 for x in draws if abs(Fraction(x) - c) >= d_obs)
    return Fraction(k + 1, len(draws) + 1)


def _valid_on(pool, pooled: bool):
    """Return None if valid on this pooled set, else (k, count) for the first violation."""
    n1 = len(pool)
    ps = [_p(pool[j], pool[:j] + pool[j + 1:], pooled) for j in range(n1)]
    for k in range(1, n1 + 1):
        count = sum(1 for p in ps if p <= Fraction(k, n1))
        if count > k:
            return k, count
    return None


def main() -> int:
    rng = random.Random(0)
    ok = True
    counter = None
    for n in range(1, 10):
        for _ in range(400):
            pool = rng.sample(range(-1000, 1000), n + 1)
            if _valid_on(pool, pooled=True) is not None:
                print(f"FAIL 1: pooled centre invalid on {pool}")
                ok = False
            bad = _valid_on(pool, pooled=False)
            if bad is not None and counter is None:
                counter = (pool, bad)
    print("1. pooled centre: valid on every set, n = 1..9" if ok else "1. FAILED")
    if counter is None:
        print("FAIL 2: no counterexample for the draws-only centre")
        ok = False
    else:
        pool, (k, count) = counter
        print(f"2. draws-only centre: pooled set {pool}: {count} of {len(pool)} "
              f"choices give p <= {k}/{len(pool)} (valid needs <= {k})")

    gen = np.random.default_rng(0)
    worst = 0.0
    for _ in range(2000):
        z = gen.standard_normal(2001)
        obs, f = z[0], z[1:]
        out = []
        for c in (np.median(f), np.median(z)):
            out.append((np.sum(np.abs(f - c) >= abs(obs - c)) + 1) / 2001)
        worst = max(worst, abs(out[0] - out[1]))
    print(f"3. numeric, n = 2000: max |delta p| = {worst:.5f} ({worst * 2001:.0f} draws)")
    if worst > 10 / 2001:
        print("FAIL 3: shift larger than expected")
        ok = False
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
