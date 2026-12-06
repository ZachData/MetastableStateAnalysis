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
3. Numeric: at n = 2000 (Phase 10's four two-sided callers use N_PERMUTATIONS = 2000) the
   pooled centre never lowers p, and the shift (new - old) is printed per null shape (normal,
   exponential, two-component mixture; 2000 nulls each): its mean, its mean where old p is in
   [0.03, 0.07], and its largest value seen. A largest value SEEN, not a bound: a skewed null
   moves the median further when the observation joins it.
4. Not a check, a property to know: this p measures distance from the median, so on a skewed or
   bimodal null only the long tail can reject (an observation below every draw of an
   exponential null gets p ≈ 0.25); doubling the smaller one-sided p is the other common
   two-sided statistic. Choose between them before a two-sided claim registers.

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
    shapes = {
        "normal": lambda k: gen.standard_normal(k),
        "exponential": lambda k: gen.exponential(size=k),
        "mixture": lambda k: np.where(gen.random(k) < 0.8, gen.standard_normal(k),
                                      4.0 + gen.standard_normal(k)),
    }
    for name, draw in shapes.items():
        deltas, near = [], []
        for _ in range(2000):
            z = draw(2001)
            obs, f = z[0], z[1:]
            old_p, new_p = ((np.sum(np.abs(f - c) >= abs(obs - c)) + 1) / 2001
                            for c in (np.median(f), np.median(z)))
            deltas.append(new_p - old_p)
            if 0.03 <= old_p <= 0.07:
                near.append(new_p - old_p)
        deltas = np.array(deltas)
        if deltas.min() < 0:
            print(f"FAIL 3: the pooled centre lowered p on a {name} null")
            ok = False
        print(f"3. n = 2000, {name}: mean shift {deltas.mean():.5f}, near 0.05 "
              f"{np.mean(near) if near else float('nan'):.5f} ({len(near)} nulls), "
              f"largest seen {deltas.max():.5f} ({deltas.max() * 2001:.0f} draws)")
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
