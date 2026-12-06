"""B7′ (c′): the per-pair positional chance E_r (`trackB_circuit/design-B7pcp.md`).

WHY THIS EXISTS
---------------
(c′) reads, per partner class, the kept share minus the chance that the next head's offset equals
the pair's own offset, estimated from the *other* rows of the same bin (B7's N0 over different
rows). This check fixes, before any real row is read, that E_r is unbiased for that chance under
the gate's null (the l + 1 offsets permuted across a bin's rows) and that including the row itself
would bias it upward when the pair is kept (B7 unit 1b's N0 defect).

WHAT IT SHOWS
-------------
1. **Unbiased under the permutation null.** In a bin of N rows with l offsets o_j and an l + 1
   multiset {o′_j} assigned by a uniformly random permutation, E[kept_r] = n(o_r)/N, where n(o)
   counts o in the multiset, and E[E_r] = n(o_r)/N too, with E_r over j ≠ r (all offsets valid).
   Checked by full enumeration of permutations on small bins.
2. **Including the row would move the chance with the row's own label.** Under the null the
   self-inclusive share is also n(o_r)/N (deterministic: the multiset is fixed), so the null alone
   does not separate them. Under persistence it does: E_r over j ≠ r does not depend on o′_r at
   all, while the self-inclusive share rises by 1/N when r is kept, so it would count a kept pair
   as its own chance (B7 unit 1b's N0, which rose with persistence). Checked by forcing r kept.
3. **The excess sums over pairs.** Σ_r (kept_r − E_r) has expectation 0 per bin under the null,
   so a class's X_T (a sum over its pairs) is 0 in expectation whatever its offset mix.

WHAT IT DOES NOT SHOW
---------------------
- Validity (offsets ≤ i − 1) is not enumerated here; the code test checks E_r against a brute
  force with validity on real-shaped bins.
- The jackknife's level on X_T: the gate's GP-N, measured.
- Anything about real rows.

Run: `python tools/math_checks/b7pcp_class_null.py`
"""

from __future__ import annotations

from fractions import Fraction
from itertools import permutations


def enumerate_bin(o, o2):
    N = len(o)
    perms = list(permutations(range(N)))
    out = []
    for r in range(N):
        kept = Fraction(sum(o2[p[r]] == o[r] for p in perms), len(perms))
        e_excl = Fraction(0)
        e_incl = Fraction(0)
        for p in perms:
            e_excl += Fraction(sum(o2[p[j]] == o[r] for j in range(N) if j != r), N - 1)
            e_incl += Fraction(sum(o2[p[j]] == o[r] for j in range(N)), N)
        out.append((kept, e_excl / len(perms), e_incl / len(perms)))
    return out


def main() -> None:
    bins = [([1, 1, 2, 3, 1], [1, 2, 2, 1, 5]), ([0, 1, 1, 4], [1, 1, 1, 0]), ([2, 2, 2], [2, 3, 2])]
    for o, o2 in bins:
        for kept, ex, inc in enumerate_bin(o, o2):
            assert kept == ex == inc, (o, o2, kept, ex, inc)
        tot = sum(k - e for k, e, _ in enumerate_bin(o, o2))
        assert tot == 0
    print("1. E_r (other rows) equals the kept probability under the permutation null: ok")
    # 2: one fixed assignment; force row 0 kept (o2[0] := o[0]) against not kept
    o, o2 = [1, 2, 2, 3], [2, 2, 3, 1]
    def shares(o2v, r=0):
        N = len(o)
        ex = Fraction(sum(o2v[j] == o[r] for j in range(N) if j != r), N - 1)
        inc = Fraction(sum(o2v[j] == o[r] for j in range(N)), N)
        return ex, inc
    ex0, inc0 = shares(o2)
    ex1, inc1 = shares([o[0]] + o2[1:])
    assert ex0 == ex1 and inc1 - inc0 == Fraction(1, len(o))
    print("2. forcing a row kept leaves E_r (other rows) unchanged and raises the self-inclusive share by 1/N: ok")
    print("3. Σ (kept − E) has expectation 0 per bin: ok")


if __name__ == "__main__":
    main()
