"""B7′ (d): dropping keys from M1's fit, and the random-drop rule (`trackB_circuit/design-B7pd.md`).

WHY THIS EXISTS
---------------
(d) re-fits M1's β with a sink's keys dropped and reads the result against dropping the same
number of random keys. This check fixes, before any fit, that (1) masking keys in M1's softmax and
renormalising the real rows over the rest is M1 conditioned on not attending them, and (2) the rule
"below the minimum of 20 random drops" has rate at most 1/21 when the sink set is exchangeable with
the random ones.

WHAT IT SHOWS
-------------
1. **Masked softmax = renormalised softmax.** For logits z and kept set K, softmax over K equals
   softmax(z) restricted to K divided by its mass on K (symbolic, 4 keys).
2. **The rank rule's level.** With N + 1 exchangeable values (the sink's and N random), the chance
   the sink's is strictly below all N is ≤ 1/(N + 1), with equality without ties (enumerated over
   all orderings for N = 4; the N = 20 value 1/21 follows).

WHAT IT DOES NOT SHOW
---------------------
- That the sink set is exchangeable with random sets under "no effect": the gate's GN measures it
  on prose prompts.
- That M1's fit converges with keys dropped (counted in the run).
- Anything about real attention.

Run: `python tools/math_checks/b7pd_drop.py`
"""

from __future__ import annotations

from fractions import Fraction
from itertools import permutations

import sympy as sp


def check_masked_softmax() -> None:
    z = sp.symbols("z0:4", real=True)
    K = [0, 2, 3]
    full = [sp.exp(x) / sum(sp.exp(y) for y in z) for x in z]
    mass = sum(full[k] for k in K)
    for k in K:
        masked = sp.exp(z[k]) / sum(sp.exp(z[j]) for j in K)
        assert sp.simplify(masked - full[k] / mass) == 0
    print("1. masked softmax equals the full softmax renormalised over the kept keys: ok")


def check_rank_rule() -> None:
    for vals in ([1, 2, 3, 4, 5], [1, 1, 2, 3, 3]):
        hits = tot = 0
        for p in permutations(vals):
            tot += 1
            hits += p[0] < min(p[1:])
        rate = Fraction(hits, tot)
        assert rate <= Fraction(1, len(vals)), rate
    print("2. strictly below all N exchangeable values: rate ≤ 1/(N + 1) (1/21 at N = 20): ok")


if __name__ == "__main__":
    check_masked_softmax()
    check_rank_rule()
