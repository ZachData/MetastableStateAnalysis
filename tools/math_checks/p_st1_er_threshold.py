"""P-ST1's alpha sets an effective-rank threshold (#450's /challenge-pr, finding 1).

`p7_motifs/steering_gate.pair_statistic` adds alpha*v to every row of a centred cloud B
(n rows) and reads the change in raw effective rank ER = exp(H), H the Shannon entropy of the
normalised squared singular values. With alpha = f x spread, spread^2 = T / n (T the total
variance), the added Gram term is n alpha^2 v v^T = f^2 T v v^T.

Claim: if v is orthogonal to the cloud's row span, the new spectrum is the old one scaled by
1 - q plus one new eigenvalue of share q = f^2 / (1 + f^2), so

    H' = (1 - q) H + h(q),   h the binary entropy,

and ER rises iff H < h(q) / q, i.e. ER < exp(h(q) / q) = 69.3 at the gate's f = 0.2.

Checks:
1. (sympy, exact) the grouping identity H' = (1 - q) H + h(q) for a 3-point spectrum plus one
   new atom, symbolically in the weights; and that H' - H = h(q) - q H, so the sign of the
   change is the sign of h(q)/q - H.
2. (sympy) the share: the new eigenvalue f^2 T over the new total T (1 + f^2).
3. (numeric) exp(h(q)/q) at f = 0.2 is 69.31; and on random spectra with an explicit
   orthogonal injection (numpy SVD), the sign of the ER change matches ER < threshold in
   every draw.
4. (numeric) h(q)/q is decreasing in f on (0, 1), so a larger alpha lowers the threshold.

What this does NOT prove: anything about an arm with a component inside the cloud's span (the
attractive arm, or the repulsive arm when dim U_pos < rank); there ER's change also depends on
which of the cloud's directions the arm meets. So ER < threshold is necessary for the aligned
placement's repulsive arm to raise ER, not sufficient for a pair to be informative (the
attractive arm must also lower it), which is why each cell reads only in a window of alpha.

    python tools/math_checks/p_st1_er_threshold.py
"""

import numpy as np
import sympy as sp


def main() -> int:
    # 1. Grouping identity on a 3-point spectrum plus one new atom of share q.
    p1, p2, q = sp.symbols("p1 p2 q", positive=True)
    p3 = 1 - p1 - p2
    H = -(p1 * sp.log(p1) + p2 * sp.log(p2) + p3 * sp.log(p3))
    new = [(1 - q) * p1, (1 - q) * p2, (1 - q) * p3, q]
    Hn = -sum(x * sp.log(x) for x in new)
    h = -(q * sp.log(q) + (1 - q) * sp.log(1 - q))
    diff = sp.simplify(sp.expand_log(Hn - ((1 - q) * H + h), force=True))
    assert diff == 0, diff
    assert sp.simplify(sp.expand_log(Hn - H - (h - q * H), force=True)) == 0
    print("1. H' = (1-q) H + h(q) and H' - H = h(q) - q H: exact")

    # 2. The share of the injected eigenvalue.
    f, T = sp.symbols("f T", positive=True)
    share = sp.simplify((f ** 2 * T) / (T + f ** 2 * T))
    assert sp.simplify(share - f ** 2 / (1 + f ** 2)) == 0
    print("2. q = f^2 / (1 + f^2): exact")

    # 3. Numeric threshold, and the sign on explicit clouds.
    def thr(fr):
        qq = fr ** 2 / (1 + fr ** 2)
        return float(np.exp((-qq * np.log(qq) - (1 - qq) * np.log1p(-qq)) / qq))

    t02 = thr(0.2)
    assert abs(t02 - 69.31) < 0.01, t02
    print(f"3. threshold at f = 0.2: {t02:.2f}")

    def er(x):
        s2 = np.linalg.svd(x, compute_uv=False) ** 2
        p = s2[s2 > 0] / s2.sum()
        return float(np.exp(-(p * np.log(p)).sum()))

    rng = np.random.default_rng(0)
    n, d, r = 200, 260, 150
    hits = 0
    for trial in range(200):
        decay = rng.uniform(0.0, 0.08)
        s = np.exp(-decay * np.arange(r))
        L = np.linalg.qr(np.column_stack([np.ones(n), rng.normal(size=(n, r))]))[0][:, 1:]
        X = (L * s) @ np.eye(d)[:r]                        # rows span the first r coordinates
        v = np.zeros(d)
        v[r:] = rng.normal(size=d - r)
        v /= np.linalg.norm(v)                             # orthogonal to the row span
        alpha = 0.2 * np.sqrt((X ** 2).sum() / n)
        Y = X + alpha * v                                  # X is centred; the gate does not re-centre
        rises = er(Y) > er(X)
        assert rises == (er(X) < t02), (trial, er(X), er(Y))
        hits += rises
    print(f"   explicit clouds: sign matches ER < threshold in 200 of 200 (ER rose in {hits})")

    # 4. Monotone: a larger alpha lowers the threshold.
    fs = np.linspace(0.01, 0.99, 99)
    ts = np.array([thr(x) for x in fs])
    assert np.all(np.diff(ts) < 0)
    print(f"4. threshold decreasing in f: {thr(0.12):.1f} at 0.12, {t02:.1f} at 0.2, {thr(0.24):.1f} at 0.24")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
