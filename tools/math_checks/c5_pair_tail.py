"""Checks the closed forms behind C5 M1l / M1r / M1d (`trackC_writeup/c5_m1l.py`, `c5_m1r.py`).

E_beta(G) = (1 / 2 n^2) sum_ij (exp(beta G_ij) - 1) / beta  (up to the constant that drops out of every difference), with the series
E_beta = 1/2 sum_k beta^(k-1) m_k / k!, m_k = (1/n^2) sum_ij G_ij^k.

P1  sum_{k>=3} beta^(k-1) g^k / (2 k!) = h(g) = (1/2) (e^(beta g)/beta - 1/beta - g - beta g^2 / 2), exactly (sympy, series to order 8
    on the difference, and the Taylor coefficients of h equal the series terms).
P2  The k >= 3 part of E_beta is the pair sum T_{>=3} = (1/n^2) sum_ij h(G_ij), so for two Grams its difference splits exactly over
    pairs: Delta T_{>=3} = sum_ij c_ij with c_ij = (h(G'_ij) - h(G_ij)) / n^2, and sum_j c_ij is token i's share (sympy, symbolic Gram
    entries n = 2; numerical on random clouds: the pair sum equals E_beta - t1 - t2 computed from the moments).
P3  h(g) >= 0 for g >= 0 and h is increasing for g >= 0 (h' = (e^(beta g) - 1 - beta g) / 2 >= 0), so a drop of T_{>=3} between two states of
    one pair needs |G| to fall; for g < 0 odd terms are negative and h(g) can be below 0 (sympy: h'' = beta (e^(beta g) - 1) / 2 >= 0 iff
    g >= 0).
P4  Masking a set S of pairs: m_k^S = (1/n^2) sum_{(i,j) not in S} G_ij^k equals the moment of the Gram with the entries in S set to 0
    (0^k = 0 for k >= 1), and E_beta from the series of m^S equals (1/n^2) sum_{(i,j) not in S} (e^(beta G_ij) - 1) / (2 beta)
    (numerical on a random cloud with a random S).
P5  Truncation at K = 24: since |G_ij| <= 1, the tail of E_beta beyond k = 24 is at most sum_{k>24} beta^(k-1) / (2 k!), which at beta = 5 is below 3e-9
    (numeric). The series starts at k = 1 (no constant), and m_2 >= 1/n (the diagonal alone) so E_5 >= 5 m_2 / 4 >= 2.4e-3 at n <= 512, hence the truncated tail is under
    1e-6 of E against A5's 1e-3 rule: it cannot create or hide a drop except within that margin of the threshold. (The data's own measured k = 24 share, 5.5e-10 of E at
    beta 5, is `c5_m1x.known_answers`' number; this is the worst-case bound.)

NOT proved: that any pair split is a cause (it is an accounting identity); that the Gaussian-matched null's moments are those of a point set
once masked (they are not: `c5_m1r.py` says so); anything about real clouds.

Run: python3 tools/math_checks/c5_pair_tail.py
"""
import math

import numpy as np
import sympy as sp


def main() -> int:
    g, b = sp.symbols("g beta", real=True)
    ok = True

    # P1
    h = (sp.exp(b * g) / b - 1 / b - g - b * g ** 2 / 2) / 2
    series = sum(b ** (k - 1) * g ** k / (2 * sp.factorial(k)) for k in range(3, 9))
    diff = sp.series(h - series, g, 0, 9).removeO()
    c1 = sp.simplify(diff) == 0
    coeffs = [sp.simplify(sp.series(h, g, 0, 9).removeO().coeff(g, k) - b ** (k - 1) / (2 * sp.factorial(k))) == 0 for k in range(3, 9)]
    print(f"P1 h(g) = sum_(k>=3) beta^(k-1) g^k / (2 k!) to order 8: {c1}; coefficients k=3..8 equal: {all(coeffs)}")
    ok &= c1 and all(coeffs)

    # P2 symbolic, n = 2: sum of per-pair differences equals the total difference
    G = sp.Matrix(2, 2, sp.symbols("g11 g12 g21 g22", real=True))
    Gp = sp.Matrix(2, 2, sp.symbols("p11 p12 p21 p22", real=True))
    H = lambda M: sum(h.subs(g, M[i, j]) for i in range(2) for j in range(2)) / 4
    c_ij = [(h.subs(g, Gp[i, j]) - h.subs(g, G[i, j])) / 4 for i in range(2) for j in range(2)]
    c2s = sp.simplify(sum(c_ij) - (H(Gp) - H(G))) == 0
    rng = np.random.default_rng(0)
    bn = 3.5
    X = rng.normal(size=(30, 8)); X /= np.linalg.norm(X, axis=1, keepdims=True)
    Y = X + 0.4 * rng.normal(size=X.shape); Y /= np.linalg.norm(Y, axis=1, keepdims=True)

    def moments(Gm, K=40):
        P, out = Gm.copy(), []
        for _ in range(K):
            out.append(float(P.mean())); P = P * Gm
        return np.array(out)

    def E_series(m):
        return 0.5 * sum(bn ** (k) * m[k] / math.factorial(k + 1) for k in range(len(m)))

    hf = lambda x: 0.5 * (np.exp(bn * x) / bn - 1 / bn - x - bn * x ** 2 / 2)
    Gx, Gy = X @ X.T, Y @ Y.T
    mx, my = moments(Gx), moments(Gy)
    dE = E_series(my) - E_series(mx)
    d12 = 0.5 * (my[0] - mx[0]) + 0.5 * bn * (my[1] - mx[1]) / 2
    pair = float(((hf(Gy) - hf(Gx)) / 30 ** 2).sum())
    c2n = abs((dE - d12) - pair) < 1e-12
    print(f"P2 pair sum splits the difference (symbolic n=2): {c2s}; numeric: pair sum {pair:.10f} = dE - dt1 - dt2 {dE - d12:.10f}: {c2n}")
    ok &= c2s and c2n

    # P3
    hp = sp.simplify(sp.diff(h, g) - (sp.exp(b * g) - 1 - b * g) / 2) == 0
    hpp = sp.simplify(sp.diff(h, g, 2) - b * (sp.exp(b * g) - 1) / 2) == 0
    xs = np.linspace(0, 1, 200)
    nonneg = bool(np.all(hf(xs) >= -1e-15)) and bool(np.all(np.diff(hf(xs)) >= -1e-15))
    print(f"P3 h' = (e^(bg) - 1 - bg)/2: {hp}; h'' = b (e^(bg) - 1)/2: {hpp}; h >= 0 and increasing on [0, 1] at beta 3.5 (numeric): {nonneg}")
    ok &= hp and hpp and nonneg

    # P4
    S = rng.random((30, 30)) < 0.05
    S = np.triu(S, 1); S = S | S.T
    mask = (~S).astype(float)
    mS = np.array([float((Gx ** k * mask).sum() / 30 ** 2) for k in range(1, 41)])
    G0 = Gx.copy(); G0[S] = 0.0
    c4a = np.allclose(mS, moments(G0), rtol=1e-12, atol=1e-15)
    direct = float(((np.exp(bn * Gx) - 1) / (2 * bn) * mask).sum() / 30 ** 2)
    c4b = abs(E_series(mS) - direct) < 1e-12
    print(f"P4 masked moments = moments of the zeroed Gram: {c4a}; E from masked series = masked pair sum: {c4b}")
    ok &= c4a and c4b

    # P5
    tail = sum(5.0 ** (k - 1) / (2 * math.factorial(k)) for k in range(25, 80))
    c5 = tail < 3e-9
    print(f"P5 sum_(k>24) 5^(k-1) / (2 k!) = {tail:.2e} < 3e-9: {c5}")
    ok &= c5

    print("ALL OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
