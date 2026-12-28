"""
design-X22a.md's known answers for unit A (K1-K3). Run: python -m tools.math_checks.x22_spread

Proves nothing about finite width itself: K1 is the gradient, K2 the first-order variance of the two
Gaussian terms at a fixed stream and increment, K3 that D is the recursion's step. The head and MLP
terms and the linearisation are tested by the run (P1), not here.
"""
import numpy as np
import sympy as sp

from tools import init_energy as ie
from trackC_writeup.x22_spread import e1, grad_e1, terms


def sympy_gradient() -> None:
    """The cosine form's derivative, symbolically, for 3 tokens: matches grad_e1's formula."""
    g = sp.symbols("g00 g01 g02 g11 g12 g22", positive=True)
    G = sp.Matrix([[g[0], g[1], g[2]], [g[1], g[3], g[4]], [g[2], g[4], g[5]]])
    C = sp.Matrix(3, 3, lambda i, j: G[i, j] / sp.sqrt(G[i, i] * G[j, j]))
    E = sum(sp.exp(C[i, j]) for i in range(3) for j in range(3)) / 18
    at = {g[0]: 2.0, g[1]: 0.5, g[2]: -0.3, g[3]: 1.5, g[4]: 0.2, g[5]: 0.8}
    num = np.array(G.subs(at), dtype=float)
    F = grad_e1(num)
    # a symmetric off-diagonal variable moves two entries, so dE/dg01 = 2 F01
    pairs = {g[0]: (0, 0, 1), g[1]: (0, 1, 2), g[2]: (0, 2, 2), g[3]: (1, 1, 1), g[4]: (1, 2, 2), g[5]: (2, 2, 1)}
    for sym, (i, j, k) in pairs.items():
        d = float(sp.diff(E, sym).subs(at))
        assert abs(d - k * F[i, j]) < 1e-12, (sym, d, k * F[i, j])
    print("sympy: grad_e1 matches the symbolic derivative at 3 tokens")


def k1() -> None:
    rng = np.random.default_rng(0)
    X = rng.standard_normal((12, 40)) + 0.7
    G = X @ X.T
    F = grad_e1(G)
    for _ in range(20):
        S = rng.standard_normal(G.shape)
        S = (S + S.T) / 2
        h = 1e-5
        fd = (e1(G + h * S) - e1(G - h * S)) / (2 * h)
        an = float(np.sum(F * S))
        assert abs(fd - an) <= 1e-5 * abs(an) + 1e-12, (fd, an)
    print("K1: gradient equals the finite difference")


def k2() -> None:
    rng = np.random.default_rng(1)
    n, d = 24, 1024
    ids = np.concatenate([np.arange(20), np.arange(4)])
    G = 0.4 * (ids[:, None] == ids[None, :])
    X = ie.forward(ids, "410m", np.random.default_rng(2))[6]
    G = X @ X.T
    D, c = terms(G, d, 24, np.random.default_rng(3))
    w, V = np.linalg.eigh(D / d)
    R = V * np.sqrt(np.clip(w, 0, None))
    es = []
    for _ in range(4000):
        Y = X + R @ rng.standard_normal((n, d))
        es.append(e1(Y @ Y.T))
    sd_mc, sd_f = np.std(es, ddof=1), np.sqrt(c["s2_cross"] + c["s2_quad"])
    bias = (np.mean(es) - e1(G + D)) / sd_mc
    print(f"K2: sd Monte Carlo {sd_mc:.6g}, formula {sd_f:.6g}, ratio {sd_f / sd_mc:.4f}; "
          f"second-order mean shift {bias:+.3f} sd")
    assert abs(sd_f / sd_mc - 1) <= 0.05


def k3() -> None:
    ids = np.concatenate([np.arange(48), np.arange(16)])
    G = 0.4 * (ids[:, None] == ids[None, :])
    for step in range(3):
        D, _ = terms(G, 1024, 24, np.random.default_rng(10 + step), m_head=2000, sigma=False)
        C = ie.normalise(G)
        attn = 8 * 1024 / (5 * 24 * 24) * ie.attention_gram(C, np.random.default_rng(20 + step), n_mc=2000)
        mlp = 16 * 1024 / (24 * 24) * ie.mlp_kernel(C)
        gap = np.abs(D - attn - mlp).max() / np.abs(D).max()
        print(f"K3 step {step}: largest gap {gap:.2e} of the increment's largest entry")
        assert gap <= 5e-3
        G = G + D


if __name__ == "__main__":
    sympy_gradient()
    k1()
    k2()
    k3()
