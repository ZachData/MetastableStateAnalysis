"""X19d (draft): the constraint "a head's OV core has a positive semidefinite symmetric part", and the projection that
keeps it (`trackC_writeup/design-X19d.md`, "The constraint").

WHY THIS EXISTS
---------------
X19d's draft proposes training a model whose heads cannot turn repulsive. It proposes doing this by projecting each
head's core C = V_h O_h (C9 U2's `head_cores`: V_h is dh x d, O_h is d x dh) after every optimizer step. The draft
relies on three closed-form claims, and this check makes them exact before any design freezes on them.

WHAT IT SHOWS
-------------
1. If sym(C) = (C + C^T)/2 is PSD, then every eigenvalue of C has Re lambda >= 0 (symbolic: for Cx = lambda x,
   Re(x* C x) = x* sym(C) x). So C9's `attractive_fraction` (|lambda|^2 over Re lambda > 0) can lose energy only to
   eigenvalues with Re lambda = 0 exactly, and the "repulsive" share is 0. The converse fails, and a 2 x 2
   counterexample is checked: a core can have every Re lambda > 0 while sym(C) has a negative eigenvalue. So the
   constraint is stricter than "no repulsive eigenvalue".
2. In Frobenius norm, the nearest matrix to C with a PSD symmetric part is C + N, where sym(C) = P - N is the split
   into PSD parts with PN = 0. The skew part is unchanged. Checked numerically, against random feasible candidates.
3. If V_h has full row rank, dO = pinv(V_h) N is the minimum-Frobenius-norm change of O_h with V_h (O_h + dO) = C + N.
   Checked numerically, against random solutions of V_h dO = N.
4. A Pythia-like random init (both factors N(0, 0.02^2), dh = 64, d = 768): the projection moves a sizable share of
   the core's energy (printed). This is the draft's "init confound": the constrained arm cannot start from Pythia's
   own init.

WHAT IT DOES NOT PROVE
----------------------
- That projected training converges, or how much loss the constraint costs (X19d's measurement).
- Anything about the residual-metric version of the core (LayerNorm's gamma folded in). C9's E2 is computed on the
  raw weights, and so is this check.
- That projecting only O_h, not V_h, is the right split of the edit. It is one choice, and the draft names it.
- That the constraint is a property of the head. It is not: a head-internal G (V -> G V, O -> O G^-1) keeps the map
  and the eigenvalues but can flip sym(C)'s sign (`/challenge-pr` on #493, round 3, finding 3). Only the spectral
  version is similarity-invariant; the draft's D1 (e) penalises E2's repulsive energy instead.
"""
from __future__ import annotations

import numpy as np
import sympy as sp


def split_sym(C):
    S = (C + C.T) / 2
    w, U = np.linalg.eigh(S)
    P = (U * np.clip(w, 0, None)) @ U.T
    N = (U * np.clip(-w, 0, None)) @ U.T
    return S, P, N


def check_symbolic():
    a, b = sp.symbols("a b", real=True)
    # 1. Re(x* C x) = x* sym(C) x for complex x: shown on 2 x 2 with symbolic entries.
    c = sp.Matrix(2, 2, sp.symbols("c0:4", real=True))
    x = sp.Matrix([a + sp.I * b, sp.Symbol("e", real=True) + sp.I * sp.Symbol("f", real=True)])
    lhs = sp.re(sp.expand((x.H * c * x)[0]))
    rhs = sp.expand((x.H * ((c + c.T) / 2) * x)[0])
    assert sp.simplify(lhs - sp.re(rhs)) == 0 and sp.simplify(sp.im(rhs)) == 0
    # The converse fails: [[1, 3], [-0.1, 1]] has eigenvalues 1 +- i sqrt(0.3) (Re 1 > 0) but sym has 1 - 1.45 < 0.
    C = sp.Matrix([[1, 3], [sp.Rational(-1, 10), 1]])
    assert all(sp.re(l) > 0 for l in C.eigenvals())
    assert min((C + C.T).eigenvals()) / 2 < 0
    print("1. sym(C) PSD => Re lambda >= 0 (symbolic); the converse fails (2 x 2 counterexample)")


def check_projection(rng):
    dh, d = 16, 48
    C = rng.normal(size=(dh, dh))
    S, P, N = split_sym(C)
    Cp = C + N
    assert np.linalg.eigvalsh((Cp + Cp.T) / 2).min() > -1e-10
    assert np.allclose((Cp - Cp.T) / 2, (C - C.T) / 2)
    best = np.linalg.norm(Cp - C)
    for _ in range(2000):                       # random feasible candidates are never nearer
        G = rng.normal(size=(dh, dh)) + (P if rng.uniform() < 0.5 else 0)
        Q = G @ G.T * rng.uniform(0, 2) / dh
        K = rng.normal(size=(dh, dh)) * rng.uniform(0, 0.3)
        cand = Q + (C - C.T) / 2 + (K - K.T) / 2  # any matrix with a PSD symmetric part
        assert np.linalg.norm(cand - C) >= best - 1e-9
    print(f"2. nearest PSD-sym core: C + N (skew part kept); |N|_F / |C|_F = {best / np.linalg.norm(C):.3f}")
    V = rng.normal(size=(dh, d))
    dO = np.linalg.pinv(V) @ N
    assert np.allclose(V @ dO, N)
    Z = np.linalg.svd(V)[2][dh:].T              # null space of V (d x (d - dh))
    for _ in range(500):
        other = dO + Z @ rng.normal(size=(d - dh, dh)) * rng.uniform(0, 1)
        assert np.allclose(V @ other, N) and np.linalg.norm(other) >= np.linalg.norm(dO) - 1e-9
    print("3. dO = pinv(V) N is the minimum-norm change of O with V (O + dO) = C + N")


def check_init(rng):
    dh, d, sd = 64, 768, 0.02
    shares, e2_before = [], []
    for _ in range(50):
        V = rng.normal(scale=sd, size=(dh, d))
        O = rng.normal(scale=sd, size=(d, dh))
        C = V @ O
        _, _, N = split_sym(C)
        shares.append(np.linalg.norm(N) ** 2 / np.linalg.norm(C) ** 2)
        lam = np.linalg.eigvals(C)
        e2_before.append(np.sum(np.abs(lam[lam.real > 0]) ** 2) / np.sum(np.abs(lam) ** 2))
        lam2 = np.linalg.eigvals(C + N)
        assert (lam2.real >= -1e-12).all()
    print(f"4. random init (dh 64, d 768, sd 0.02): E2 before {np.median(e2_before):.3f}; "
          f"|N|^2 / |C|^2 median {np.median(shares):.3f} [{min(shares):.3f}, {max(shares):.3f}]")


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    check_symbolic()
    check_projection(rng)
    check_init(rng)
