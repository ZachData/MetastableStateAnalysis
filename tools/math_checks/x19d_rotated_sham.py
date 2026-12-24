"""X19d (draft sham arm for 160m, `trackC_writeup/design-X19d.md`): the projection applied to a fixed random rotation
of a head's core.

The sham keeps sym(R C) PSD, R a fixed random orthogonal matrix per head, by C' = R^T proj(R C), where proj is Pi's
projection (x19d_psd_projection.py). The draft relies on three claims.

WHAT IT SHOWS
-------------
1. C' is the Frobenius-nearest core with sym(R C') PSD, and ||C' - C|| equals what Pi would remove from R C
   (R is an isometry): checked numerically, against random feasible candidates.
2. The sham constrains no eigenvalue sign of C: a core that satisfies it can be wholly repulsive (2 x 2 example,
   exact).
3. On Pythia's init (both factors Gaussian) R C has the law of C, because R C = (R V) O and R V has V's law: so the
   sham removes at step 0 the same share, in distribution, as Pi (numerically: medians over 400 draws within 0.01).

WHAT IT DOES NOT PROVE
----------------------
- That the two constraints cost the optimizer the same during training: matched in size at init only. A head whose
  V's basis turns to absorb R would feel the sham less and less.
- That a head cannot learn its way around either constraint (both are basis-dependent, design "The constraint").
"""
from __future__ import annotations

import numpy as np
import sympy as sp


def proj(C: np.ndarray) -> np.ndarray:
    S = (C + C.T) / 2
    w, U = np.linalg.eigh(S)
    return C + (U * np.maximum(-w, 0)) @ U.T


def sham(C: np.ndarray, R: np.ndarray) -> np.ndarray:
    return R.T @ proj(R @ C)


def main() -> None:
    rng = np.random.default_rng(0)
    n = 6
    C = rng.standard_normal((n, n))
    R = np.linalg.qr(rng.standard_normal((n, n)))[0]
    Cs = sham(C, R)
    assert np.linalg.eigvalsh((R @ Cs + (R @ Cs).T) / 2).min() > -1e-10
    assert abs(np.linalg.norm(Cs - C) - np.linalg.norm(proj(R @ C) - R @ C)) < 1e-10
    for _ in range(2000):                                       # no feasible core is nearer
        X = proj(Cs + 0.3 * rng.standard_normal((n, n)))
        cand = R.T @ X
        assert np.linalg.norm(cand - C) >= np.linalg.norm(Cs - C) - 1e-9

    c = sp.Matrix([[-1, 0], [0, -2]])                           # every eigenvalue repulsive
    r = sp.Matrix([[-1, 0], [0, -1]])                           # orthogonal
    assert r.T * r == sp.eye(2)
    rc = r * c
    assert all(v > 0 for v in ((rc + rc.T) / 2).eigenvals()) and all(v < 0 for v in c.eigenvals())

    dh, d = 16, 64
    share = lambda M: np.linalg.norm(proj(M) - M) / np.linalg.norm(M)        # noqa: E731
    R = np.linalg.qr(rng.standard_normal((dh, dh)))[0]
    a, b = [], []
    for _ in range(400):
        V, O = rng.normal(0, 0.02, (dh, d)), rng.normal(0, 0.02, (d, dh))
        a.append(share(V @ O))
        b.append(share(R @ (V @ O)))
    print(f"init removed share, median: Pi {np.median(a):.3f}, sham {np.median(b):.3f}")
    assert abs(np.median(a) - np.median(b)) < 0.01
    print("ok")


if __name__ == "__main__":
    main()
