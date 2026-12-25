"""X19d (draft sham arm for 160m, `trackC_writeup/design-X19d.md`): the projection applied to a fixed random rotation
of a head's core.

The sham keeps sym(R C) PSD, R a fixed random rotation (det +1) per head, by C' = R^T proj(R C), where proj is Pi's
projection (x19d_psd_projection.py). The draft relies on three claims.

WHAT IT SHOWS
-------------
1. C' is the Frobenius-nearest core with sym(R C') PSD, and ||C' - C|| equals what Pi would remove from R C
   (R is an isometry): checked numerically, against random feasible candidates.
2. For a drawn rotation R (det +1, no eigenvalue 1 or -1) there is a core that satisfies the sham with every
   eigenvalue's real part negative: C = R^T (eps I + S), S skew, signed plane by plane (exact construction, checked
   at 16 and 64). det R must be +1: with det -1 the sham forces det C <= 0, so no full-rank core of even size could
   be wholly repulsive or wholly attractive (`/challenge-pr` on #494: numpy's QR gives det -1 at even size).
3. On Pythia's init (both factors Gaussian) R C has the law of C, because R C = (R V) O and R V has V's law: so the
   sham removes at step 0 the same share, in distribution, as Pi (numerically: medians over 400 draws within 0.01).

WHAT IT DOES NOT PROVE
----------------------
- That the sham leaves every repulsive core open: a negative REAL eigenvalue needs an eigenvector that R turns by
  90 degrees or more (x* R x <= 0), and det C >= 0 under the sham as under Pi.
- That the two constraints cost the optimizer the same during training: matched in size at init only. A head whose
  V's basis turns to absorb R would feel the sham less and less.
- That a head cannot learn its way around either constraint (both are basis-dependent, design "The constraint").
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import schur


def proj(C: np.ndarray) -> np.ndarray:
    S = (C + C.T) / 2
    w, U = np.linalg.eigh(S)
    return C + (U * np.maximum(-w, 0)) @ U.T


def sham(C: np.ndarray, R: np.ndarray) -> np.ndarray:
    return R.T @ proj(R @ C)


def draw_rotation(rng, n: int) -> np.ndarray:
    Q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def repulsive_under(R: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """C = R^T (eps I + S): in each rotation plane of R (angle t), S is the quarter turn against t."""
    T, U = schur(R, output="real")
    n = len(R)
    S = np.zeros((n, n))
    for i in range(0, n, 2):
        t = np.arctan2(T[i + 1, i], T[i, i])
        assert abs(T[i + 1, i]) > 1e-6, "R has an eigenvalue +-1: not the generic case"
        S[i:i + 2, i:i + 2] = -np.sign(t) * np.array([[0.0, -1.0], [1.0, 0.0]])
    return R.T @ (eps * np.eye(n) + U @ S @ U.T)


def main() -> None:
    rng = np.random.default_rng(0)
    n = 6
    C = rng.standard_normal((n, n))
    R = draw_rotation(rng, n)
    Cs = sham(C, R)
    assert np.linalg.eigvalsh((R @ Cs + (R @ Cs).T) / 2).min() > -1e-10
    assert abs(np.linalg.norm(Cs - C) - np.linalg.norm(proj(R @ C) - R @ C)) < 1e-10
    for _ in range(2000):                                       # no feasible core is nearer
        X = proj(Cs + 0.3 * rng.standard_normal((n, n)))
        cand = R.T @ X
        assert np.linalg.norm(cand - C) >= np.linalg.norm(Cs - C) - 1e-9

    for m in (16, 64):
        assert round(float(np.linalg.det(np.linalg.qr(rng.standard_normal((m, m)))[0]))) == -1   # why the flip
        for _ in range(20):
            R = draw_rotation(rng, m)
            assert abs(np.linalg.det(R) - 1) < 1e-9
            Cr = repulsive_under(R)
            assert np.linalg.eigvalsh((R @ Cr + (R @ Cr).T) / 2).min() > 0          # satisfies the sham
            assert np.linalg.eigvals(Cr).real.max() < 0                              # and is wholly repulsive
            assert np.linalg.norm(sham(Cr, R) - Cr) < 1e-10                          # the projection leaves it

    dh, d = 16, 64
    share = lambda M: np.linalg.norm(proj(M) - M) / np.linalg.norm(M)        # noqa: E731
    R = draw_rotation(rng, dh)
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
