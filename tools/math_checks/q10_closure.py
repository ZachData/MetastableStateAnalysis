"""Q10 for one two-factor head M = O V (`MATH_TRAINING_SYMMETRY.md` §16).

Checks (1) the gradient flow of (M, P = O Oᵀ, Q = Vᵀ V) is a function of (M, P, Q) alone, symbolically; (2) the
spectrum of M alone closes for a spectral loss and does not for a loss with a preferred frame; (3) sign descent does
not commute with a rotation of the head's inner space, so under it nothing invariant under that rotation closes.

It does not prove the "only if" of (2) (that is the integration argument in §16) or anything about a full network.
"""
import numpy as np
import sympy as sp


def symbolic() -> None:
    d, k = 2, 3
    O = sp.Matrix(d, k, sp.symbols(f"o0:{d * k}"))
    V = sp.Matrix(k, d, sp.symbols(f"v0:{k * d}"))
    G = sp.Matrix(d, d, sp.symbols(f"g0:{d * d}"))            # ∇L at M = O V, any function of M
    dO, dV = -G * V.T, -O.T * G                               # gradient flow on the factors
    M, P, Q = O * V, O * O.T, V.T * V
    assert (dO * V + O * dV - (-(G * Q + P * G))).expand() == sp.zeros(d, d)
    assert (dO * O.T + O * dO.T - (-(G * M.T + M * G.T))).expand() == sp.zeros(d, d)
    assert (dV.T * V + V.T * dV - (-(G.T * M + M.T * G))).expand() == sp.zeros(d, d)
    print("ok  (M, P, Q) closes: dM = -(G Q + P G), dP = -(G Mᵀ + M Gᵀ), dQ = -(Gᵀ M + Mᵀ G)")


def _rot(rng, n: int) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.sign(np.diag(r))


def _sigma_dot(M: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Balanced factors: dσ_i = -2 σ_i u_iᵀ G v_i."""
    U, s, Vt = np.linalg.svd(M)
    return -2 * s * np.einsum("ij,jk,ik->i", U.T, G, Vt)


def spectrum() -> None:
    rng = np.random.default_rng(0)
    n, s = 4, np.array([3.0, 2.0, 1.0, 0.5])
    A, B = (_rot(rng, n) * s) @ _rot(rng, n), (_rot(rng, n) * s) @ _rot(rng, n)
    T = rng.standard_normal((n, n))
    same = lambda g: np.allclose(_sigma_dot(A, g(A)), _sigma_dot(B, g(B)))
    assert same(lambda M: M @ M.T @ M - M)                    # ∇ of Σ(σ⁴/4 − σ²/2): spectral
    assert not same(lambda M: M - T)                          # ∇ of ‖M − T‖²/2: has a frame
    print("ok  the spectrum closes for a spectral loss, not for one with a preferred frame")


def sign_step() -> None:
    rng = np.random.default_rng(1)
    O, V, T = rng.standard_normal((3, 2)), rng.standard_normal((2, 3)), rng.standard_normal((3, 3))
    R = _rot(rng, 2)

    def step(O, V, f, eta=0.1):
        G = O @ V - T
        return (O - eta * f(G @ V.T)) @ (V - eta * f(O.T @ G))

    assert np.allclose(step(O, V, lambda x: x), step(O @ R, R.T @ V, lambda x: x))      # descent: same M
    assert not np.allclose(step(O, V, np.sign), step(O @ R, R.T @ V, np.sign))          # sign step: not
    print("ok  descent commutes with the head's rotation; sign descent does not")


if __name__ == "__main__":
    symbolic()
    spectrum()
    sign_step()
