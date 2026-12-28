"""
Closed forms in docs/EARLY_STEPS.md §2 and §7. Run: python -m tools.math_checks.early_steps

Proves nothing about a network: C1-C2 assume one shift shared by all tokens, orthogonal to them, and equal norms;
C3 is linear algebra for any product of block Jacobians, to first order in the update; C4 assumes a Gaussian
signal. That the growth ratio is ov_l / ov_m (D4) and that the shift follows D2 are tested by the runs only.
"""
import numpy as np
import sympy as sp


def c1_shared_shift() -> None:
    c, r, a = sp.symbols("c r a", positive=True)
    # x.y = c r^2, |x| = |y| = r, shift s orthogonal to both with |s| = a r
    cos = (c * r ** 2 + (a * r) ** 2) / (r ** 2 + (a * r) ** 2)
    assert sp.simplify(cos - (c + a ** 2) / (1 + a ** 2)) == 0
    assert sp.simplify((1 - cos) - (1 - c) / (1 + a ** 2)) == 0
    print("C1: cos' = (c + a^2)/(1 + a^2), so 1 - cos' = (1 - c)/(1 + a^2)")


def c2_no_fall_condition() -> None:
    """If every pair has (1 - c_next)(1 + a^2) <= (1 - c)(1 + a_next^2), E_beta does not fall for any beta > 0."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        c = rng.uniform(-1, 1, 50)
        a, a1 = np.sort(rng.uniform(0, 3, 2))
        c1 = 1 - rng.uniform(0, 1, 50) * (1 - c) * (1 + a1 ** 2) / (1 + a ** 2)
        new, old = (c1 + a1 ** 2) / (1 + a1 ** 2), (c + a ** 2) / (1 + a ** 2)
        assert np.all(new >= old - 1e-12)
        for beta in (0.5, 1, 5):
            assert np.exp(beta * new).mean() >= np.exp(beta * old).mean() - 1e-12
    print("C2: the pairwise condition gives a rise at every beta (200 draws)")


def c3_adjoint_identity() -> None:
    rng = np.random.default_rng(1)
    d = 64
    J = [np.eye(d) + rng.standard_normal((d, d)) * 0.1 for _ in range(6)]
    top = rng.standard_normal(d)
    delta = [top]
    for M in reversed(J):
        delta.insert(0, M.T @ delta[0])
    for m in range(6):
        s = np.sign(delta[m + 1])
        v = s.copy()
        for l in range(m + 1, 6):
            v = J[l] @ v
            assert np.isclose(v @ delta[l + 1], s @ delta[m + 1])
    print("C3: <forward-carried s_m, delta_l> = <s_m, delta_m+1> at every later l")


def c4_sign_projection() -> None:
    rng = np.random.default_rng(2)
    d = 200_000
    x = rng.standard_normal(d)
    got = np.sign(x) @ x / np.linalg.norm(x) / np.sqrt(d)
    assert abs(got - np.sqrt(2 / np.pi)) < 5e-3
    print(f"C4: a sign vector keeps sqrt(2/pi) of its norm along its own signal ({got:.4f})")


if __name__ == "__main__":
    c1_shared_shift()
    c2_no_fall_condition()
    c3_adjoint_identity()
    c4_sign_projection()
