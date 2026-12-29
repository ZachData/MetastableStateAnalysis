"""
Closed forms in docs/EARLY_STEPS.md §2, §7 and §9. Run: python -m tools.math_checks.early_steps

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


def c5_second_moment() -> None:
    """For B = I + J (J Ginibre of variance x), free from A: phi(BAB'BAB') = (1+x)^2 phi(A^2) + (2x + x^2) phi(A)^2,
    so r = phi2 / phi1^2 gains 1 - (1+x)^-2 a block; checked on 1500 x 1500 matrices."""
    x, r = sp.symbols("x r", positive=True)
    gain = sp.simplify(((1 + x) ** 2 * r + (2 * x + x ** 2)) / (1 + x) ** 2 - r - (1 - (1 + x) ** -2))
    assert gain == 0
    rng = np.random.default_rng(3)
    d, chis = 1500, (0.6, 0.3, 0.2, 0.15, 0.1, 0.1)
    M, pred = np.eye(d), 1.0
    for c in chis:
        M = (np.eye(d) + rng.standard_normal((d, d)) * np.sqrt(c / d)) @ M
        pred += 1 - (1 + c) ** -2
    A = M @ M.T
    got = np.trace(A @ A) / d / (np.trace(A) / d) ** 2
    assert abs(got / pred - 1) < 0.01, (got, pred)
    t = rng.standard_normal(d)
    f = A @ t
    kept = f @ t / np.linalg.norm(f) / np.linalg.norm(t)
    assert abs(kept - pred ** -0.5) < 0.02
    print(f"C5: r = {got:.3f} (formula {pred:.3f}); a carried signal keeps cos {kept:.3f} (formula {pred ** -0.5:.3f})")


def c6_fall_scaling() -> None:
    """With a block's mean rise m/l and spread s/sqrt(d l), the standard score is (m/s) sqrt(d/l): at the last block
    it depends on d and L through d/L alone. (The two power laws are read off the recursion, not proved.)"""
    m, s_, d, l, k = sp.symbols("m s d l k", positive=True)
    z = (m / l) / (s_ / sp.sqrt(d * l))
    assert sp.simplify(z - (m / s_) * sp.sqrt(d / l)) == 0
    assert sp.simplify(z.subs({d: k * d, l: k * l}, simultaneous=True) - z) == 0
    print("C6: z = (m/s) sqrt(d/l), unchanged when d and l scale together")


def c7_deep_limit() -> None:
    """chi_l = k / l, no noise part, L -> infinity: the carried signal's cos^2 with the top one is (2 - k)/(2 + k).

    With x = m/L and a = k/2: growth x^-a, r = 1 + 2k ln(1/max(x, y)). The larger of the two indices z has density
    2 z^-a z^(1-a) / (1-a), and int_0^1 z^b dz = 1/(b+1), int_0^1 z^b ln(1/z) dz = 1/(b+1)^2. The finite sum
    reaches this slowly (as L^-(1-a)), so it is checked at small k."""
    a = sp.symbols("a", positive=True)
    b = 1 - 2 * a
    plain = 2 / (1 - a) / (b + 1)
    logged = 2 / (1 - a) / (b + 1) ** 2
    par2 = (1 / (1 - a)) ** 2
    k = 2 * a
    total = plain + 2 * k * logged
    assert sp.simplify(par2 / total - (2 - k) / (2 + k)) == 0
    assert sp.simplify(plain - par2) == 0
    kv, L = 0.4, 4000
    m = np.arange(1, L + 1) / L
    g = m ** (-kv / 2)
    r = 1 + 2 * kv * np.log(1 / m)
    # sum over pairs with r of the larger index: sorted ascending, the larger index is the later one
    below = np.cumsum(g) - g
    got = g.sum() ** 2 / np.sum(g * r * (g + 2 * below))
    want = (2 - kv) / (2 + kv)
    assert abs(got - want) < 0.01, (got, want)
    print(f"C7: cos^2 -> (2 - k)/(2 + k); at k = {kv}, L = {L}: {got:.4f} against {want:.4f}")


def c8_one_ratio() -> None:
    """Token states m + z_t with |z_t| = sigma, the z_t mutually orthogonal and orthogonal to m: every pair has cosine
    kappa^2/(1 + kappa^2), so E1 = (1/2)[(1 - 1/N) e^rho + e/N]. Does not show that real states meet the assumption."""
    N, kappa, sigma = 16, 1.7, 0.4
    X = np.zeros((N, N + 1))
    X[:, 0] = kappa * sigma
    X[np.arange(N), np.arange(1, N + 1)] = sigma
    U = X / np.linalg.norm(X, axis=1, keepdims=True)
    rho = kappa ** 2 / (1 + kappa ** 2)
    got = np.exp(U @ U.T).sum() / (2 * N ** 2)
    want = 0.5 * ((1 - 1 / N) * np.exp(rho) + np.e / N)
    assert abs(got - want) < 1e-12, (got, want)
    print(f"C8: E1 = {got:.6f} (formula {want:.6f}) at kappa = {kappa}")


if __name__ == "__main__":
    c1_shared_shift()
    c2_no_fall_condition()
    c3_adjoint_identity()
    c4_sign_projection()
    c5_second_moment()
    c6_fall_scaling()
    c7_deep_limit()
    c8_one_ratio()
