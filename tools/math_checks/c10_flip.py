"""C10 U3 (proposed): the "turn undone" edit of a head's OV (`trackC_writeup/design-C10.md` "U3").

WHY THIS EXISTS
---------------
U3's flip arm makes a head's OV attractive by flipping the sign of the real part of each eigenvalue
with Re λ < 0, keeping its imaginary part (the rotation), and writes the edit into W_O. Its claims are
checked here before any code relies on them.

WHAT IT SHOWS
-------------
1. **One real Schur block.** A standardised 2 × 2 block [[a, b], [c, a]] (bc < 0) has eigenvalues
   a ± √(bc); with a → −a they are −a ± √(bc): the real part flips, the imaginary part is kept. A 1 × 1
   block λ → −λ. Checked symbolically.
2. **Other blocks are untouched.** In a block upper-triangular T the eigenvalues are the diagonal
   blocks' whatever the blocks above the diagonal, so editing one diagonal block moves only its own
   eigenvalues. Checked symbolically on a 3 × 3 (one 2 × 2 block and one 1 × 1).
3. **Writing it into W_O.** A head's residual map is K = O V (d × d; O: d × k, V: k × d) and its core
   E = V O (k × k); the nonzero spectra of K and E agree. With E′ the edited core and M = E′ E⁻¹
   (E invertible), K′ = O M V has the nonzero spectrum of M V O = M E = E′. So replacing W_O by O M
   realises the edit. Checked symbolically for k = 2 (generic entries) and numerically for k = 8, d = 24.
4. **Its share.** If every block with Re λ < 0 is flipped, E2(E′) = 1 (no eigenvalue left with Re < 0),
   and if none has Re λ = 0, flipping every block gives E2(E′) = 1 − E2(E). Checked numerically.

WHAT IT DOES NOT SHOW
---------------------
- The edit's size in the residual metric, ‖K′ − K‖ = ‖O (M − I) V‖, is not ‖T′ − T‖: O and V are not
  orthogonal. It is measured per head, not bounded here; M is ill-conditioned when E is near-singular.
- Nothing about what the edit does to the model's behaviour; that is U3's read.
- The real Schur form is not unique (block order, and Q up to signs); E′'s spectrum is unique, the
  matrix E′ is not. The design reads spectra and behaviour, not E′'s entries.
"""
import numpy as np
import scipy.linalg as sl
import sympy as sp


def flip_core(E: np.ndarray, which: str = "repulsive") -> np.ndarray:
    """The core with the real part of each (repulsive, or every) Schur block's eigenvalues flipped."""
    T, Q = sl.schur(np.asarray(E, np.float64), output="real")
    T2 = T.copy()
    k = T.shape[0]
    i = 0
    while i < k:
        two = i + 1 < k and abs(T[i + 1, i]) > 0
        re = T[i, i]
        if which == "all" or re < 0:
            if two:
                T2[i, i], T2[i + 1, i + 1] = -T[i, i], -T[i + 1, i + 1]
            else:
                T2[i, i] = -T[i, i]
        i += 2 if two else 1
    return Q @ T2 @ Q.T


def e2(E: np.ndarray) -> float:
    ev = np.linalg.eigvals(E)
    tot = float(np.sum(np.abs(ev) ** 2))
    return float(np.sum(np.abs(ev[ev.real > 0]) ** 2) / tot)


def main() -> None:
    a, b, c = sp.symbols("a b c", real=True)
    lam = sp.Symbol("lam")
    B = sp.Matrix([[a, b], [c, a]])
    ev = sp.solve(sp.det(B - lam * sp.eye(2)), lam)
    ev2 = sp.solve(sp.det(B.subs(a, -a) - lam * sp.eye(2)), lam)
    assert {sp.simplify(e - a) for e in ev} == {sp.simplify(e + a) for e in ev2}       # (1): ±√(bc) kept, a → −a
    x, y, z, w = sp.symbols("x y z w", real=True)
    T = sp.Matrix([[a, b, x], [c, a, y], [0, 0, z]])
    T2 = sp.Matrix([[-a, b, x], [c, -a, y], [0, 0, z]])
    p1 = sp.factor(sp.det(T - lam * sp.eye(3)))
    p2 = sp.factor(sp.det(T2 - lam * sp.eye(3)))
    assert sp.simplify(p1 / (z - lam) - sp.det(B - lam * sp.eye(2))) == 0              # (2): z untouched
    assert sp.simplify(p2 / (z - lam) - sp.det(B.subs(a, -a) - lam * sp.eye(2))) == 0
    # (3) symbolically, k = 2, d = 3 (generic O, V): spec(O M V) \ {0} = spec(E′)
    O = sp.Matrix(3, 2, sp.symbols("o0:6", real=True))
    V = sp.Matrix(2, 3, sp.symbols("v0:6", real=True))
    E = V * O
    Ep = sp.Matrix(2, 2, sp.symbols("e0:4", real=True))
    K2 = O * (Ep * E.inv()) * V
    cp = sp.expand(sp.simplify(K2.charpoly(lam).as_expr()))
    want = sp.expand(lam * Ep.charpoly(lam).as_expr())
    assert sp.simplify(cp - want) == 0
    # (3) numerically, k = 8, d = 24; (4) the share
    rng = np.random.default_rng(0)
    for _ in range(20):
        O = rng.standard_normal((24, 8))
        V = rng.standard_normal((8, 24))
        E = V @ O
        Ep = flip_core(E)
        K2 = O @ (Ep @ np.linalg.inv(E)) @ V
        nz = np.sort_complex(np.linalg.eigvals(K2)[np.argsort(-np.abs(np.linalg.eigvals(K2)))[:8]])
        assert np.allclose(nz, np.sort_complex(np.linalg.eigvals(Ep)), atol=1e-6)
        assert abs(e2(Ep) - 1.0) < 1e-9
        assert abs(e2(flip_core(E, "all")) - (1 - e2(E))) < 1e-9
        assert np.allclose(np.sort(np.abs(np.linalg.eigvals(Ep).imag)), np.sort(np.abs(np.linalg.eigvals(E).imag)), atol=1e-8)
    print("c10_flip: (1)–(4) pass")


if __name__ == "__main__":
    main()
