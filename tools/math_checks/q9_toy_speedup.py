"""X16 Q9's toy (`MATH_TRAINING_SYMMETRY.md` §14): how much faster a product s = u v starts when (u, v) is rescaled
to (α u, v / α), which leaves s and the loss unchanged.

WHAT IT SHOWS
-------------
1. Gradient descent: ds = −η L′(s) (u² + v²) + O(η²). With u² = v² = σ² at init, the rescaled product moves
   (α² + α⁻²)/2 times as fast as the balanced one: 8.03 for α = 4 and for α = 1/4.
2. Sign steps (the large-gradient idealisation of Adam): ds = −η sign(L′) (|u| + |v|) + O(η²), so the factor is
   (α + α⁻¹)/2: 2.125.

WHAT IT DOES NOT PROVE
----------------------
- That an induction circuit's onset scales by either factor: the toy rescales only the OV pairs, the circuit also
  needs QK to move, and the factor applies to the initial motion only.
- Anything about matrices whose two sides are not equal in norm, or about Adam's moment estimates.
"""
import sympy as sp


def main() -> None:
    a, s, eta, g = sp.symbols("alpha sigma eta g", positive=True)
    u, v = a * s, s / a
    # gradient descent on L(u v): du = -eta g v, dv = -eta g u, with g = L'(uv)
    du, dv = -eta * g * v, -eta * g * u
    ds = sp.expand((u + du) * (v + dv) - u * v)
    first = ds.coeff(eta, 1)
    gd = sp.simplify(first / first.subs(a, 1))
    assert sp.simplify(gd - (a**2 + a**-2) / 2) == 0
    # sign steps: du = -eta sign(g) sign(v), dv = -eta sign(g) sign(u), for g, u, v > 0
    ds_sign = sp.expand((u - eta) * (v - eta) - u * v)
    first = ds_sign.coeff(eta, 1)
    sg = sp.simplify(first / first.subs(a, 1))
    assert sp.simplify(sg - (a + a**-1) / 2) == 0
    for alpha in (4, sp.Rational(1, 4)):
        print(f"alpha={alpha}: gradient descent x{float(gd.subs(a, alpha)):.3f}, sign steps x{float(sg.subs(a, alpha)):.3f}")
    assert float(gd.subs(a, 4)) == 8.03125 and float(sg.subs(a, 4)) == 2.125


if __name__ == "__main__":
    main()
