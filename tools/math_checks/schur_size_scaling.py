"""How a Schur block's Frobenius norm grows with its size: the coefficient in figure 13's
size correction (`trackC_writeup/c2_grid.py`, Blocked 116; `/challenge-pr` on #444).

`schur_cond` is ‖T₊₊‖_F / ‖T₋₋‖_F over the whole upper-triangular diagonal blocks of the real
Schur form (`p2_eigenspectra/weights.py`). Figure 13 subtracts ½ log₁₀(d₊/d₋).

Checks (exact, sympy):

1. A d×d upper-triangular block whose d(d+1)/2 entries are i.i.d. with variance σ² has
   E‖T‖_F² = σ² d(d+1)/2, so log ‖T‖ grows like log d (coefficient 1) for large d, not ½ log d.
2. Only the diagonal (d entries) gives E‖T‖_F² = σ² d, coefficient ½: the ½ in figure 13 is the
   eigenvalue-only scaling, so it under-corrects a block that carries its strictly upper part.
3. Numeric: the local slope of log ‖T‖_F on log d between d and 2d, for d = 2..512 (→ 1).

Not proved: that the trained OV blocks' entries are i.i.d. or equal-variance across blocks (the
fitted slope on the real cells is 1.52 > 1, so they are not); nothing about which coefficient
figure 13 should use. The empirical slope and correlation are in `status-C.md` "Figure 13".
"""
import sympy as sp

d, s2 = sp.symbols("d sigma2", positive=True)

# 1. full triangle: sum of d(d+1)/2 variances
full = s2 * d * (d + 1) / 2
assert sp.simplify(sp.Sum(s2 * (d - sp.Symbol("i") + 1), (sp.Symbol("i"), 1, d)).doit() - full) == 0
coef_full = sp.limit(sp.log(sp.sqrt(full)) / sp.log(d), d, sp.oo)
assert coef_full == 1, coef_full

# 2. diagonal only
diag = s2 * d
coef_diag = sp.limit(sp.log(sp.sqrt(diag)) / sp.log(d), d, sp.oo)
assert coef_diag == sp.Rational(1, 2), coef_diag

# 3. finite-d slope of log‖T‖ against log d for the full triangle (σ² = 1)
for n in (2, 8, 32, 128, 512):
    norm = lambda m: sp.sqrt(sp.Integer(m) * (m + 1) / 2)          # noqa: E731
    slope = sp.N((sp.log(norm(2 * n)) - sp.log(norm(n))) / sp.log(2))
    print(f"d = {n:>3} → {2 * n:>4}: local slope of log‖T‖_F on log d = {float(slope):.3f}")
print("full triangle: coefficient 1; diagonal only: ½ (figure 13 uses ½)")
