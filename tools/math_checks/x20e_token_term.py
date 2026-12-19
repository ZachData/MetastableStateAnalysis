"""X20e: where a head's antisymmetric part A enters the token geometry (`trackC_writeup/design-X20.md`, row X20e in
`docs/EXTENDED_STATE.md`).

WHY THIS EXISTS
---------------
Phase 6's premise "A is dynamically neutral" was withdrawn, and Phase 2b's rotation test was an orthogonal-invariance
identity (`p2b_imaginary/math-2b.md` §3). The claim given to the user on 2026-12-17: in the attention dynamics
ẋ_i = M y_i (y_i = Σ_j P_ij x_j, token i's attention-weighted context), A moves the tokens' relative geometry unless
each context is parallel to its token. This check makes that exact before X20e measures anything.

WHAT IT SHOWS
-------------
1. d/dt ⟨x_i, x_k⟩ = ⟨x_k, M y_i⟩ + ⟨x_i, M y_k⟩, and A's part of it is
   a_ik = ⟨x_k, A y_i⟩ + ⟨x_i, A y_k⟩ (symbolic, d = 3).
2. With y_i = x_i for every token (no mixing), a_ik = 0 for every pair: A then moves the whole cloud by one common
   rotation and changes no inner product. Phase 2b's frame, which rotated every token by the same matrix, could only see
   this case.
3. With y_i = c_i x_i (contexts parallel to their own tokens), a_ik = (c_i − c_k) ⟨x_k, A x_i⟩: still nonzero for a pair
   unless c_i = c_k. So "parallel contexts" is not enough on its own. A is neutral for every pair only when every
   token's context is the same multiple of the token.
4. On the diagonal (i = k): a_ii = 2 ⟨x_i, A y_i⟩. It vanishes when y_i ∥ x_i, but also whenever A y_i ⊥ x_i, so the
   earlier "only when" was wrong: the condition is sufficient, not necessary.
5. Numerically, with random weights: A's share of the pair rate grows as attention mixes. |A's part| / |S's part| is
   ≈ 0.14 when each token puts ≈ 0.76 of its attention on itself, and 0.7–0.9 under uniform attention. So the size of
   A's effect on the geometry is set by how far each context is from its own token.

WHAT IT DOES NOT PROVE
----------------------
- How large a_ik is on real activations, or against S's part (X20e's measurement).
- Anything about LayerNorm, the MLPs or the residual stream's other writes, which this linear model leaves out.
- That a nonzero a_ik moves clusters: it changes pair inner products, not necessarily cluster membership.
"""

import numpy as np
import sympy as sp

d = 3
X = [sp.Matrix(d, 1, lambda r, _, t=t: sp.Symbol(f"x{t}{r}", real=True)) for t in range(2)]
Y = [sp.Matrix(d, 1, lambda r, _, t=t: sp.Symbol(f"y{t}{r}", real=True)) for t in range(2)]
M = sp.Matrix(d, d, lambda r, c: sp.Symbol(f"m{r}{c}", real=True))
S, A = (M + M.T) / 2, (M - M.T) / 2
ip = lambda u, v: (u.T * v)[0]

# --- 1. the rate of ⟨x_i, x_k⟩ under ẋ = M y, and its split -------------------------------------------------------
rate = ip(X[1], M * Y[0]) + ip(X[0], M * Y[1])
s_part = ip(X[1], S * Y[0]) + ip(X[0], S * Y[1])
a_part = ip(X[1], A * Y[0]) + ip(X[0], A * Y[1])
assert sp.expand(rate - s_part - a_part) == 0

# --- 2. y = x: A's part vanishes for every pair ------------------------------------------------------------------------
assert sp.expand(a_part.subs({Y[t][r]: X[t][r] for t in range(2) for r in range(d)})) == 0

# --- 3. y_i = c_i x_i: A's part is (c_i − c_k) ⟨x_k, A x_i⟩ -------------------------------------------------------------
c0, c1 = sp.symbols("c0 c1", real=True)
sub = {Y[0][r]: c0 * X[0][r] for r in range(d)} | {Y[1][r]: c1 * X[1][r] for r in range(d)}
assert sp.expand(a_part.subs(sub) - (c0 - c1) * ip(X[1], A * X[0])) == 0

# --- 4. the diagonal: 2⟨x, A y⟩ vanishes for some y not parallel to x ---------------------------------------------------
g = np.random.default_rng(20261217)
Mn = g.standard_normal((6, 6))
An = 0.5 * (Mn - Mn.T)
x = g.standard_normal(6)
y = g.standard_normal(6)
w = An.T @ x                                                 # ⟨x, A y⟩ = ⟨Aᵀ x, y⟩: remove y's component along Aᵀx
y_perp = y - (w @ y) / (w @ w) * w
assert abs(x @ An @ y_perp) < 1e-12 and abs(abs(x @ y_perp) / (np.linalg.norm(x) * np.linalg.norm(y_perp)) - 1) > 1e-3

# --- 5. A's part grows with mixing: self-dominated attention (y ≈ x) hides it, uniform attention shows it ----------
def a_over_s(beta: float, reps: int = 50, n: int = 12, dd: int = 16) -> float:
    rs = []
    for _ in range(reps):
        Xn = g.standard_normal((n, dd))
        Mn = g.standard_normal((dd, dd)) / np.sqrt(dd)
        Sn, An = 0.5 * (Mn + Mn.T), 0.5 * (Mn - Mn.T)
        L = beta * Xn @ Xn.T / np.sqrt(dd)
        P = np.exp(L - L.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        Yn = P @ Xn
        a = Xn @ An @ Yn.T
        a = a + a.T                                          # a_ik = ⟨x_k, A y_i⟩ + ⟨x_i, A y_k⟩
        s = Xn @ Sn @ Yn.T
        s = s + s.T
        off = ~np.eye(n, dtype=bool)
        rs.append(np.abs(a[off]).mean() / np.abs(s[off]).mean())
    return float(np.median(rs))

ratios = {b: a_over_s(b) for b in (1.0, 0.3, 0.0)}     # self-weight ≈ 0.76, 0.22, 1/12
assert ratios[1.0] < ratios[0.3] < ratios[0.0] and ratios[1.0] > 0.05 and ratios[0.0] > 0.5, ratios
ratio = ratios[0.0]

print(f"x20e_token_term: the rate of ⟨x_i, x_k⟩ splits into S's and A's parts; A's vanishes for every pair when y = x, "
      f"is (c_i − c_k)⟨x_k, A x_i⟩ when y_i = c_i x_i; the diagonal condition is sufficient, not necessary; with "
      f"uniform mixing |A's part| / |S's part| = {ratio:.2f}, self-dominated {ratios[1.0]:.2f} — all hold")
