"""X20: a head's antisymmetric energy share is fixed by its non-normality and its spectrum's rotation share
(`trackC_writeup/design-X20.md` "The math"; `docs/EXTENDED_STATE.md` §1 "X20").

WHY THIS EXISTS
---------------
X20's rows asked how much of each head's OV map M = O_h V_h is rotation, as ‖A‖_F² / ‖M‖_F² with A = (M − Mᵀ)/2.
X19a measured the spectrum's rotation share ρ = Σ (Im λ)² / Σ |λ|², and X19a″ measured the departure from
normality η = 1 − Σ |λ|² / ‖M‖_F². This check shows that the three are one quantity: the antisymmetric share is a
function of η and ρ alone, so a φ sweep cannot say anything those two have not.

WHAT IT SHOWS
-------------
1. For any real square M, ‖A‖_F² = ½ (‖M‖_F² − tr(M²)) (symbolic, 3 × 3).
2. tr(M²) = Σ λ_i², and for a real M that sum is real and equals Σ (Re λ)² − (Im λ)² (conjugate pairs cancel the
   cross terms). So with φ = ‖A‖_F² / ‖M‖_F²:  **1 − 2φ = (1 − η)(1 − 2ρ)**, exactly.
3. Hence |1 − 2φ| ≤ 1 − η: a strongly non-normal map has φ near ½ whatever its spectrum does. At X19a″'s turned
   heads (η 0.875 at 1000) φ is confined to [0.4375, 0.5625]; at init (η 0.97) to [0.485, 0.515].
4. A planted strictly non-normal map (W ⟂ R, M = O V with col(O) ⟂ row(V)) is nilpotent: η = 1, φ = ½ exactly.
   Its antisymmetric half is not a rotation: it is transport from the read subspace into a different write
   subspace, split equally between S and A.

WHAT IT DOES NOT PROVE
----------------------
- What the non-normal part does in the forward pass, or whether the dynamics feel it (the token term in X20e).
- That a high read–write overlap implies a normal map: overlap is a subspace statement, η weighs singular values.
- Anything about QK's form under RoPE (the identity holds for any real square matrix, so for W_Qᵀ W_K at
  offset 0; RoPE makes the form depend on the offset).
"""

import numpy as np
import sympy as sp

# --- 1. ‖A‖² = ½(‖M‖² − tr M²), symbolic -----------------------------------------------------------
n = 3
M = sp.Matrix(n, n, lambda i, j: sp.Symbol(f"m{i}{j}", real=True))
A = (M - M.T) / 2
fro2 = lambda X: sum(x ** 2 for x in X)
assert sp.expand(fro2(A) - (fro2(M) - (M * M).trace()) / 2) == 0

# --- 2. 1 − 2φ = (1 − η)(1 − 2ρ), numeric on random real matrices of several shapes --------------------
g = np.random.default_rng(20261217)
for d, k in ((8, 8), (64, 16), (256, 64)):
    for _ in range(20):
        O, V = g.standard_normal((d, k)), g.standard_normal((k, d))
        Mn = O @ V
        lam = np.linalg.eigvals(V @ O)                     # M's nonzero eigenvalues
        f2 = float(np.sum(Mn ** 2))
        phi = float(np.sum((0.5 * (Mn - Mn.T)) ** 2)) / f2
        eta = 1.0 - float(np.sum(np.abs(lam) ** 2)) / f2
        rho = float(np.sum(lam.imag ** 2)) / float(np.sum(np.abs(lam) ** 2))
        assert abs((1 - 2 * phi) - (1 - eta) * (1 - 2 * rho)) < 1e-9, (d, k, phi, eta, rho)
        assert abs(np.sum(lam ** 2).imag) < 1e-8 * f2
        assert abs(1 - 2 * phi) <= 1 - eta + 1e-12

# --- 3. the bound's endpoints: a normal real-spectrum map (φ = 0) and a normal pure rotation (φ = 1) -----------
Q, _ = np.linalg.qr(g.standard_normal((32, 32)))
D = np.diag(g.uniform(-2, 2, 32))
Ms = Q @ D @ Q.T
assert np.sum((Ms - Ms.T) ** 2) < 1e-20
Z = g.standard_normal((32, 32))
Ma = Q @ (Z - Z.T) @ Q.T
lam = np.linalg.eigvals(Ma)
assert np.allclose(lam.real, 0, atol=1e-10) and np.allclose(np.sum((0.5 * (Ma + Ma.T)) ** 2), 0, atol=1e-18)

# --- 4. read ⟂ write: nilpotent, η = 1, φ = ½ ------------------------------------------------------------
d, k = 128, 16
B, _ = np.linalg.qr(g.standard_normal((d, 2 * k)))
O = B[:, :k] @ g.standard_normal((k, k))                  # writes into span(B[:, :k])
V = g.standard_normal((k, k)) @ B[:, k:].T                 # reads span(B[:, k:])
Mn = O @ V
assert np.allclose(Mn @ Mn, 0, atol=1e-10)
f2 = float(np.sum(Mn ** 2))
assert abs(float(np.sum((0.5 * (Mn - Mn.T)) ** 2)) / f2 - 0.5) < 1e-12
assert np.max(np.abs(np.linalg.eigvals(V @ O))) < 1e-10

# --- 5. the turned heads' window: η 0.875 confines φ to [0.4375, 0.5625] --------------------------------
assert (1 - (1 - 0.875)) / 2 == 0.4375 and (1 + (1 - 0.875)) / 2 == 0.5625

print("x20_antisym_share: ‖A‖² = ½(‖M‖² − tr M²); 1 − 2φ = (1 − η)(1 − 2ρ); |1 − 2φ| ≤ 1 − η; read ⟂ write gives "
      "η = 1, φ = ½ — all hold")
