"""S4′: a fresh toy's loss is ln V + σ²/2, not ln V (`trackS_subspace/design-S4p.md`, U1's (i)).

WHY THIS EXISTS
---------------
U1's known answer (i) was drafted as "a fresh init's step-0 loss within 2 % of ln 5000 = 8.52".
Measured on `s4.toy_init` (seeds 0–2, depths 2 and 4, random tokens): 8.82–8.83, 3.6–3.7 % above;
R2's own step-1 checkpoint reads 8.833. The draft's premise (uniform logits at init) was wrong.

WHAT IT SHOWS
-------------
1. **The logits' spread at init is σ = 0.8 exactly**, for any d: the final LayerNorm (weight 1,
   bias 0) gives each token a row with mean 0 and mean square 1 over d coordinates; each W_U column
   has d independent entries N(0, (0.8/√d)²); b_U = 0. So a logit z_v = Σ_k u_k W_kv has variance
   Σ_k u_k² (0.64/d) = 0.64. Checked symbolically.
2. **E[e^z] = e^{σ²/2}** for z ~ N(0, σ²) (the Gaussian moment generating function at 1). Checked
   symbolically by integration.
3. Hence, as V → ∞, log Σ_v e^{z_v} = ln V + log((1/V) Σ_v e^{z_v}) → ln V + σ²/2 (law of large
   numbers), and E[z_target] = 0, so the expected loss → ln V + σ²/2 = 8.837 at V = 5000, σ = 0.8.

WHAT IT DOES NOT SHOW
---------------------
- The finite-V correction (Jensen on the log of a sample mean of V = 5000 log-normal terms; of
  order Var(e^z)/(2V e^{σ²}) ≈ 1e-4 here) is not bounded symbolically; the numeric draw below
  covers V = 5000 at σ = 0.8.
- The 1024 Shortformer attention layers' effect on the final state is not modelled: the final LN
  re-normalises whatever the blocks add, so (1) holds for any residual; the tokens' logits are not
  independent across positions, which does not change the per-position expectation.
"""
import math

import numpy as np
import sympy as sp


def main() -> None:
    d = sp.Symbol("d", positive=True, integer=True)
    s = sp.Rational(4, 5) / sp.sqrt(d)
    # (1): Var z = Σ_k u_k² s² with Σ_k u_k² = d (mean square 1)
    var = sp.simplify(d * s ** 2)
    assert var == sp.Rational(16, 25), var
    # (2): E[e^z], z ~ N(0, σ²)
    z, sg = sp.Symbol("z", real=True), sp.Symbol("sigma", positive=True)
    mgf = sp.integrate(sp.exp(z) * sp.exp(-z ** 2 / (2 * sg ** 2)) / (sg * sp.sqrt(2 * sp.pi)), (z, -sp.oo, sp.oo))
    assert sp.simplify((mgf - sp.exp(sg ** 2 / 2)).rewrite(sp.erf)) == 0
    target = math.log(5000) + 0.64 / 2
    # (3) numerically at V = 5000, σ = 0.8
    rng = np.random.default_rng(0)
    zz = rng.standard_normal((2000, 5000)) * 0.8
    lse = np.log(np.exp(zz).sum(1))            # E[z_target] = 0 exactly; its draw only adds noise
    assert abs(lse.mean() - target) < 5e-3, (lse.mean(), target)
    print(f"var {var}; E[e^z] = exp(σ²/2); ln 5000 + 0.32 = {target:.4f}; drawn {lse.mean():.4f}")


if __name__ == "__main__":
    main()
