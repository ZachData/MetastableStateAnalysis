# Track C — design: C8′ (r″), state against displacement on saved states (the first step of (r′))

**Opened 2026-12-07** on the user's "keep working … at least 3hrs", from `/challenge-pr` on #471,
round 2, finding 3: (r) could not separate the state's sharpness from the step's size, and its
½ λ d² is only an upper bound. Claude's pick, the user's to overrule. Tier 1, description. Code
`c8prpp.py` (rules in it, pure functions tested in `tests/test_trackC_c8prpp.py`), pushed before any
number. No training; GPU ≈ 2 min.

## The measurement (a 2 × 2, the third order, at 1.58)

States: **θ_256** (every early arm's start) and **θ_288** (BK_3 at 288, every late arm's start).
Displacements, from (r)'s weight distances: **d_E** = θ_BKd158_3(280) − θ_BK_3(280) (early, +24) and
**d_L** = θ_BKLd158_3(312) − θ_BK_3(312) (late, +24). For each state s and displacement d, on U2's
fixed batch (`c8_sharp.held_batch`), float32:
- **q(s, d)** = dᵀH(θ_s)d / ‖d‖², the curvature along d (`c8_sharp.hvp_fn`, one H·v);
- **ΔL(s, d)** = L(θ_s + d) − L(θ_s), the loss the same displacement costs at that state.

## The read (rules fixed here)

**Check (refusing the read):** q(s, d) ≤ λ_raw(s) × 1.02 at both states ((r)'s 100.4 and 12.7; a
Rayleigh quotient cannot exceed the top eigenvalue by magnitude; 2 % for (r)'s power-iteration
tolerance). A failure makes the read descriptive.

**R_state** on the curvature ratios r_q(d) = q(256, d) / q(288, d) for d ∈ {d_E, d_L}: both ≥ 2 →
"the early state is sharper along both arms' displacements (≥ 2×)"; both ≤ 0.5 → "the late state is
sharper along both"; else "the state's curvature along the arms' displacements is not ≥ 2× either
way for both".

**R_cost** on the loss ratios r_L(d) = ΔL(256, d) / ΔL(288, d): if any ΔL ≤ 0 → "a displacement
lowers the loss at a state: not read"; both r_L ≥ 2 → "the same displacement costs more loss at the
early state (≥ 2×)"; both ≤ 0.5 → "costs more at the late state"; else "not ≥ 2× either way for both".

**Beside, described only:** the displacement term at fixed state, ΔL(s, d_E) / ΔL(s, d_L) and
q(s, d_E) / q(s, d_L); ‖d_E‖, ‖d_L‖; the 7× of (p″)'s loss response.

**Seen before.** (r)'s λ_raw at both states and the two distances; no curvature along a displacement,
no loss at a displaced state. **Lean:** R_state "early sharper" ≈ 75 % (λ_raw 8×, but a
displacement need not lie near the top eigenvector); R_cost "more at the early state" ≈ 65 %; a ΔL ≤ 0
≈ 15 % (the arms' displacements are trained directions, and a step back toward the twin may lower
the loss at a state the twin had not reached).

**What it does not do.** It does not show the transient follows from either term: a displaced state
is not the arm's state. It is the static half of (r′).

**Exit and budget:** R_state and R_cost read; 1 unit with the close-out.

## Worth challenging

1. **The displacements are +24 states**, after the window, so each holds 8 updates of the arm's own
   dynamics (as (r)).
2. **One batch, one order, one factor.**
