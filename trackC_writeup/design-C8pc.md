# C8′ (c) — where λ_P's top eigenvector lives, and the settled 2–3× (design)

**Opened 2026-12-19** on the user's "continue from state for a minimum of 10hrs", from `docs/EXTENDED_STATE.md` X9
(not held by any Blocked item: Blocked 184 was decided 2026-11-29; the row's only condition is "tier 1 at most"). C8
U2's Parked item (`status-C.md` "C8 unit 2"). Tier 1 at most, description; nothing registered, and P-SCH9's scoring is not
reopened. **Frozen before any output** (this file's first commit). Budget: 1 unit (≈ 1.5 GPU-h); exit: the labels
below, or a known answer refusing.

**Closed 2026-12-19 at its budget: Q1 "curvature", Q2 "minibatch-inflated"** (`status-C.md` "C8′ (c) on one page").

## The question

C8 U2 found Adam's preconditioned sharpness λ_P highest at each re-run's start (F2 156× the threshold 38/η at step 20,
BP2 523× at 257), so a first-crossing rule dates the restart. Its stated hole: a coordinate with tiny but non-zero v
has a huge P⁻¹ = 1/(b₁(√v̂ + ε)), and the early states have the most such coordinates (embedding rows few batches have
touched). **(Q1) Are the early peaks the instrument's (carried by near-zero-v coordinates) or curvature?** **(Q2) Is
the settled 2–3× a minibatch artefact (the 32-row Hessian erring high)?**

## States

U2's re-runs (`Mets_hdd_storage/c8/u2`), checkpoints and saved v: **early peaks** F2 20, BP2 257; **settled** F2 128,
BK2 384; beside F2 4, F2 48, BP2 280. (F2 128 is added to the Parked list so that the settled level has two states.)

## Measurements (fixed now; U2's instrument `c8_sharp` unchanged: its operator, batch, Lanczos, seed, tolerances)

Per state:

- **M0**: λ_P as U2 (coordinates with v = 0 masked). Known answer against U2's `lam.jsonl`.
- **M1**: the top Ritz vector u of P^{-1/2} H P^{-1/2}, by a second Lanczos pass with the same seed (u = Σ s_j q_j from the
  first pass's tridiagonal eigenvector), with its residual ρ_u = ‖A u − μ u‖ / |μ|. Its mass Σ u² by **class**: the
  near-zero-v coordinates (below), the rest; and by **group**: `embed_in`, `embed_out`, attention (QKV, dense), MLP,
  LayerNorm.
- **Near-zero v** (the floor, placed now): a coordinate whose √v̂ (v̂ = v / (1 − β₂^k)) is below **1/100 of the
  median √v̂ over all non-zero coordinates** of the model, i.e. whose P⁻¹ is over ≈ 100× the median's. Beside: the
  ε-dominated coordinates (√v̂ < ε).
- **M2**: λ_P with the near-zero-v coordinates masked as well (D = 0 there, as U2 masks v = 0).
- **M3**: λ_P on a batch of **64** rows (U2's 32 and the next 32 of C4's held-out rows), all else as M0.

## The rule (fixed now)

Per early-peak state, with r_mask = M2 / M0 and m = u's mass on the near-zero-v class:

- **"instrument's"**: r_mask ≤ 0.5 and m ≥ 0.5;
- **"curvature"**: r_mask ≥ 0.8 and m ≤ 0.2;
- otherwise **"partly"**. (If the floor selects no coordinate, M2 = M0 and the state reads "curvature".)

Per settled state, with r_batch = M3 / M0: **"minibatch-inflated"** if r_batch ≤ 0.8; **"batch-stable"** if ≥ 0.95;
else **"partly"**. The same mask rule is reported beside.

**Readings:** Q1: "instrument's" or "curvature" if both early states agree, else "mixed". Q2: likewise over the two
settled states. Beside, no label moves: the beside states' rows, the group masses, λ_P / (38/η) for each M.

**The Ritz vector is read only if ρ_u ≤ 0.2**; otherwise m is "unresolved" and the early state reads "partly" unless
r_mask alone is ≤ 0.5 or ≥ 0.8 with the other condition unknown, which reads "partly" too.

## Known answers (refused otherwise)

| # | check | refuses when |
|---|---|---|
| K1 | M0 equals U2's recorded λ_P at the same state | relative difference > 2e-3 (U2's convergence is 1e-3 twice running) |
| K2 | u's Rayleigh quotient equals M0 | relative difference > 1e-3 |
| K3 | M3's batch's first 32 rows hash to U2's `batch_sha256` | any difference |
| K4 | every M converged (U2's rule) | not converged |

## No `tools.design_preflight` report (argued before the freeze)

The labels are thresholds on ratios at single states, with no null distribution to band and no state whose answer is
known (U2's G-quad already checked the instrument on planted spectra). The bars (0.5, 0.8; 0.8, 0.95; mass 0.5, 0.2)
are placed, not calibrated; the readings are tier 1 at most, as the row requires.

## Lean (before any output)

Q1 "partly" (40 %), "instrument's" (35 %), "curvature" (25 %): 523× at BP2's first update looks like a denominator
effect, but U2 masked v = 0 already. Q2 "batch-stable" (45 %): a 2× batch moves the top eigenvalue of a sum of many
rows little; the 2–3× is likelier Adam running above its threshold.

## Not established by design

One seed per arm, U2's re-runs only; one floor (1/100 of the median), with the ε floor beside; a 2× batch, not the full
loss; λ_P is the preconditioner at the saved v, not along the trajectory; nothing about P-SCH9's registered scoring.

## Code and records

`trackC_writeup/c8p_c.py` (`run`, `read`); records `data/trackC/c8p/2026-12-19-c/`. Re-run: `python -m
trackC_writeup.c8p_c run` (GPU ≈ 1.5 h), `read`.
