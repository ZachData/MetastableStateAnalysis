# Track C — design (Stage 1 FROZEN 2026-12-20 16:20, amended): C8′ (s3x), what in the foreign state sets the amount through

**Frozen (Stage 1) by the user 2026-12-20 ≈ 16:15, Blocked 255 (b), with one amendment before anything was computed:
"orders" is |ρ_s| ≥ 0.9 over all six states, not ρ_s = ±1** (`docs/state_log.md` "Decided 2026-12-20 16:15";
bound checked in `tools/math_checks/s3x_orders_bound.py`). Everything else stands as proposed. Stage 2 stays the user's.

**Proposed 2026-12-20 14:10** by Claude, from (s3i)'s Parked item ("what in m sets the amount"), during the user's
"continue … until at least 4pm". Nothing in it had been computed at the freeze. Tier 1. Scan: `lit-C8s.md` "Added 2026-12-20 for (s3x)" (three searches, summaries only). It found no
source on a foreign optimiser state's pass-through, so this is not a replication. It argues for the preconditioned
metric (K1′ beside, below). The two papers were then read ([H]): both criteria are v-only (see the λmax(D_X H) beside).
Budget: **Stage 1: 1 unit (≈ 30 GPU-min + CPU); Stage 2, only if the user opens it after Stage 1: 1 unit +
close-out (two rebuilds and their arms, ≈ 7 GPU-h).** Exit: Stage 1's table written, or a check refuses.

## The question

Four matched foreign Adam states of A0's age let 0.19, 0.33, 0.59 and 0.63 of E's excess through (`status-C.md`
"C8′ (s3i)"). (s3t) and (s3w) put the spread mostly in m. The two summaries tried, the carried-direction cosine with
A0's own and the √v correlation, are both measured *between states*. Neither orders S (ρ ±0.2 over four points).
**Does a summary of what the foreign step does *at A0's 256 weights* order S?** The 1.58× bump acts there, so an
overshoot should depend on the step's curvature and descent at those weights, not on the step's angle to A0's own.
Could change whether "the amount through" has a state-level predictor worth a held-out test (Stage 2), or whether
the C8′ foreign-state line closes at "a spread nothing measured predicts".

## Stage 1 (description; the candidates are fixed here, before any is computed)

States, six points: **E** (A0's own 256 state, S 5.00), **XA** (T288_3's 288 state, 0.46), **F, G, H, I** (rebuilt,
orders 3–6: 0.97, 2.93, 3.17, 1.64). For each, d_X = Adam's carried direction m̂ / (√v̂ + ε) at the state's own step
count (`c8ps3f_beside.direction`, unchanged), as one vector over all parameters. All at **A0's 256 weights**, on U2's
64 held rows (batches A ∪ B; `c8_sharp.held_batch`, `hvp_fn` unchanged; fp32, as C8′ (c)).

| | candidate | what it reads |
|---|---|---|
| **K1** | q_X = d_Xᵀ H d_X / d_Xᵀ d_X | the curvature along the foreign step |
| **K2** | a_X = −gᵀ d_X / (‖g‖ ‖d_X‖) | how far the foreign step points downhill |
| **K3** | ΔL_X = −η gᵀ d_X + ½ η² d_Xᵀ H d_X, η = 1.58 × A0's lr at 257 | the second-order loss change of one bumped step |

**Read:** Spearman's ρ of each candidate with S over the six states, and over the four rebuilt ones. A candidate
**"orders"** if **|ρ| ≥ 0.9 over all six** (the user's amendment at the freeze; on six points that allows exactly one
adjacent swap, ρ = 33/35 ≈ 0.943; two swaps give 0.886 and fail; was ρ = ±1). **Three candidates on six points:** under
exchangeability the chance one of them orders all six is ≤ 3 × 12 / 720 = 0.05 (was 3 × 2 / 720 ≈ 0.008; exact count in
`tools/math_checks/s3x_orders_bound.py`), but this is post hoc, because all six S values are known. ρ = ±1 is reported
beside. So Stage 1 is
description: it can only nominate a candidate for Stage 2.

**Known answers (each refuses):** the HVP is symmetric (uᵀHv = vᵀHu for two seeded random u, v, within 1e-3
relative); it matches a central finite difference of the gradient along each d_X (dᵀ[g(w + εd) − g(w − εd)] / 2ε,
within 1 %); g is finite and equals the autograd gradient of the same loss; every d_X is
finite and has the same parameter order as the weights; E's d is A0's own saved state (sha256 matched to the arms').

**Beside:** K1–K3 by group (MLP, attention, other); ‖d_X‖ / ‖d_E‖; **K1′**, K1 under the foreign state's own
preconditioner (d_Xᵀ P_X^½ H P_X^½ d_X / d_Xᵀ d_X, P_X = 1 / (√v̂_X + ε)). Adam's stability is set by the
preconditioned sharpness (Cohen et al. 2207.14484; scan `lit-C8s.md` 2026-12-20). K1′ is beside, not a fourth
candidate, to keep the count at three. Also beside: **λmax(D_X H)**, the foreign-preconditioned sharpness that both
scanned papers use as Adam's stability criterion (2609.18314 Lemma 1; 2207.14484 §4), from 20 Lanczos steps. It
depends on the state only through v, and (s3t) and (s3w) put the spread mostly in m. So it is the v-side control:
if it orders S where K1–K3 do not, the m-reading needs a second look.

## Stage 2 (the user's, after Stage 1)

If one candidate orders all six, freeze its rule (S's interval from its two neighbours, as (s3h)'s `predicted_interval`,
which failed there for c) and **rebuild two new states** (order seeds 7 and 8, (s3i)'s recipe, gate and arms). Predict
both before their arms train. Two held-out hits would make the candidate a working predictor. One hit would be
"not separated". Without such a candidate, Stage 2 is not proposed, and the line closes at "a spread nothing measured
predicts".

## No `tools.design_preflight` report

The design is proposed, not frozen, and nothing in it has been computed. The instrument parts are U2's HVP and batches
(`c8_sharp`, with known outputs in C8′ (c)) and (s3f)'s `direction`, all unchanged. The new parts are three scalar
reductions with the known answers above. A preflight (a planted ordering over six synthetic states, to check that
the Spearman read recovers it) is owed **before the freeze**, if the user takes (a).

## Not established, by design

A first-order and second-order view of one step; the bump lasts 16 steps, and Adam's moments change during it.
H is measured on 64 held rows, not the arms' training batches. Six points with known S. One recipe and age.

## Worth challenging

1. **Why not the top-k Hessian eigenspace mass** (C8′ (c)'s spectrum)? K1 is its weighted sum over the whole
   spectrum and needs no Lanczos at A0's 256; a top-12 projection is the natural beside if K1 orders.
2. **Six points, three candidates.** A larger list would find an ordering by chance. Three is the smallest set covering
   curvature, descent and their combination.
3. **E and XA are not matched states** (E is A0's own; XA is 32 updates older). Dropping them leaves four points, where
   ρ = 1 has a 1 / 24 chance. Keeping them tests whether one candidate spans the whole range, 0.09 to 1.
