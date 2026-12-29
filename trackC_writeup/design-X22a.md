# X22 stages A and B: the init's finite-width spread, what invariants see, and why the step-0 falls go

**Frozen 2026-12-28, before any output of this thread.** Tier 1; nothing registered. The user's pick (12-28 05:23,
`docs/state_log.md`): "X22 init plan, A+B". The plan is `docs/PLAN_INIT_TRANSPORT.md`; X1 (`MATH_TRAINING_SYMMETRY.md`
§20) and X3 at step 0 (`design-X22.md`) ran before the thread opened. Scan: `lit-X22.md`.

## The thread

| | |
|---|---|
| Exit condition | G1 (with X2 and X3-with-power), G2, G3 (X4, X5) and X8 each read by its rule, or stated as not reachable and why |
| Budget | **3 units**: A theory, B1 activations (X4, X5), B2 weights (X8). No training; X7 and stage C stay the user's |
| At the budget | it closes at what it knows |

## Unit A · G1: a spread around the recursion

**Question.** At step 0 the §20 recursion predicts no fall of E₁ at any layer, and finite width falls at layers 12–22
(§20.1). Does a closed-form spread around the recursion say how often?

### Derived before running

Block l adds Δ = X_{l+1} − X_l (n tokens × d) to the stream X_l, whose Gram matrix is G = X_l X_lᵀ. Given the
block's inner weights (QKV, MLP in), the columns of Δ are **exactly** iid N(0, D̂/d), because the two output matrices
are fresh Gaussians and biases are 0. D̂ concentrates on §20's increment

    D = (8d/5L²) · E_Ξ[A C Aᵀ] + (16d/L²) · k(C)

With F = ∂E₁/∂G at G + D, the one-layer change ΔE = E₁(X_{l+1}) − E₁(X_l) has, to first order in 1/d,

| term | value | where it comes from |
|---|---|---|
| mean μ | E₁(G + D) − E₁(G) | the recursion |
| σ²_cross | 4 tr(F G F D) / d | X Δᵀ + Δ Xᵀ |
| σ²_quad | 2 tr(F D F D) / d | Δ Δᵀ about its mean |
| σ²_head | (4/L²)² · H · Var over heads of tr(F A v vᵀ Aᵀ), v n × dh with rows of covariance (2/5) C | which attention patterns and values were drawn |
| σ²_mlp | (16d/L²)² · Var over neurons of (uᵀ F u) / 4d, u = gelu of a row-correlated Gaussian | which MLP features were drawn |

σ² is their sum, and all four are O(1/d) (H = d/64). E₁ is the repo's (β = 1, L2-normalised states, diagonal in).
P(a counted fall) = Φ((−10⁻³·E₁ − μ)/σ). Expectations over Ξ, v, u are Monte Carlo (48 samples of Ξ and v, 2000 of
u); the Monte Carlo error of μ's attention part is added to σ² (σ²_head · H/48).

**What it does not include.** Rotary (the recursion ignores it; A is drawn without it), LayerNorm's ε and the final
LayerNorm (they move cosines at O(1/d)), and second-order terms of E₁.

### Known answers (`tools/math_checks/x22_spread.py`; each refuses)

| | pass |
|---|---|
| K1 | F equals the finite-difference gradient of E₁ (float64), relative 1e-5 |
| K2 | σ_cross² + σ_quad² against 4000 draws of Gaussian Δ at a fixed X and D: sd within 5 % |
| K3 | the forward is `x22_step0.states` (its K1 on real weights, 3.4e-8), and D's two parts equal `tools.init_energy`'s recursion step on the same C within its Monte Carlo error |

### Cells and readings (fixed now)

Inputs: the 7 v1 prompts (2900 tokens), `pythia-410m`'s shape; the law's σ as `design-X22.md`. A **cell** is one
(weight set, prompt, layer). z = (ΔE_observed − μ)/σ, μ and σ computed **from that set's own states at that layer**.

| weight sets | n | cells |
|---|---|---|
| law draws (rng 20000+i, none seen) | 40 | 6720 |
| released step-0 checkpoints, seeds 0–9 | 10 | 1680 |
| planted: both output matrices' σ × 1.1 (rng 30000+i) | 10 | 1680 |
| planted: × 2 (rng 31000+i) | 10 | 1680 |

| # | reading | holds if |
|---|---|---|
| P1 calibration | the law draws' z | \|mean\| ≤ 0.2, sd in [0.85, 1.15]; per layer sd in [0.7, 1.35] on ≥ 22 of 24 layers |
| P2 counts, a priori | μ, σ from the **recursion's** G (no weights): expected V = Σ Φ over 168 cells | within max(25 %, 0.5 fall) of the mean V of `design-X22.md`'s 200 draws |
| P3 counts, conditional | Σ Φ with each set's own states, against its observed V | law draws: mean predicted and mean observed within max(25 %, 0.5) |
| P4 the released checkpoints (X3 with power) | the 10 seeds' mean z and sd z | **as the law** if both inside the 2.5–97.5 % range of the same two over 10 000 sets of 10 law draws; else **not as the law**, with the layers that carry it |

**Planted effect for P4:** the × 2 sets must read "not as the law" or P4 is refused. The × 1.1 sets say what P4 can
resolve: inside the range, "as the law" means only "not as far off as ×2". **Planted null:** the law draws themselves
(P1). Planted null fails if the theory's mean or spread is wrong at finite width (a missing term, rotary, the
linearisation, too few Monte Carlo samples): the draws are made by the forward, not by the formula under test. If P1
fails, P2–P4 are printed and labelled "uncalibrated".

### X2: does the fall rate go with 1/√d?

§20's two 64-token sequences (distinct; 16 ids repeated), L = 24, H = d/64, a fresh NumPy forward
(`tools.init_energy.forward`'s form): d = 256 (200 draws), 1024 (200), 4096 (30).

| reading | holds if |
|---|---|
| the rate shrinks | observed falls per draw (tolerance 10⁻³) do not rise from 256 to 1024 to 4096, and 4096 is below 256 |
| the theory has the rate | a-priori expected falls within max(30 %, 0.5) of observed at each d and sequence |

The plan's "reading against" is a rate that does not shrink. Sizes of the falls (largest and median relative drop)
are recorded.

## Unit A · G2: what a G-invariant description is

**Claim (known, `lit-X22.md`; checked here for Pythia's block, not claimed new).** The init law is exchangeable under
permutations of heads within a layer, of MLP neurons within a layer and of residual coordinates (one permutation for
the whole stream), and AdamW with a global-norm clip is equivariant to them. So, for a fixed data order, the law of
the trained weights is invariant under the same group: no particular head, neuron or coordinate can be where training
goes in distribution. Rotations do not carry over (Adam is coordinate-wise).

**Check** (`tools/math_checks/x22_perm.py`): a small GPT-NeoX (torch, CPU, float64), AdamW with weight decay and a
clip, 30 steps on fixed random tokens; training the permuted init gives the permuted weights (largest absolute
difference ≤ 1e-8). Control: the same with a random rotation of the residual stream must differ by more than 1e-3
(with SGD it must not).

**Amendment, before G2's check was written or run.** A rotation of the residual stream is not function-preserving
(LayerNorm has a gain and a bias per coordinate), so it controls nothing. The control is a random rotation of each
head's V/O internal basis (V_h → R V_h, O_h → O_h Rᵀ), which leaves the model's function exactly: under SGD training
must stay equivariant to it (≤ 1e-8), under AdamW it must not (> 1e-3).

**The description** (for X8): per layer, spectra that do not move under the group or under any function-preserving
change of basis: the non-zero eigenvalues and singular values of each head's OV = O_h V_h and the singular values of
QK; the singular values of the MLP's W_out W_in; the singular values of the embedding and unembedding.

**Correction (2026-12-28, after every output; PR #496's review).** The sentence above claims too much. Pythia's
LayerNorm has a gain per coordinate: doubling it and halving the weights that read it leaves the function and changes
OV's and QK's singular values. The spectra are invariant under the permutations and the per-head V/O rotations checked
here, not under every function-preserving change. X8's words are unchanged; what folding the gains in does to them is
read post hoc (`status-C.md` "X22 stage B").

## Preflight

`tools.design_preflight` omitted, argued: it models instruments over checkpoint series. Unit A's statistics are
calibrated on 40 law draws with two planted effects above.

## Lean (placed by Claude before any output)

| | P |
|---|---|
| P1 holds | 0.55 (the likely failure: per-layer sd at the first layers, or rotary) |
| P2 holds | 0.4 (the recursion's G against a finite-width stream; late layers drift) |
| P3 holds | 0.6 |
| P4 reads "as the law" | 0.8 |
| X2: the rate shrinks | 0.85 |
| G2's check passes | 0.95 |

## What it cannot say

Anything about training (steps 2–4 and after): that is unit B1. "As the law" is about ΔE₁ on 7 prompts, not about the
weights being Gaussian.
