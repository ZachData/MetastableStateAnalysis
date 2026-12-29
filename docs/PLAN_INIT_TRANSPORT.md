# Plan: is Pythia's init a bad region of weight space, and can the movement out of it be derived?

**Written 2026-12-27.** A plan, not a phase: nothing is registered. It opens as a phase only if the user says so
(exit condition and budget in §7). Self-contained, so a later session or a stronger model can start from it.

## 1. The user's question

Pythia starts from a random init. In early training the tokens' interaction energy (the Geshkovski particle
picture) rises or falls with depth. **Hypothesis (H-T):** the init sits in a region of weight space that is not
suited to training, and training transports the weights into a particular subspace; a run whose energy is monotone
in depth throughout would already be there. Goal: derive mathematically what moves, where, and why, and check it on
every model we have. Entry point: the source theory's question about random Q, K, V.

## 2. Facts that change the framing

| Point | What is so | Source |
|---|---|---|
| The init | IID Gaussian, biases 0: `small_init` σ = √(2/5d) (embeddings, QKV, MLP in), `wang_init` σ = 2/(L√d) (attention out, MLP out). Not Xavier | `p1d_cluster_ensemble/lit-1d.md` row 2 |
| The window | No seed has a violation at steps **8–64**. At steps 0–4 some do and some do not (§2.1). Falls return at 128 and break at 256–512 | `trackA_force/status-A.md` "A5" reading 4 and table; `p2_eigenspectra/status-2.md` "Headline result" |
| Monotone energy | A property of activations on given inputs. In weight space it cuts out a region (inequalities per layer and prompt), not a linear subspace | definition |
| The init already contracts | Random weights of Pythia's shape raise the mean token cosine from 0 to 0.56 over 24 blocks | `MATH_TRAINING_SYMMETRY.md` §20.1 |
| The first updates | Sign steps that add the unigram (next-token frequency) vector to every position | same, §9.3 |
| Forgetting | AdamW leaves e^{−λτ₁} of the init: 0.11 (410m), 6 × 10⁻⁴ (70m) at 143000 | same, §9.2, §8.5 |
| Removing the mean | Centred violations at β 3.5, seed 0: 59 at step 0, 4–5 at 32–128, 72–79 at 1000–4000. A shared vector alone does not explain this | `trackC_writeup/status-C.md`, the centred-cloud date row |

So "energy monotone" does not by itself mean "well placed": the init is mostly monotone already, and adding one
shared vector keeps it so. For rows y_i + a·u (y_i unit, u unit, ⟨y_i, u⟩ = p for all i, a ≥ 0 and a > −p),
cos_ij = 1 − (1 − ⟨y_i, y_j⟩)/(1 + 2ap + a²), which rises with a.

### 2.1 The steps before monotonicity (the user's focus, 2026-12-27)

`pythia-410m`, violations of E₁ summed over the 7 v1 prompts, at steps 0 / 2 / 4 (`status-A.md` A5 table):

| Falls somewhere in 0–4 | None |
|---|---|
| PolyPythias seeds 1 (2/2/0), 3 (6/6/8), 4 (0/0/1), 5 (2/2/0), 8 (5/5/5), 9 (1/2/4) | seeds 0, 2, 6, 7 |

- Seed 0 has 3 step-0 violations on the 8-prompt battery (`p1_mstate_tracking/design-1.md`): the count depends on the prompts.
- Checkpoint 1 equals checkpoint 0 (ramp rate 0), so steps 2–4 hold the first one to three updates (§9.3 of the math
  register). The falls are gone by checkpoint 8, after seven updates, in every seed.
- Whether the falls are above numerical noise is open (`status-2.md` V3, the sizes of ΔE).
- The monotone window ends long before OV's repulsive turn (1000–2000, a weight measurement): it does not last until then.

Questions this adds, first in stage B: **X0a**, do a seed's step-0 falls follow from its drawn weights (which
layers, which prompts, how large); **X0b**, what do the updates between checkpoints 4 and 8 change that removes them.

### 2.2 The hemisphere as the candidate property (2026-12-27)

**Measured.** No antipodal split: every layer after the embedding sits in one open half-space (410m, 27 checkpoints × 9
prompts, top 64 PCs, no null), and the embedding from step 1000; at steps 0–512 it fails at 64 PCs in 54 layer-states
and was passed only in full d, where that is free (`p1b_hemisphere/status-1b.md`). At 143000 the margin is 0.13–0.17 at layer 0 and
0.31–0.41 at the last (`PROJECT.md`, `claims/audits/p1c_e_hemisphere.json`).

**The yes/no is free when tokens N ≤ width d** (in general position), so only the margin carries information. For N
random unit vectors it is about √(1/N − 1/d) (0.031 at 512 in 1024; checked numerically, approximate where not all
hull weights are positive).

**A sufficient condition in the weights (to be written and checked).** The single-matrix case is published: Volpert
2026 (Mathematics 14, 3350), Proposition 2, keeps all tokens on one side of the left eigenvector of each real positive
eigenvalue of V, for softmax attention with a fixed score matrix, on the sphere, with no MLP or LayerNorm. Left to
do is the form with several heads, LayerNorm, biases, MLP and the residual step. Attention weights are
non-negative for every Q and K. With z = LN x = s·γ ⊙ P x + β (s > 0, P removes the coordinate mean) and
M_h = W_O^h W_V^h, a half-space {⟨w, x⟩ > 0} with w ⊥ 1 is kept by a block if, for every head, PΓM_hᵀ w = λ_h w with
λ_h ≥ 0, the constant terms (M_h β and the biases) have ⟨w, ·⟩ ≥ 0, and the MLP writes ⟨w, ·⟩ ≥ 0 there. Q and K do
not appear. It is sufficient, not necessary; it keeps tokens in a half-space and says nothing about energy rising at
each layer. For random OV no such w is expected on 410m (16 heads × rank 64 = d), though the tokens are in a
half-space anyway.

**X0c.** From weights alone: the smallest Σ_h ‖(PΓM_hᵀ − λ_h) w‖² over unit w ⊥ 1 and λ_h ≥ 0, per layer and
checkpoint, against step 0 and a planted w. Then whether the pole it finds is the one the activations sit around.

### 2.3 What the source papers give (read from the user's PDFs, 2026-12-27; theorem statements, not proofs)

| Paper | Result that bears here | Setting | Left open there |
|---|---|---|---|
| Geshkovski et al., 2312.10794 | Lemma 6.4: tokens in one open hemisphere reach one point exponentially, for any Q, K (only positivity of the weights is used). Thm 6.3: random starts with d ≥ n do so almost surely | V = I, no causal mask | Problem 2 (random Q, K, V), Problem 5 and §9 (general matrices) |
| Yi, 2611.39030 | With distinct positive eigenvalues of V, scores can hold tokens off ±top eigenvector: stable constructions, three clusters ≥ 90° apart. A repeated top eigenvalue gives consensus in stated regimes | causal, one fixed head, no MLP | the general repeated case; it says trained models do not satisfy its hypotheses |
| Altafini, 2511.11553 | Consensus at the top eigenvector is always stable; bipartite and clustering equilibria can also be stable; no Lyapunov function found | V symmetric | basins |
| Volpert 2026 | Prop. 2 above; for λ₁ < 0 tokens spread even inside a hemisphere; a Lyapunov function for one cluster with an aligned MLP | one fixed V, sphere | training, where V and A change (its stated outlook) |
| Li & Altafini, 2612.13356 (survey) | Early in training attention may be near uniform, the flow then tilting tokens to V's top direction; multistability has not appeared with several heads in their simulations | survey | how a real transformer avoids consensus; causal equilibria |

So, under the sufficient condition above, Q and K do not decide whether a half-space is kept; they can decide where tokens end up inside the model class
(Yi). None of the five treats several heads with different V, or training.

## 3. Random Q, K, V: what is derived

At the init a score q·k/√d_h has standard deviation about 2/5 at any width, so attention is close to uniform over
the causal prefix, and the Gram matrix of the stream obeys the recursion in `MATH_TRAINING_SYMMETRY.md` §20. This is
known territory in general (Noci et al. 2206.03126; Cowsik et al. 2403.02579; Giorlandino & Goldt 2505.24333;
random-weight particle models 2604.01978, 2601.21942; the last four seen only as search summaries or repo notes).
What may be ours is Pythia's two σ, parallel residual and repeated tokens, and the link to trained checkpoints.

## 4. Goals

| Goal | Deliverable | Done when |
|---|---|---|
| G1. The init, exactly | Energy per layer at step 0 in closed form, with its finite-width spread | the recursion and its fluctuation predict the fall counts of the real step-0 checkpoints, all seeds |
| G2. Define the target | A G-invariant description of "where trained weights are" (G: the maps that leave the function unchanged, §8.2) | the definition gives one value for two equivalent weight sets, and differs between step 0 and trained |
| G3. Explain monotone 8–64 | A statement of which term of the weight update causes it | removing that term from the checkpoint's activations restores the step-0 falls, or the explanation is dropped |
| G4. Explain the break at 128–512 | The term that first makes the energy fall | dated on 410m and 70m and tied to a weight quantity that can be read without a forward pass |
| G5. Decide H-T | One of: supported, refuted, not testable | §6 |

Not a goal: predicting the trained weights themselves (§4 Q11 of the math register; untouched and judged out of reach).

**One constraint already available (argued here, to be written as a checked proof under G2).** The init law is IID
and the AdamW update acts coordinate by coordinate, so permuting heads or MLP neurons of a run gives another run of
equal probability. The distribution of trained weights over seeds is therefore permutation-invariant: whatever set
training moves to is closed under these permutations, and no one coordinate subspace can be singled out. Rotations
do not carry over, because Adam is not rotation-equivariant.

## 5. Experiments

| # | Question | Method | Reading that would count against | Needs |
|---|---|---|---|---|
| X1 | Is the step-0 script right? | compare `tools/init_energy.forward` with HF GPT-NeoX on the same weights | states differ beyond rounding | `transformers`; no data |
| X2 | Why does finite width fall where the recursion does not? | 1/d fluctuation of the increment; 100s of draws; record fall sizes | fall rate does not shrink with d | cloud CPU |
| X3 | Does step 0 predict the released checkpoints? | rules fixed first, then the 9 battery prompts on 410m and 70m step 0 and PolyPythias step 0 | fall counts outside the draws' range | checkpoints |
| X4 | G3: the shared vector | at steps 8–64, project out the unigram direction, recount falls; control: a random direction of equal norm | falls do not return, or return for the control too | checkpoints |
| X5 | G3/G4: weight swap | E with step-0 weights plus only the rank-one part of ΔW; and with everything but it | the rank-one part does not carry monotonicity | checkpoints |
| X6 | G4: what first breaks it | per-block split (attention vs MLP) of the first falls at 128–512, against the OV sign and stable rank at the same steps | no term dominates | checkpoints, existing sweep records |
| X7 | H-T: does a bad start get moved further? | train toy and 70m runs from scaled inits (some monotone at step 0, some not); compare path length in G-invariants and time to a loss level | monotone-at-0 inits move as far and train no faster | training; GPU |
| X8 | Is the destination shared across seeds? | invariants of G2 on the PolyPythias seeds against their spread at step 0 | seeds spread as widely trained as at init | checkpoints (weights only) |

Each of X3–X8 gets its rules written and pushed before output, and a planted null and planted effect first
(`docs/ROADMAP.md` §3).

## 6. How H-T is decided

| Outcome | Condition |
|---|---|
| Refuted as stated | the init is as monotone as the 8–64 window (X3), and monotone-at-0 inits gain nothing (X7) |
| Supported | inits that violate at step 0 move measurably further in G-invariants and toward a set the seeds share (X7, X8) |
| Not testable | G2 finds no invariant that separates step 0 from trained beyond what decay alone predicts |

Refutation covers "energy monotonicity marks the good region". It would leave open a different good region marked by
another quantity; naming that quantity would be a new question.

## 7. Order, stops, needs

| Stage | Contents | Where | Exit |
|---|---|---|---|
| A (theory) | X1, X2, G2 with the permutation proof, G1's fluctuation term | cloud, no data | G1 and G2 written and checked, or stated as not derivable |
| B (weights and activations) | X0a–X0c, then X3–X6, X8 | the user's box | G3, G4 read |
| C (training) | X7 | the user's box, GPU | G5 read |

Proposed budget: one unit for A, two for B, two for C; at the budget it closes at what it knows. Stage A needs a
literature scan first if this becomes a phase.

**Needed from the user for B and C:** access to the box (or run the scripts there); the `pythia-410m` and `-70m`
checkpoints and PolyPythias seeds in `HF_HOME`; the Phase 1/2 sweep records; a free GPU (the 160m chain holds it,
`STATE.md`).

**Choices that are the user's:**
1. Whether this becomes a phase, and where it ranks against the current queue.
2. What "trains well" means for X7 (loss at a step, induction onset, or another).
3. Whether to register any of G3 or G4 before reading the checkpoints.

## Run so far

| Unit | Result |
|---|---|
| X1 | done (`MATH_TRAINING_SYMMETRY.md` §20.1) |
| X3 at step 0 (12-27) | "as drawn", but the count cannot see a doubled output scale (`trackC_writeup/status-C.md` "X22 step 0"). G1 is not addressed (no recursion used). A test with power needs the per-layer energy curve against the draws' band, not the fall count (Parked: a new rule and unit) |
| X1, G1, X2, X3 with power (12-28) | the closed-form spread around the recursion is calibrated; released step-0 checkpoints "as the law" (a 1.1× output scale is not); the fall rate shrinks with width as predicted (`status-C.md` "X22 stage A") |
| G2 (12-28) | permutation invariance checked; per-basis spectra as the description (same page) |
| X4, X5 (12-28) | X4 "mixed" (its control was badly built); X5 "the rank-one and bias part" removes the step-8 falls; post hoc, the output matrices' rank-one changes alone do (`status-C.md` "X22 stage B") |
| X8 (12-28) | "mixed": seeds move stable ranks in a common direction more than norms. **The reading against fired:** 0 of 172 numbers is tighter across trained seeds than across inits (same page) |
| X4 again, and the writers' directions (12-29) | X4 "mixed" (description: no projection control matches its size): the shared vector returns 1–2 of 4–8 falls, a random direction none; the writers' rank-one outputs "not one direction" (median cosine 0.80 to the common one, bar 0.9), sign vectors (`status-C.md` "X22 stage B's two leftovers") |

Next, theory only (steps 0–8): `docs/BRIEF_EARLY_STEPS.md`.
