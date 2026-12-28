# Brief: an analytic theory of training steps 0–8

For a new session with a stronger model. Written 2026-12-28. Tier 1, exploratory, nothing registered.

## Question

`pythia-410m`'s energy E₁ (β = 1, L2-normalised residual stream, block to block, 7 v1 prompts) has a few small falls
with depth at steps 0–4 in some seeds and none from step 8. **Why do a handful of optimiser updates remove them, and
can the step at which they vanish be derived from the init law, the tokeniser's unigram frequencies and the LR
schedule, without reading a trained weight?**

## Where this runs: a cloud session, the repository only

Nothing here needs the user's machine. Do not ask to connect it, and do not widen the environment's network.

| Not available | Stand-in | What the result can then claim |
|---|---|---|
| Released checkpoints (Hugging Face is blocked) | weights drawn from the init law (`tools/init_energy.py`) | about the init law, not about a released seed |
| The tokenizer, so token ids of the 7 v1 prompts (their text is in `core/prompts.py`) | synthetic ids, with repeats | not about those prompts |
| Unigram counts of the Pile batches, which the first updates depend on | a Zipf law; vary its exponent and report how t* depends on it | the direction's form, not the direction Pythia took |
| A GPU; CPU is a few cores | smaller width and depth, scaled up by the derived law | 410m-size runs only where one fits in time and memory; say which were run |

The simulated early steps (AdamW, Pythia's ramp, clip 1.0, weight decay 0.1) are written in the session; `torch` and
`sympy` install from PyPI. Gate the simulator first: its forward pass matches `tools/init_energy.forward` on the same
weights, its gradient matches a finite difference, and its first update has the sign structure of §9.3.

**Hand-off, at the end.** One script that tests the prediction on the released `pythia-410m` checkpoints (steps 0–8)
and real prompts, with its rule and pass/fail written beforehand, for the user to run when their machine is free. Until
it runs, no claim is about Pythia itself.

## Start from these (do not re-derive; verify what you lean on)

| Fact | Where |
|---|---|
| Init: IID Gaussian, biases 0; σ = √(2/5d) (embeddings, QKV, MLP in), 2/(L√d) (both output matrices) | `p1d_cluster_ensemble/lit-1d.md` row 2 |
| Infinite width: the Gram recursion, under which E₁ rises at every layer | `MATH_TRAINING_SYMMETRY.md` §20 |
| Finite width: per-layer mean and variance of ΔE₁ in closed form, calibrated; the released step-0 checkpoints fit it; the fall rate vanishes as d grows | `trackC_writeup/status-C.md` "X22 stage A", `design-X22a.md`, `tools/math_checks/x22_spread.py` |
| Checkpoint 1 equals checkpoint 0 (LR 0); the first updates are near sign steps and partly rank one, sign(mean back-signal) ⊗ sign(mean input), predicted from W(0) and token counts | `MATH_TRAINING_SYMMETRY.md` §9.3, §8.3 |
| Falls, seeds 3 / 8 / 9 at steps 0, 4, 8: 6/8/0, 5/5/0, 1/4/0. The output matrices' changes remove them (post hoc: their rank-one part alone does; bias changes alone do not) | `status-C.md` "X22 stage B" |
| Permutation invariance holds under AdamW with a clip; the per-head V/O rotation does not survive Adam | `status-C.md` "X22 stage A" (G2) |
| Source theory: hemisphere → one cluster for V = I, any Q, K; random and general Q, K, V listed as open | Geshkovski et al. 2312.10794, Lemma 6.4, Problems 2 and 5 |
| One fixed V: a half-space per real positive eigenvalue is invariant | Volpert 2026, Mathematics 14, 3350, Prop. 2 |

Plan and history: `docs/PLAN_INIT_TRANSPORT.md`.

## Targets, in order

| # | Target | What a result looks like | What would sink it |
|---|---|---|---|
| T1 | First-order change of each block's ΔE₁ under the first update: ΔE₁(t) = ΔE₁(0) + ⟨∇_W ΔE₁, W_t − W_0⟩ + O(‖W_t − W_0‖²), with the update from §9.3 | a formula per layer whose sign can be argued, and its error against the exact value | the linear term is not the larger part by checkpoint 8 |
| T2 | The critical update t*: the coherent push beats the finite-width spread of T0 (stage A's σ) | t* as a function of d, L, LR ramp; on 410m it must land in (4, 8] | t* off by more than a factor of 2, or it needs a fitted constant |
| T3 | What the output matrices write: is it one direction across layers, is it Wᵤᵀ(u − 1/V) pulled back, does it act as a common pole | the direction in closed form; the exact lemma for a shared vector (plan §2) applied with its conditions checked | the direction differs layer to layer, or token coefficients take both signs |
| T4 | Why the falls sit at layers 14–24 | the depth profile from the recursion: increments shrink relative to the stream as 1/l | the profile does not follow from σ_l against the mean rise |
| T5 | Predictions elsewhere: 70m, 160m, 410m seeds; width → ∞; SGD in place of Adam; no warmup | a table of predicted t*, written before any run | two arms that the theory cannot tell apart |

Worth looking for beyond these:

- A scaling law for t* in (d, L, η): which limit comes first, width or steps.
- Whether Adam's sign structure is necessary: under SGD the same direction moves at a gradient-sized rate.
- A sufficient condition for "no fall at any layer" as inequalities on W, and how far a random init is from it.
- The centred cloud (mean removed): does the same update lower or raise its falls? A shared vector cannot act on it.
- Whether the falls matter at all: a proof that they are O(1/√d) noise that any coherent update swamps would end the
  question, and is a result.
- Where the picture ends: the same expansion at steps 128–512, where falls return.

## Rules

- Read `CLAUDE.md` and the STATE digest first. State the exit condition and a budget of one unit per target.
- Write each prediction and push it before computing what tests it.
- Closed forms get a `sympy` or numeric check in `tools/math_checks/` saying what it does not prove.
- Separate "proved", "derived with an approximation (named)", "observed in simulation" and "conjectured".
- A negative result closes a target; do not weaken a target to make it pass.
