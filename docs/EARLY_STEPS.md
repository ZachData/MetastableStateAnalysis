# Training steps 0–8: what the first updates do to the energy (2026-12-28)

Theory and simulation for `docs/BRIEF_EARLY_STEPS.md`. Tier 1, nothing registered, no released checkpoint read.
**Read §10 with §2–§8:** the mean change removes the falls, but the tokens' arrangement does change.
**Corrected 2026-12-29:** every "410m" and "160m" number here was computed at 70m's peak rate; 410m's is 3.3× smaller.
The released test failed (§8). **Queue:** closes nothing
**Exit condition:** P1–P6 below read, each claim labelled, the hand-off script written. **Budget: one unit.**

## 1. Setting

| Symbol | Meaning |
|---|---|
| d, L | width, depth; x_t^l the stream of token t at state l |
| η̂, W | peak rate 10⁻³, warmup 1430; update i has rate η̂ i / W |
| τ_k | summed rate at checkpoint k = η̂ k(k−1) / 2W |
| u | unigram frequencies; V vocabulary |

## 2. Derivation

**D1. The update is a sign step** (prior: `MATH_TRAINING_SYMMETRY.md` §9.2–9.3). W_k ≈ W_0 + τ_k s, s ∈ {±1}.
For a writer matrix (attention-out, MLP-out) s is rank one: s_δ ⊗ sign(ā), with s_δ the sign of the mean descent
signal and ā the mean input.

**D2. The shift of the stream** (derived; ā's size uses a Gaussian approximation). A writer moves every token's
stream by τ (sign(ā)·a_t) s_δ. Its mean has norm τ √d ‖ā‖₁. Summed over block l's two writers:
K_l = √d (‖ā‖₁ + ‖ḡ‖₁), with ‖ā‖₁ = d √(2/π) √(0.4 ρ_l) (head outputs, ρ_l the mean cosine in the stream) and
‖ḡ‖₁ = 4d E|ḡ_j| (mean GeLU activations). K_l ∝ d^{3/2}. Biases add √d, about 10⁻³ of it.

**D3. Why the writers dominate** (derived). A reader's update moves a pre-activation by τ‖z̄‖₁ ≈ τ d √ρ against a
spread of 0.63: a relative change of order τd. The writers' relative change is a = τ|ΣK|/|x|, of order τ d L^{3/2}.
The ratio is L^{3/2}, about 100 at L = 24.

**D4. The direction across blocks** (gradient independence). The descent signal at the top is
s_top = sign centre(W_Uᵀ(u − 1/V)). Going down, each block's Jacobian adds independent noise of relative size
χ_m = (8/5 + 32/5 E[gelu′²]) d / (L² |x_m|²), so corr(δ_l, δ_top) = Π_{m>l} (1+χ_m)^{-1/2} and the two signs
agree with probability 1 − arccos(corr)/π. The shift at state l is D_l = Σ_{m<l} K_m s_m, with
s_m·s_m' / d = (2/π) arcsin(corr ratio).

**D5. A shared shift and the energy** (exact for a shift orthogonal to all states of equal norm r, a = |D|/r):
cos′ = (cos + a²)/(1 + a²). Every cosine moves toward 1 by the same fraction, and a cosine's fluctuation shrinks by
1/(1 + a²). So with μ_l, σ_l the finite-width mean and spread of block l's change at init (X22 stage A):

**ΔE_l(k) ≈ (ΔE_l(0) − μ_l) / (1 + a²_{l+1}(k)) + μ_l + push_l(k)**

where push_l is the change in the energy rise caused by a shift that grows with depth. A fall disappears when the
shrunk fluctuation can no longer beat μ_l + push_l.

**D6. Scaling** (derived from D2 and the init recursion). |x_L|² ∝ d/L and |D_L| ∝ τ L d^{3/2}, so
a_L = c τ d L^{3/2}. The step at which a reaches a given value is k* = √(2W a / (c η̂ d L^{3/2})).

## 3. Predictions, written before any training run

From `python -m tools.early_steps_theory freeze <file>` on the simulator's seven synthetic prompts (Zipf 1.0).

| | 70m | 160m | 410m |
|---|---|---|---|
| expected falls at checkpoints 0 / 4 / 6 / 8 | .029 / .029 / .028 / .026 | .33 / .31 / .23 / .09 | 2.19 / 1.23 / .04 / .00 |
| shift norm at state L−1, checkpoints 4 / 8 | .158 / .739 | .70 / 3.26 | 2.41 / 11.25 |
| cos(shift, s_top) at state L−1 | .66 | .69 | .70 |

| | Prediction | Passes if |
|---|---|---|
| P1 | the measured mean shift is τD | within a factor 1.5 at states L/2 and L−1, checkpoints 4, 6, 8 |
| P2 | its direction | cos(shift, s_top) at state L−1 within 0.15 of the table, checkpoints 2–8 |
| P3 | writer-bias sign against s_top at checkpoint 2 matches D4 | within 0.08, first and last block |
| P4 | falls at 410m-size, seven prompts, mean of 3 seeds | ≤ 0.5 at checkpoint 8, and checkpoint 4 ≥ 0.3 × checkpoint 0 |
| P5 | D5 forecasts each block's ΔE from its step-0 value | RMSE at checkpoints 4, 6, 8 at most half that of "no change" |
| P6 | writers frozen keeps the falls; writers only removes them; SGD changes nothing | frozen: within 1 fall of checkpoint 0 at 8; only: ≤ 0.5 at 8; SGD: E₁ within 10⁻³ relative, same count |

Post hoc, not a test: D4 gives sign agreement 0.563 (410m) and 0.630 (70m) for block 0's writer bias; the released
checkpoints had 0.508 and 0.621 (`MATH_TRAINING_SYMMETRY.md` §9.3, measured before this derivation).

## 4. Version 1 against the simulations (read 2026-12-28)

Three seeds per size, 24 training rows of 128 tokens an update (16 rows and gradient checkpointing at 410m-size, for
memory). The simulator's forward pass matches `trackC_writeup.x22_step0.states` on the same weights to 1.2 × 10⁻⁶.

| | Verdict | Measured |
|---|---|---|
| P1 shift norm | **fails** | 1.5 to 2.8 × the prediction |
| P2 direction | **fails** at 410m (checkpoints 2, 4) and, marginally, 160m; passes 70m | 410m .53–.59 against .70 |
| P3 bias signs | passes | 410m block 0 .564 (.563), last .959 (1.0) |
| P4 falls, 410m | **fails** its checkpoint-4 bar | 4.0, 4.0, 4.0, 3.3, 0.67, 0.33, 0, 0, 0 at checkpoints 0–8: gone sooner than predicted |
| P5 per-block forecast | **fails** | RMSE ratio .89, .76, .66 at 410m, checkpoints 4, 6, 8 |
| P6 arms (410m, seed 0) | writers only and SGD pass; frozen writers **fails** by one | falls at 0 / 4 / 8: full 5/2/0; writers only 5/2/0; writers frozen 5/6/7; SGD 5/5/5 |

**Not predicted, observed.** The energy of the mean-removed states is nearly untouched: to checkpoint 8 it changes by
at most 1.5 × 10⁻³ relative (410m, seed 0) while the raw E₁ changes by 0.40, and its fall count is the same at every
checkpoint on all three sizes. In the simulation the falls go because every token moves by nearly the same vector;
the tokens' arrangement about their mean does not change.

## 5. Version 2 (post hoc on §4's runs; its test is on shapes not yet run)

Two errors in version 1, both found by measuring the initial network:

1. **State norms.** It used token 0's norm, which attends only to itself and is the largest (measured stream |x|²
   was 0.63–0.73 of it). Version 2 uses the token mean.
2. **Forward transport (the missing term).** A shift made at block m passes through the later blocks' initial
   Jacobians. Its direction, sign(δ_{m+1}), was read off a signal that came back through those same Jacobians, so by
   adjointness ⟨M s_m, δ_l⟩ = ⟨s_m, δ_{m+1}⟩ with M the product of (I + J). Its component along δ_l therefore grows by
   |δ_{m+1}|/|δ_l| instead of being diluted. **This identity is exact**; the growth ratio ov_l/ov_m uses D4. At 410m
   it raises the predicted shift 2.3 ×. (Direct writer sums were right: 0.81 × measured, block overlaps as D4.)

On §4's runs version 2 gives shift norms within 0.66–1.40 of measured and a per-block RMSE ratio of .49, .24, .20
(410m, checkpoints 4, 6, 8). Its fall counts vanish *earlier* than measured (0.03 expected at checkpoint 4, 0.67
measured), and its cosine is too high (.74 against .53). Neither is a test.

**Predictions for unrun cases** (`python -m tools.early_steps_read <dir> --v2` prints them beside the measurements):

| | Case | Passes if |
|---|---|---|
| Q1 | (d, L) = (768, 18) and (1024, 8), two seeds each | shift norm within a factor 1.5 at states L/2 and L−1, checkpoints 2, 4, 6 |
| Q2 | same | cos at state L−1 within 0.15 (predicted .73 and .68; version 2 ran high on §4's runs) |
| Q3 | same | mean-removed E₁ changes by ≤ 1 % to checkpoint 8 |
| Q4 | (768, 18) | falls ≤ 0.5 at checkpoint 8; per-block RMSE ratio ≤ 0.5 at checkpoints 6 and 8 |
| Q5 | 160m-size, Zipf exponent 1.2 for 1.0, seed 0 | shift norm at state L−1, checkpoints 4 and 8, within 10 % of exponent 1.0's: the leading term does not depend on u |

## 6. Version 2 on the unrun cases (read 2026-12-28; predictions pushed first, commit `39b11e5a`)

| | Verdict | Measured |
|---|---|---|
| Q1 shift norm | **passes** | measured / predicted 1.12–1.33 at states L/2 and L−1, checkpoints 2–6, both shapes |
| Q2 direction | **fails** at (768, 18); passes (1024, 8) | .51 against .73; .56–.57 against .68 |
| Q3 mean-removed energy | **passes** | largest change to checkpoint 8: 5 × 10⁻⁴ (768, 18), 2 × 10⁻⁴ (1024, 8) |
| Q4 falls and forecast, (768, 18) | **passes** | falls 3.0, 3.0, 3.0, 2.5, 0 at checkpoints 0–4, 0 after; RMSE ratio .43 (6), .27 (8) |
| Q5 Zipf 1.2 against 1.0 | **fails** | shift norm 1.18 × and 1.14 × at checkpoints 4 and 8 |

Falls at (768, 18) were predicted at 0.65 at checkpoint 4 and were 0: on this shape version 2 is late, at 410m-size
early. Its fall counts are good to about one checkpoint. The mean-removed fall *count* at (768, 18) moves from 1.5 to
2.0 at checkpoint 4 while its energy moves 5 × 10⁻⁴: transitions near the 10⁻³ threshold.

## 7. What was derived, what failed, what is open

### The answer, as far as it goes

The first updates are sign steps (prior). In each output matrix they are close to rank one and write a direction read
off the unembedding and the token frequencies. That adds nearly the same vector to every token, larger at each depth.
Cosines all move toward 1 together, the per-block energy rise gains a positive push, and the finite-width fluctuation
that made a few falls shrinks. **In the simulations the tokens' arrangement about their mean does not change to
checkpoint 8.** Monotone energy from step 8 is therefore not evidence that the network has arranged tokens better.

### Closed forms

| Statement | Label |
|---|---|
| Shared orthogonal shift: cos′ = (c + a²)/(1 + a²) | proved |
| No fall at any β between states l and l+1 if, for every pair, (1 − c_{l+1}) ≤ (1 − c_l)(1 + a²_{l+1})/(1 + a²_l) | proved, under the same assumption |
| A writer's shift, carried forward, keeps component ⟨s_m, δ_{m+1}⟩ along the later signal δ_l | proved, first order |
| Direct shift of block l per unit summed rate: √d (‖ā‖₁ + ‖ḡ‖₁) ∝ d^{3/2} | derived (Gaussian head outputs); matrices measured 0.81 × |
| Init per-block noise against the mean: χ_l ≈ κ/l with κ ≈ 1.4, so ov_l ≈ (l/L)^{κ/2}, independent of d and L | derived (gradient independence); κ measured on the recursion |
| a_L ≈ c τ d L^{3/2}, c = 0.74–0.98 over five shapes | derived; shift norms within 1.4 × |
| So the common vector reaches the stream's size at k* ≈ √(2W / (c η̂ d L^{3/2})) on the ramp: 23 (70m), 10 (160m), 5 (410m) | derived |
| Falls late in depth: the mean rise per block goes as 1/l, the spread much more slowly; both spread/rise ∝ d^{-1/2} | observed on the recursion; simulated falls at blocks 17–24 |

### The brief's targets

| | State |
|---|---|
| T1 first-order change of ΔE | replaced: first order in the *weights* (the shift), exact in a for the energy. Holds to checkpoint 4–6 at 410m-size; past a ≈ 3 the shift saturates and it overshoots (0.66 × at 8) |
| T2 critical step | met to about one checkpoint in simulation (410m-size gone by 4–6); no fitted constant. Version 1 failed |
| T3 what is written | per block, sign of the back-signal: one direction at the top, decorrelating downward as ov_l; not one pole |
| T4 why late blocks | answered above |
| T5 other cases | SGD at the same rate: nothing moves (3 × 10⁻⁵ to checkpoint 8). Width, depth: §6. Token law: weak but not nil |

### Failed or not established

- Version 1 failed four of its six predictions and part of a fifth; version 2 is post hoc on those runs and passed three of five on new ones.
- **The direction.** Predicted alignment is high by 0.1–0.2. The non-aligned part of a sign vector is treated as
  random under J; it evidently grows more than that.
- The dependence on the token law (Q5) is not explained.
- Nothing here is about Pythia until §8 runs. No released state, tokenizer or Pile count was used.
- **One tension with a released-checkpoint reading** (post hoc): projecting the shared vector out of step 8 gave falls
  1, 2, 2 for seeds 3, 8, 9 against 6, 5, 1 at step 0 (`status-C.md` "X22 stage B"), where this account expects the
  step-0 counts back. That reading's own control failed, and projection is not mean removal. R3 decides.
- Steps 8 to 512, where falls return, were not touched.
- Sizes: the simulations train on 2–3 thousand tokens an update against Pythia's 2 million. The coherent part of the
  update does not need the batch; the rest is noisier here.

## 8. Hand-off: the test on released checkpoints

`python -m tools.early_steps_real --seed 0 --out FILE`, on the machine that holds them (steps 0, 2, 4, 8; CPU,
forward passes). The rules R1–R5f are in the script's docstring. **Do not switch branches there while the 160m chain
runs.**

**Made ready 2026-12-29 12:06, before any released state at steps 2–8 was read** (`/challenge-pr` on
#496, sixth round: the old R3 could not see the token parts change, and the old R5's level bar is passed by another
network's token parts). R3 now measures the token parts against §10's 0.77 and 0.85; R5 asks that the initial token
parts carry the trained per-block energies better than a drawn network's; the fall count is judged only where it
moved by 2 or more; the level gap is recorded, not judged.

**Calibration** (`--sim`, 410m size, weights saved by the simulator from committed code; this also reproduces §10's
token parts, which its scratch script had measured):

| case | R1 | R2 | R3 | R4 | R5 | R5f | R3's scale, cos | R5's ratio at 8 |
|---|---|---|---|---|---|---|---|---|
| simulated seed 0 | pass | pass | pass | pass | pass | pass | 0.766, 0.849 | 0.248 |
| simulated seed 1 | pass | pass | pass | pass | pass | not testable | 0.769, 0.852 | 0.257 |
| planted: untrained (step 0 at every step) | fail | fail | fail | fail | pass | not testable | 1.000, 1.000 | 0 |
| planted: step 0 from the other seed | pass | pass | **fail** | pass | **fail** | not testable | 0.765, 0.001 | 1.044 |

Verdicts at step 8. **What the table shows the rules cannot do:** R5 passes an untrained network (its token parts
are its own); R1, R2 and R4 pass a wrong starting network, so they speak about the mean's shift and the per-block
forecast, not about these tokens (at step 8 the forecast keeps little of step 0's fluctuations). On released seed 0
the step-0 and step-8 fall counts are both known to be near 0, so R5f is expected to read "not testable".

### Released seed 0, run 2026-12-29 12:12–12:24: **fail** (R1, R3, R4)

Rules pushed at `0e29a883` before the run. Record `data/trackC/early_steps/released_s0.json`.
**Queue:** closes X22-test, X22-run

| `pythia-410m` seed 0 | step 4 | step 8 |
|---|---|---|
| R1 shift / τD at states L/2, L−1 (pass: 0.67–1.5) | 0.27, 0.29 **fail** | 0.36, 0.41 **fail** |
| R2 cos(shift, sign), predicted | 0.515, 0.510 pass | 0.529, 0.623 pass |
| R3 token parts: scale, cos (pass: within 0.07 of 0.77, 0.85) | 0.995, 0.997 (reported) | 0.932, 0.947 **fail** |
| R4 forecast over "no change" (pass: ≤ 0.5) | 4.05 | 2.54 **fail** |
| R5 carried ratio (pass: ≤ 0.5) | 0.05 pass | 0.21 pass |
| R5f falls | 0 at every swap and at both ends: not testable | the same |

**Cause, found after the result (post hoc): the theory and simulator ran 410m 3.3 × too fast.** They used 10⁻³ for
every size. `EleutherAI/pythia` `models/410M/pythia-410m.yml` has `lr` 0.0003 (70m: 0.001; 160m: 0.0006), and the
released weights agree: the writer biases travel 3 units of 2⁻²⁴ on 410m against 10 on 70m from step 1 to 2, and 16
against 54 from 2 to 4. (`MATH_TRAINING_SYMMETRY.md` already recorded "410m's 3 of 3.52".) The calibration below
could not see it: it compared the test with a simulator sharing the constant.

**What this touches.** Every "410m" or "160m" number on this page is for a network of that shape at 70m's rate.
Theory against simulation (§3–§10) stands as arithmetic. No statement about the released 410m follows from it
except the failure above. §1's η̂ is 70m's.

**Also different from the released runs, and not repaired:** the released weights are stored in fp16 (at step 4,
17 % of a middle block's MLP-out entries and 87 % of its QKV entries are unchanged from step 0); batch 1024, not 16.

### Second run, rules written 2026-12-29 before the corrected simulations finished

- **What changes:** the rate by size (`early_steps_theory.PEAKS`); R1, R2, R4 follow through τ and the predictions.
  **R3's two constants** become the means of the two corrected 410m simulations (seeds 0, 1) at step 8, state L−1,
  to two decimals; its tolerance stays 0.07. Nothing else changes.
- **A rule that a planted case shows cannot fail** (R3 if the untrained case passes it, at these smaller changes)
  reads "cannot discriminate" and is not counted.
  *(Narrowed after the runs, `/challenge-pr` on #497: only a value inside R3's band reads so; one outside it fails,
  as the other-seed plant's cos 0.001 does. No reported seed's verdict changes: all three are inside.)*
- **Seeds:** `pythia-410m-seed1` (primary) and `-seed3`. Read before on them: E₁ and fall counts at every step
  (A5), and for seed 3 states at steps 4 and 8 (X22). No shift, cosine with the update direction or token part has
  been computed on either.
- **What it is:** exploratory, after a known failure and its cause. It does not replace seed 0's verdict. Seed 0
  re-read with the corrected predictions is post hoc and printed as that.

**Calibration at 410m's rate** (written 12:49, before either seed was read; sims
`early_steps_sim run --size 410m --seed {0,1} --batch 16 --steps 8 --save`, records `cal2_*.json`; R3's constants
0.94, 0.96 from seeds 0 and 1: 0.937/0.955 and 0.934/0.958):

| case (verdicts at step 8) | R1 | R2 | R3 | R4 | R5 | R5f | R5's ratio |
|---|---|---|---|---|---|---|---|
| simulated seed 0 | pass | pass | cannot discriminate | pass | pass | pass | 0.160 |
| simulated seed 1 | pass | pass | cannot discriminate | pass | pass | not testable | 0.186 |
| planted: untrained | fail | fail | cannot discriminate | fail | pass | not testable | 0 |
| planted: step 0 from the other seed | fail | fail | fail | fail | fail | not testable | 1.051 |

At this rate R1, R2 and R4 also fail the wrong starting network (they did not at 10⁻³).

### Second run at 410m's rate, 2026-12-29 (exploratory; rules above)

Records `released2_s{1,3}.json` and `released2_s0_posthoc.json`. Verdicts at step 8.

| seed | R1 shift / τD (L/2, L−1; steps 4 and 8) | R2 cos, predicted 0.528 | R3 (scale, cos) | R4 (pass ≤ 0.5) | R5 (pass ≤ 0.5) | R5f falls: step 0 → 8, mean only |
|---|---|---|---|---|---|---|
| 1 (primary) | 0.88, 0.86; 0.91, 0.94 pass | 0.521 pass | cannot discriminate (0.941, 0.947) | 0.44 pass | 0.17 pass | 2 → 0, 0 pass |
| 3 | 0.84, 0.83; 0.88, 0.91 pass | 0.535 pass | cannot discriminate (0.952, 0.949) | **0.66 fail** | 0.21 pass | 6 → 0, 1 pass |
| 0, post hoc (seen) | 0.87, 0.86; 0.90, 0.93 pass | 0.529 pass | cannot discriminate (0.932, 0.947) | 0.41 pass | 0.21 pass | not testable |

**Read:** with the right rate the mean's shift (R1) and its direction (R2) hold on both unscored seeds, and the initial
token parts carry the trained per-block energies far better than a drawn network's (R5). The per-block forecast (R4)
holds on one seed and not the other. On the drawn token parts the fall count is also 0 at step 8, so R5f says the
mean's change removes the falls whatever token parts it sits on. Seed 0's failure stands as the registered run.

Re-run everything here: `python -m tools.early_steps_theory`; `python -m tools.early_steps_sim run --size 410m
--seed 0 --batch 16 --out DIR` (20 s an update on 4 cores, 15 GB); `python -m tools.early_steps_read DIR [--v2]`;
`python -m tools.math_checks.early_steps`. §2–§10's run records were scratch files and are not committed. The
calibration at 410m's rate: `early_steps_sim run --size 410m --seed {0,1} --batch 16 --save --out
data/trackC/early_steps/sim_410m_r3e-4`, then `early_steps_real --sim` that folder `--seed {0,1} --out data/trackC/early_steps/cal3_sN[_plant].json`
(`--plant untrained|foreign` on seed 0); records `cal3_*.json` (the same numbers as `cal2_*`, whose simulations did not record their rate; the one verdict that differs is R3 on the other-seed plant, now fail). The first run's
calibration, at 10⁻³, is `sim/` with `cal_*.json`. **§3–§10's 410m and 160m numbers are not what today's commands
print:** they were computed at 10⁻³; to reproduce them, check out `7ac17ec9`.
That sim command is one run. §9's runs are `--steps 12` on its three shapes, two seeds, read by
`python -m tools.early_steps_v3 read DIR`; `early_steps_read` prints neither Q3's relative change nor Q5's exponent
comparison; §10 has no script.

## 9. Version 3 (same day): the direction, the shared slope, saturation; and the initial falls

Derived after §6, each term added because a measurement on §4–§6's runs or on initial networks disagreed. So its
agreement with those runs is not a test; the predictions below are.

**D5'. Shared slope.** A vector added to every token passes an MLP through the token mean of each neuron's slope, so
D4's E[gelu′²] becomes E[gelu′(u) gelu′(v)] at the correlation of two tokens.

**D7. A signal carried back and forward does not stay itself.** Let M = Π (I + J_j) over the blocks a shift passes
through, J_j free with variance χ_j. The part of s_m along δ_{m+1} arrives as M Mᵀ δ_l / |Mᵀ δ_l|. Its component
along δ_l is the growth g = |δ_{m+1}| / |δ_l| (D4, exact) and its squared length is g² r, with

**r = tr E(MMᵀ)² d / (tr E MMᵀ)² = 1 + Σ_j (1 − (1 + χ_j)⁻²)**

so it keeps cosine r^{−1/2} with δ_l, and two writers' carried parts overlap g_m g_n r of the later one. Versions 1
and 2 took r = 1.

**D8. Saturation.** LayerNorm divides by the stream's length, which the shift raises by √(1 + a_l²). So block l's
Jacobian has χ_l / (1 + a_l²), solved with a_l = τ D_l / |x_l| as a fixed point. The writers' own inputs are held at
their initial size (not derived).

**Direct test of D5' and D7 on initial networks, no training** (`python -m tools.early_steps_jacobian`, automatic
differentiation, three depths at each of four sizes): growth within 5 % of predicted at most points (largest miss
2.45 against 2.57), kept cosine within 0.02. Versions 1 and 2 assumed a kept cosine of 1; measured 0.48–0.86.

**On §4–§6's runs** (post hoc): shift norm measured over predicted 0.83–1.17 at states L/2 and L−1, all five shapes,
checkpoints 2–8 (version 1: 1.5–2.85); cosine at L−1 within 0.08 (version 2: within 0.23). Fall counts are not
improved: still early at 410m-size.

**Three further statements**

| Statement | Label |
|---|---|
| Deep limit, χ_l = κ/l, carried parts only: cos²(carried shift, δ_top) → (2 − κ)/(2 + κ); at κ ≥ 2 the alignment is lost | derived; slow to converge in L |
| Initial spread of a block's change σ_l ≈ s/√(d l) beside its mean m/l, so the score is (m/s)√(d/l): **the last block's fall odds depend on d and L through d/L** | derived from two power laws read off the recursion |
| A typical fall, one spread deep, needs a_l ≲ σ_l/(μ_l + θ) ≈ 0.6 to disappear (θ the count's threshold) | derived, an upper estimate (it drops the push) |

**Predictions, written before the runs** (`python -m tools.early_steps_v3 freeze` and `init-freeze`):

Training, to checkpoint 12, two seeds each, on shapes never run:

| Shape (d, L) | (768, 24) | (512, 16) | (384, 24) |
|---|---|---|---|
| shift norm at state L−1, checkpoints 4 / 8 / 12 | 4.52 / 14.2 / 26.3 | 1.53 / 6.30 / 11.9 | 1.64 / 6.14 / 11.1 |
| cos at state L−1, checkpoints 4 / 8 / 12 | .506 / .602 / .662 | .500 / .530 / .586 | .496 / .547 / .614 |
| expected falls at checkpoint 0; half of them gone by | 3.93; 3 | 2.55; 5 | 10.64; 5 |

| | Passes if, per shape |
|---|---|
| R1 | shift norm measured / predicted in 0.8–1.25 at states L/2 and L−1, checkpoints 2, 4, …, 12 |
| R2 | cos at state L−1 within 0.08 at the same checkpoints |
| R3 | cos at state L−1 higher at checkpoint 12 than at 2 |
| R4 | falls ≤ 0.5 at checkpoint 8, and the first checkpoint at half the initial count within 1 of predicted |
| R5 | per-block RMSE ratio of D5's forecast ≤ 0.5 at checkpoints 6 and 8 |

Initial falls, drawn weights, forward passes only (R6 passes per shape if measured is within 30 % of predicted or
two standard errors):

| (d, L) | (256,6) | (512,12) | (768,18) | (1024,24) | (128,8) | (256,16) | (384,24) |
|---|---|---|---|---|---|---|---|
| d/L | 42.7 | 42.7 | 42.7 | 42.7 | 16 | 16 | 16 |
| expected falls, seven prompts | 0.31 | 0.98 | 1.64 | 2.19 | 2.90 | 6.91 | 10.64 |

### Version 3's predictions, read (2026-12-28; pushed first, commit `114f4270`)

Two seeds per shape, 16 rows an update; the initial falls on 8 to 60 drawn weight sets per shape.

| | (768, 24) | (512, 16) | (384, 24) |
|---|---|---|---|
| R1 shift norm in 0.8–1.25 | **fails** at checkpoints 10, 12 (0.79, 0.70); 0.86–0.92 to 8 | passes (0.85–0.91) | passes (0.85–0.96) |
| R2 cos within 0.08 | passes | passes | passes |
| R3 cos rises | passes (.550 → .668) | passes (.546 → .620) | passes (.524 → .636) |
| R4 falls gone by 8, half-point within 1 | passes (4 against 3) | passes (5, 5) | passes (5, 5) |
| R5 per-block RMSE ratio ≤ 0.5 at 6, 8 | passes (.39, .29) | **fails** (.64, .44) | **fails** (.77, .55) |

R6, initial falls, seven prompts, measured ± standard error against predicted: 0.33 ± 0.09 (0.31), 1.07 ± 0.26
(0.98), 1.30 ± 0.29 (1.64), 2.75 ± 0.75 (2.19), 2.28 ± 0.34 (2.90), 6.17 ± 0.53 (6.91), 10.70 ± 0.99 (10.64):
**passes on all seven shapes.**

Version 3 runs about 10 % high in shift norm early and, at the largest shape, 30 % high by checkpoint 12: saturation
is under-described there. Its fall counts in training are roughly right (half-points within one checkpoint); its
per-block forecast is not reliable at small widths.

**Observed, post hoc.** Half the initial falls are gone when the shift at the last block reaches 0.22–0.55 of the
stream's size (six shapes with falls), under the estimate of 0.6. Across all eight shapes the mean-removed E₁ changes
by at most 2.1 × 10⁻³ while the raw E₁ changes by 0.02 to 0.54.

## 10. What carries the energy: the mean for the falls, the mean and one scale for the level

**Partly reproducible** (same review; since 12-29 `--save` keeps weights and `early_steps_real --sim` does the swap at
410m size): the runs below were not saved. The table, 0.77 / 0.85 / −0.27, S1–S3 and the κ match
rest on the cloud session's output; `with_mean()` in `tools/early_steps_real.py` is the committed swap.

Write a state's tokens as x_t = m + z_t, m their mean. Call the trained mean m_k and the initial token parts z₀. For
the last state the swap is made **before** the final LayerNorm, which is then applied.

| Variant | Same fall count as the trained states (7 runs × 3 checkpoints) | Largest gap in E₁ from the trained states |
|---|---|---|
| m_k + z₀: only the mean changed | 20 of 21 (the other: 1 against 0) | 0.086 |
| m_k + s z₀, s = ‖z_k‖ / ‖z₀‖: mean and one scale per state | 21 of 21 | 8 × 10⁻⁴ (total change up to 0.35) |
| m₀ + z_k: only the token parts changed | no: keeps falls at early checkpoints, loses most later | 0.32 |

**The change of the mean alone gives the trained fall counts** (20 of 21), with the initial token parts untouched. **The level of E₁
needs the scale too.** The runs are 410m-size (two seeds), (768, 18) and 160m-size at checkpoints 2, 4, 8, and (768, 24),
(512, 16), (384, 24) at 4, 8, 12 (one seed each); post hoc except as below.

**What §4 and §7 had wrong.** "The tokens' arrangement about their mean does not change" is false as a statement about
the states. At 410m size by step 8 the last block's input has token parts shrunk to 0.77 and turned (cosine 0.85 with
their initial selves), and the added mean partly cancels the old one (cosine −0.27). The mean-removed E₁ sits at its
floor for nearly orthogonal tokens and could not show this.

**A wrong turn in this section's first version** (commits `f1ef7e53` to `82617462`). The swap was made on the last
state *after* the final LayerNorm, which is not the same operation. That produced one spurious fall per prompt on the
last block, and the section said the mean change alone leaves the falls. It does not.

**Predictions for shapes the reconstruction was not found on** ((768, 24), (512, 16), (384, 24), checkpoints 4, 8, 12;
written before the run, commit `f1ef7e53`): **S1** largest |E₁(m_k + s z₀) − E₁| ≤ 2 × 10⁻³; **S2** its fall count
within 1; **S3** m_k + z₀ keeps more than half the initial falls at checkpoint 8. **S1 passes** (8 × 10⁻⁴), **S2
passes** (equal at all nine), **S3 fails** (it keeps none; its recorded pass was the error above). These are a
reanalysis: the swap was corrected after a first reading, on the same shapes, with the thresholds unchanged.

Subtracting only the measured mean change from the **trained** states (m₀ + z_k) leaves 1, 0, 0, 1 falls at step 8 on
the first four runs (5, 1, 6, 2 at step 0), so removing a shared vector is not expected to bring the falls back. This
answers §7's tension with X4's reading.

**The level of E₁ is one ratio** (post hoc). Let the token parts be mutually orthogonal, of equal length σ and
orthogonal to m, and κ = |m| / σ. Then every pair has cosine ρ = κ²/(1 + κ²), and

**E₁ = ½ [ (1 − 1/N) e^ρ + e/N ]**  (proved under those assumptions)

With σ the root-mean-square |z_t| of the measured states this matches the trained E₁, averaged over the seven
prompts, to 3 × 10⁻³ at every state and checkpoint of the seven runs above (E₁ from 0.53 to 1.30). It gives the level,
not the falls: a fall is a departure from it of the order of its error.

The reconstruction is R5 of `tools/early_steps_real.py`, added before any released state was read.

**Not established:** why the token parts' turning leaves the energy unchanged; a formula for m_k and s from the initial
weights good enough to date the falls (a forecast from the initial states with the theory's shift size and D8's
shrinkage gets the step-0 counts by construction, scores no better per block than version 3, and still removes the
falls one or two checkpoints early; post hoc, scratch).
