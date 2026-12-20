# Track C — scan: C8′ (s), the transient's mechanism in the landscape, the optimizer and weight space

**2026-12-07**, on the user's question (#471's session): is "early" the optimizer's, and can the
transient be tied causally to loss-landscape (or weight-space) structure, e.g. through the LLC?
Search summaries only, **no full text read**; **all but 2501.17745 were already scanned** (`docs/lit_ledger.md`): the optimizer papers in `lit-C4pdf.md`, `lit-C4pc.md`, `lit-C8.md` (C8 U2's λ_P against 38/η came from them; P-SCH9 failed), the LLC papers in `lit-T.md`, `lit-C2*.md`; this scan only re-reads them against C8′'s dose curves and onset states (the gradient and Hessian statistics' papers, added on the user's follow-up, are new: table below); every claim below is a pointer to check before a
design freezes. No result in the repo changes.

| paper | what it says (summary) | what it could change here |
|---|---|---|
| Kalra & Barkeshli 2024, *Why warmup the learning rate?* (2406.09405, NeurIPS) | warmup's main benefit is tolerating a larger target rate; for Adam the limit is the **preconditioned** sharpness λ_max(P⁻¹H), which starts high and warmup pushes down; catapults can replace warmup | the threshold reading of the dose curves: a critical factor that rises as λ_P falls between 256 and 288 |
| Cohen et al. 2022, *Adaptive gradient methods at the edge of stability* (2207.14484, NeurIPS 2023) | full-batch Adam's λ_P equilibrates at (2 + 2β₁)/(η(1 − β₁)) = 38/η for β₁ 0.9; Adam can enter sharp regions by adapting P, more so with small β₂ (ours 0.95) | predicts the threshold quantitatively, and that **β₁ = 0 moves it to 2/η** (19× lower): the momentum ablation's prediction |
| Lewkowycz et al. 2020, the catapult phase (2003.02218) | between 2/λ and 4/λ, GD's loss spikes while sharpness drops, then converges in a flatter region; confined to the top eigendirections | **the restart at 256 already spikes the loss (B_K 5.99 → 7.42 at 259) and λ_raw falls 8× by 288** (`status-C.md` lines 760–761; (r)): a catapult signature, with the early window on top of it |
| Kosson, Messmer & Jaggi 2024 (2410.23922, NeurIPS) | warmup limits early update size, notably **angular** update size; gradient SNR starts high, so early updates change internal representations more | a mechanism not about curvature: representation change per update is larger early |
| Hoogland et al. 2024/25, LLC and stagewise development (2402.02364, TMLR) | the LLC by SGLD over training splits transformer training into stages with internal-structure changes (20 chains × 200 steps, β = 1/log m) | the degeneracy curve; Track T's T3 (its positive control) and T4 never opened |
| Wang et al. 2025, refined LLC (2410.02984, ICLR) | per-head / per-layer LLC (rLLC, weight-refined) diverges by head type over training | the LLC per layer, to meet a per-layer localisation of the transient |
| 2507.21449 (local posterior sampling benchmark) | RMSProp-preconditioned SGLD gives LLC-over-time curves stable over a wider step-size range | the estimator to use |
| 2606.22389 (noise-debiased thermodynamic variance for LLC probes) | title only seen; ROADMAP §7b names it for off-equilibrium estimation | **the LLC assumes a local minimum; 256–352 is ≈ 100 updates past a restart, far from one**: read before any LLC design freezes |
| 2402.03698 (LLC at scale); 2501.17745 (transient structure, in-context regression) | the LLC is sensitive to step size and localisation (chains escape unless γ is raised); sweep ε for a plateau | the calibration gate's shape |

**Not found:** any LLC study of a learning-rate perturbation or of warmup; any weight-patching study
of a training transient.

**What the scan suggests (Claude's reading, the user's to overrule):** the LLC alone is
observational (does degeneracy change where the excess appears?), and its estimator is least
trusted exactly here (off-minimum). The causal handles are interventions: patch the arm's weights
into the twin by layer or module (where the transient lives), swap Adam's moments between the 256 and
288 states (optimizer state against landscape position), and β₁ = 0 (the threshold's prediction).
The LLC per layer then asks whether the layers that carry it changed degeneracy.

## Added on the user's follow-up (gradient and Hessian statistics; titles from memory, **none in the ledger before, none read**)

| id | what it is for here |
|---|---|
| 1812.06162 (McCandlish et al., gradient noise scale) | the noise scale from the micro-batches' spread |
| 2103.00065 (Cohen et al., edge of stability) | successive-gradient cosines, the bouncing signature |
| 1812.04754 (Gur-Ari et al., a tiny subspace) | the gradient's share in the top Hessian directions |
| 1706.04454 (Sagun et al.), 1901.10159 (Ghorbani et al.), 1912.07145 (PyHessian) | the Hessian's spectral density by stochastic Lanczos; negative mass |
| 1406.2572 (Dauphin et al., saddle points) | saddle-like against minimum-like curvature |
| 1705.07774 (Balles & Hennig), 2304.13960 (Kunstner et al.) | Adam as sign descent: per-coordinate sign flips |

To be checked against their abstracts before (s2)'s design freezes.

## Added 2026-12-16 for (s3p), which part of m (two web searches; search summaries only, no paper read)

| id | what it is for here |
|---|---|
| 2304.13013 (Wortsman et al., stable low-precision CLIP training) | spikes when the **second** moment is out of date for early layers, mainly the (patch) embedding: a v-side, "other"-group mechanism; (s3m) found v's swap keeps the excess, so it is a rival only for the "other" tensors (s3p) does not swap |
| 2501.06842 (SPAM, momentum reset) | spiked gradients accumulate in the momentum terms: the m-side picture (s3m) read; not per layer type |
| 2506.04805 (Bai et al., adaptive preconditioners trigger spikes) | spikes from Adam's own state dynamics, not the landscape alone; whole-model |
| 2304.09871 (Molybog et al.) | update vector large and uncorrelated with descent; whole-model |

No source found that swaps or resets one layer type's Adam moment, or splits a spike's cause between attention and MLP
optimiser state. (s3p) is not a replication.

## Added 2026-12-20 for (s3x)'s proposal, what in the foreign state sets the amount (three web searches; search summaries only)

| id | what it is for here |
|---|---|
| 2207.14484 (Cohen et al., adaptive EoS) [H] | Adam's stability is set by the **preconditioned** sharpness (threshold 38/η, which U2 already uses), not the raw one. So K1's raw d ᵀ H d may be the wrong metric. Amendment: K1′, the same quotient under the foreign state's own preconditioner, goes beside |
| 2609.18314 (*Beyond quadratic loss: the stability phase diagram of Adam*) [H] | spikes when an update crosses the quadratic core into a steeper wall: the overshoot depends on the step's length along high curvature. This supports the framing of K1 and K3; it is a whole-model account, with no foreign state |
| 2403.08763 (Ibrahim et al.) [S] | keeping or discarding Adam's state barely matters in continual pretraining: with high β the old state decays fast. Consistent with an effect confined to the 16-step window; no swap between runs |
| 2501.06842 (SPAM), 2304.09871 (Molybog et al.) [S] | already above: m-side accumulation; an update uncorrelated with descent (K2's quantity, read whole-model) |

No source found that predicts how much of a learning-rate overshoot passes through a *foreign* optimiser state, or
that relates it to the curvature or descent of that state's step at the receiving weights. (s3x) would not be a
replication.
**Read 2026-12-20 [H]** (one fetch each, first ≈ 40k characters verbatim, the rest summarised): 2609.18314's
criterion is spectral. Lemma 1 (§3) puts instability at "(1−β1)/(1+β1) λmax(D_t H_t) > 2/η", with D_t = diag[(√v̂+ε)⁻¹].
A directional slice along d̂ = D g / ‖D^½ g‖ (§4, Eq. 9) measures the core–wall landscape and is not a stability test.
It treats no learning-rate change and no state swap. In 2207.14484 the 38/η threshold is derived for full-batch,
frozen-preconditioner Adam (§4); in minibatch runs the preconditioned sharpness "never rises more than a bit beyond"
it (§5); a sudden learning-rate raise is not studied (only warmup, §5, Fig. 7); Rayleigh quotients along the step
are not computed. **For (s3x):** both criteria depend on the state only through v (D). (s3t) and (s3w) put the spread
mostly in m, so neither criterion alone can be what sets S. The step-direction candidates (K1–K3) stay primary, and
the foreign-preconditioned top eigenvalue λmax(D_X H) is the natural v-side beside.
