# C5 M1n — what the k ≥ 3 terms of E_β are: a Gaussian-matched null with a surrogate calibration (frozen 2026-12-13, before any real output)

**Opened 2026-12-13** on the user's "continue from state for at least 6hrs", as `docs/EXTENDED_STATE.md` X3 (the
user's question of 2026-12-12; not Blocked; it follows C5 M1x). Tier 1, description; nothing registered; no label beyond the
one below. Scan: none new (`lit-C5.md`; the surrogate is the standard Gaussian-matched one, used here as a null and
not as a literature claim). Budget: **1 unit + close-out, one GPU run (≈ 20 GPU-min), no re-runs.** Exit: the rule below
read on the primary cells, or a calibration refuses.

**Revised before any real output (same day).** The first version compared the cloud's k ≥ 3 share D with the null's directly,
drawing a fresh Z per state. The planted-null check (synthetic clouds only; no model was run) read D = 0.17 and ρ = 0.58 on a
series that *is* Gaussian: a Gaussian re-sampled from a sample covariance is biased at this n / d, and independent noise per
state corrupts the null's change between states. Two changes: **common random numbers** (one Z per draw for every state of a
series) and a **surrogate**: each null draw is run through the same operator again, which is the reading the pipeline returns
when the truth is Gaussian with this cloud's spectrum and n / d. The unit reads the excess over the surrogate. Both are in
`c5_m1n.py` and `tests/test_trackC_c5_m1n.py`, pushed before the run.

## The question

C5 M1x (`status-C.md` "C5 M1x on one page"): at the heads' β = 3.5 the k ≥ 3 terms of E_β carry 0.20–0.29 of the break's
drops on every raw seed, and on the token-centred cloud they carry the whole drop (median share 1.17 at 512, 0.84 at 1000;
the k = 2 term moves against them at 512). **Is that "structure beyond the second moment", or what the first two moments
of the cloud already imply?** E_β's k = 1 term is the squared norm of the cloud's mean; k = 2 is the squared Frobenius norm of
its second-moment matrix; k ≥ 3 depend on the higher cumulants of the token distribution (clusters, heavy tails, massive
coordinates) *and* on the lower ones, through the finite number of tokens (n ≤ 512 in d = 1024) and the renormalisation. A
cloud that is Gaussian with the same mean and covariance has the lower ones and none of the higher cumulants.

## The null and the surrogate (fixed here)

For one state's cloud U (n unit rows, float32; the raw cloud, or the centred and re-normalised one), with μ its mean row and
Xc = U − μ: with Z (n × n) standard normal, X = Z Xc / √n + μ, each row re-normalised. X's rows are Gaussian with U's mean and
(biased, 1/n) covariance, rank-deficient as U's is. **One Z per draw is shared by every state of a (seed, step, prompt) series**
(common random numbers), so the null's change from layer to layer is the cloud's change in mean and covariance. The null's moments
m_k^null (k = 1…24) are the mean over **R = 6 draws** of mean_{ij} ⟨X_i, X_j⟩^k (the diagonal contributes 1/n to every m_k).
Its E_β, terms and drops are the same functions of m as the cloud's (`c5_m1_moments.terms`).

**The surrogate.** Each of the 6 draws X_r (a series of 25 Gaussian clouds, one per state) is itself a "cloud": its moments (a single
draw) go through the operator again (R2 = 6 draws) to give its own null. The drops of X_r's series, with that second null, give the
reading D_surrogate that the pipeline returns when the truth is second order, at this cloud's spectrum and n / d. Pooled over
r and the 7 prompts.

## Input

`pythia-410m` seeds **0, 1, 4** (the development set, an ordinary seed, and a PolyPythias outlier, `a5_seeds.OUTLIERS`), steps
**128, 256, 512, 1000**, the 7 v1 prompts, 25 states, frames **raw** and **cen** (C5 M1x's; the ln1 frame read as raw there and is
not repeated), one float32 pass per (seed, step) with TF32 off (as `c5_m1x.one_pass`), the draws on the GPU in float32 and the
moments in float64. β ∈ {1, 3.5, 5}.

## The reads (family fixed here)

For each (seed, frame, β, step) the cloud's drops are A5's (rel. fall > 1e-3 of E_β^cloud between states t−1 and t), pooled over
the 7 prompts; cells with fewer than 10 drops (cloud or surrogate) are thin and not read. Per drop, with ΔE the cloud's change and
ΔT_k the change of the k-th term:

| # | statistic (median over the cell's drops) |
|---|---|
| s_k | the cloud's share ΔT_k / ΔE, k ∈ {1, 2, ≥3} (C5 M1x's) |
| e_k | the null's term over the *cloud's* drop, ΔT_k^null / ΔE |
| ρ | the fraction of the cloud's drop the null reproduces, ΔE^null / ΔE (beside; not in the label) |
| D | s_{≥3} − e_{≥3}: how much of the drop the k ≥ 3 terms carry beyond what the matched Gaussian's do |
| D_surr | the same D on the surrogate's drops |
| **E_D** | **D − D_surr**: the excess over what the pipeline reads on a series that is Gaussian by construction |

**Primary cells:** raw β = 3.5 and cen β = 3.5, step 512 (the break), per seed. **The rule (placed, not calibrated; description),
on E_D:** **"beyond second order"** if E_D ≥ 0.20; **"second order"** if |E_D| < 0.10; **"below the null"** if E_D ≤ −0.10; else
**"graded"**. The unit's sentence for a frame is the label shared by ≥ 2 of the 3 seeds, else "mixed". The 0.10 and 0.20 are placed
from the planted values below: the planted null's E_D reached 0.052 (so 0.10 is about twice its noise), the planted effect's
0.38–0.51 at β 3.5 and 5 (so 0.20 is about half).

## Calibration (the tests and the run's preflight; known answers, refused otherwise)

| # | check | refuses when |
|---|---|---|
| C1 | **planted null**: 7 series of 25 Gaussian clouds over the same tokens (n 200, d 64, drifting spectrum and mean) through the full pipeline at β 3.5: \|E_D\| < 0.10. *Pre-freeze reading (synthetic, β 1 / 3.5 / 5):* E_D 0.010 / 0.047 / 0.052, D 0.018 / 0.18 / 0.27 (the raw D is biased, which is why the surrogate) | outside |
| C2 | **planted effect**: 4 tight clusters with the same covariance machinery, weight moving along the series: E_D ≥ 0.20 at β 3.5. *Pre-freeze:* 0.069 / 0.384 / 0.514 | below |
| C3 | the null reproduces the cloud's lower moments: over all states and prompts, the median of \|m₁^null / m₁ − 1\| and \|m₂^null / m₂ − 1\| ≤ 0.25, per frame (a null that misses the first two moments is not matched) | larger |
| C4 | the cloud's moments from this pass equal C5 M1x's stored records (`data/trackC/c5m1x/2026-12-13`) to 1e-9 relative | outside |
| C5 | records populated: finite, shapes (25, 24), the null's std over draws finite and ≥ 0, a surrogate per β | any fails |

C3's 0.25 is placed (the two lower moments are what "matched" claims). If C3 refuses, the unit closes at "the null is not matched
at this n / d" with the measured errors.

## Amendment (2026-12-13, after the pass, before any E_D was read)

The first `read` **refused at C3**: the centred cloud's m₁ is ≈ 1e-5 by construction (its mean is removed), so the median
relative error of the null's m₁ against it was 6.2, a ratio to ≈ 0 (the raw frame's m₁ and both frames' m₂ passed: median errors
0.021 / 0.024 raw, 0.093 centred m₂; C4 passed at 0.0, bit-identical). C3 is amended for the **centred m₁ only** to an absolute error,
median ≤ 0.01 (placed: the scale of the null's own sampling mean, ≈ 1/n); the 0.25 relative bound stands for the others. This does not
touch D: D = s_{≥3} − e_{≥3} uses only the k ≥ 3 terms' share. The amendment was made after seeing C3's output and before reading
any cell, and it loosens a gate: that is on the record here and in `status-C.md`.

## Lean (written before any real output, not a reading)

Raw β 3.5, step 512: **"graded"** 35 %, **"beyond second order"** 30 %, **"second order"** 25 %, "below the null" 10 %. The centred
cloud: **"beyond second order"** 45 %, "graded" 30 %, "second order" 20 %, "below the null" 5 %. The centred cloud's drop is all
k ≥ 3 with the second moment rising against it, which looks like structure; but the same arithmetic (a rank-deficient covariance,
512 tokens in 1024 dimensions) may produce a k ≥ 3 term that moves whenever the covariance does, and the surrogate is built to
remove exactly that.

## Not covered

Which tokens or directions carry the excess (the pile's location), any cause, other models, the ln1 frame, other step sets, a null
that matches a third moment (skewness), clusters named by HDBSCAN. "Beyond second order" does not say "clusters": it says the
cloud's higher cumulants carry what the matched Gaussian's do not. ρ (the null's reproduction of the drop) reads ≈ 0.6 even on the
planted Gaussian series (sampling noise between a sample and its null), so it is reported and not used.

## Worth challenging

1. **A Gaussian-matched null with a surrogate**: the alternatives were a shuffled-coordinate null (destroys the massive-coordinate
   structure, which may be the structure) and an isotropic null (matches nothing). The surrogate costs 7× the null's compute and is what
   makes the readout calibrated at the real n / d; the price is that "second order" is relative to this pipeline's own bias.
2. **Three seeds and four steps**, not ten: the null is seed-by-seed and the question is whether a rule fixed on seed 0 reads
   alike elsewhere; ten seeds would be a second unit.
3. **Thresholds 0.10 / 0.20 placed from two planted series**, one effect size (4 clusters); a weaker effect would sit in "graded".
4. **The first version failed its own planted-null check** before any real run (D 0.17 on a Gaussian series), and was revised the same
   day; the failing numbers and the revision are written above, and no real-data output exists from either version.

## No `tools.design_preflight` report (added 2026-12-13 after CodeRabbit on #482; this is an argued omission, not pre-freeze evidence)

CLAUDE.md asks a design to cite its preflight report's sha256 before it freezes, or argue the omission. None was run before this freeze. This unit has a rule against a null (E_D bars 0.10 / 0.20), so the tool applies in principle. Its pre-freeze evidence was the planted null and planted effect (C1, C2) through the full pipeline at 200 × 64 uncentred (E_D 0.047 and 0.384); it had no dosed control. The real-size, centred version with three strengths ran post hoc (`status-C.md` "C5 M1n, beside: the calibration at the real design size": null 0.02, effect 0.41–0.43 at every strength tried, ceiling not located). A tool report on E_D with a dosed control has not been produced.
