# X20 — the antisymmetric part of the heads' OV map (thread design)

**Opened 2026-12-17** on the user's word ("let's add these into state extended and test them whenever we're free
next"; the rows were queued in commit `abff9fae`). The question was asked in session: Track C's eigenvalue statistics
read the symmetric part, or the sign of Re λ; what happens to the antisymmetric (rotational) part, and what does
training do to it? Tier 1, exploratory, unregistered. `docs/EXTENDED_STATE.md` §1 "X20" holds the rows.

## The math (`tools/math_checks/x20_antisym_share.py`)

Per head M = O_h V_h = S + A, with S = (M + Mᵀ)/2 and A = (M − Mᵀ)/2. Write φ = ‖A‖_F² / ‖M‖_F² for the antisymmetric
share, η = 1 − Σ|λ|² / ‖M‖_F² for the departure from normality (X19a″), and ρ = Σ (Im λ)² / Σ |λ|² for the
spectrum's rotation share (X19a's "imaginary share"). Then, exactly:

  **1 − 2φ = (1 − η)(1 − 2ρ)**,  so  |1 − 2φ| ≤ 1 − η.

So X20a's first form ("‖A‖/‖M‖ over training") adds nothing to η and ρ, which are already measured. At the turned
heads at step 1000, η is 0.875 and ρ about 0.07 (medians; X19a″, X19a). Hence φ ≈ ½ − ½ · 0.125 · 0.86 ≈ 0.45: almost
half the map's energy is antisymmetric, and almost none of it is spectral rotation. The eigenvalues are nearly real
(X19a: ρ 0.48 at init → 0.07 at 1000), so training removed the rotation from the spectrum. What is left in A is the
**non-normal part**. The check's fact 4 gives the limiting case: a head that reads one subspace and writes into an
orthogonal one is nilpotent (η = 1), with φ = ½ exactly. That is transport, not rotation, and it splits equally
between S and A.

So the rows' question becomes: **is the turned heads' non-normal (and so antisymmetric) energy transport from what
the head reads into a different subspace, or a shear within the subspace it reads?** That is X20a below.

**X20a read 2026-12-17 12:25** (`status-C.md` "X20a on one page"): "the antisymmetric part is not rotation; it is
transport between subspaces, built toward re-read". After it, X20b is dropped by the identity (the S/A energy dynamics
are those of ‖M‖² and Re Σλ²), X20c does not open (ρ "small"), and X20d becomes the two blocks' causal test. The
budget below drops to 3 units (X20a, X20d, close-out).

## Thread exit and budget

| | |
|---|---|
| units this thread may run without the user | X20a (below); X20b (the update split), frozen on its own before its output |
| budget | **4 units**: X20a, X20b, X20d (the causal test; GPU) and a close-out. X20c (the rotation planes) runs only if X20a reads "rotation present" (with ρ ≈ 0.07 there are few planes to read). X20e (A's term in the token dynamics) needs its own sympy check first and is not in this budget |
| exit | each unit read under its own rule, or refused with its reason; a one-page "what X20 established" in `status-C.md` |
| not opened here | X20e; anything that feeds P6-R2 (a registered entry: whether a new instrument scores it is the user's call) |

Order: X20a (weights only, CPU, while (s3t) holds the GPU) → X20b (weights only) → X20d (≈ 10–20 GPU-min, after
(s3t)). Each is pushed (code, tests) before its first output, and each gate refuses its read on a miss.

**Already known, so not re-measured here:** QK's symmetric fraction per head over 19 steps (§3.12-J: flat at ½
through 512, `L7H8` 0.956 by 4000; the identity above says why it starts at ½); the transpose pilot (§3.12-M: `L7H8`'s
OV → Mᵀ, which flips A and keeps S, costs 0.94× its ablation at 4000; but Mᵀ also swaps the read and write subspaces,
§2.4.3, so it is not a clean test of A). X20d has to face that confound.

**Scan** (12-17): Saponati et al. 2502.10927 (QK's symmetric/skew split at the population level), 2605.18826
("routing" as QK's skew part), `p6_subspace/lit-6.md` and `p2b_imaginary/lit-2b.md` (the S/A framing, Phase 2b's
identity). Read/write subspace overlap per head is established as an instrument (2601.10266, a projection kernel on
principal angles; 2408.09503, a subspace matching score; 2406.09519, low-rank channels between layers; 2610.20748,
data-weighted read/write overlap). None found tracks a head's own read-against-write overlap through training, or
ties it to the antisymmetric part.

## X20a: is the antisymmetric energy transport? (frozen 2026-12-17 12:17, before any output)

**Cells.** `pythia-410m` seed 0, C10 U1's 18 steps (`x19a.POLY`), 384 heads; `pythia-160m` seed 0 beside. Weights
only. Raw map M = O_h V_h, as C10's E2 reads it.

| statistic (per head) | definition |
|---|---|
| **ω** (re-read share) | ‖P_R M‖_F² / ‖M‖_F², P_R the orthogonal projector onto row(V_h), the subspace the head reads. The share of the head's write, over isotropic inputs, that lands where the head itself reads. 1: M maps its read subspace into itself (all of A is a shear or rotation inside it); 0: pure transport (nilpotent). Chance for a write in general position: d_h / d = 0.0625 |
| beside | ρ, η, φ (each also checks the identity); E2; ω_sub = tr(P_W P_R) / d_h, the unweighted mean cos² of the principal angles between col(O_h) and row(V_h); QK's φ and its query/key subspace overlap at RoPE offset 0 (all dims) |

**Rule (placed).** Cells that count: the **turned heads at 1000** (E2(M) < 0.5, as X19a, X19a″), 410m; the median
over heads, head-bootstrap 95 % interval (5000, seed 20261217).

| cell | label |
|---|---|
| ρ (first) | **"rotation present"** if the interval lies wholly ≥ 0.15; else ρ is "small" |
| ω | **"transport between subspaces"** if the interval lies wholly ≤ 0.2; **"mostly re-read"** if wholly ≥ 0.5; else **"partial"** |
| Δω = ω(1000) − ω(0), paired per head | **"built toward re-read"** if the interval lies wholly ≥ +0.05; **"built away"** if wholly ≤ −0.05; **"as at init"** if wholly inside [−0.05, +0.05]; else "not separated" |

**Reading.** If ρ is "small": "**the antisymmetric part is not rotation; it is** <ω's label>" (for example "...it is
transport between subspaces"), followed by Δω's label ("..., as at init"). If "rotation present": "**rotation present**", with
ω's and Δω's labels beside, and X20c opens. Beside (description): the medians by step, the turned heads against the
rest, 160m, QK.

**Calibration gate (before any real cell; refuses on a miss).** On the real step-1000 410m heads, one per layer (24),
with each head's own V_h (its read subspace R) and its O_h's singular values:
- (g1) a planted re-read head (O′ = an orthonormal basis of R times O_h's singular values) reads ω ≥ 1 − 1e-9;
- (g2) a planted transport head (O′'s columns in R⊥) reads ω ≤ 1e-12, with η ≥ 0.99 (a nilpotent's computed
  eigenvalues are O(ε^{1/k}), as in X19a″);
- (g3) planted heads with ω set to 0.3, 0.05 and 0.8 (O′ = O_in + O_out, built in R and R⊥ to that energy split)
  read within 1e-9 of the plant. Run through the rule (24 heads, the bootstrap), they read "partial", "transport
  between subspaces" and "mostly re-read". Paired against (g4)'s null heads as step 0, the 0.3 plant's Δω reads
  "built toward re-read", and a second null draw's reads "as at init";
- (g4) a null: O′ a Haar-random orthonormal basis times O_h's singular values. Its median ω lies in [0.03, 0.10]
  (chance 0.0625), and the rule reads "transport between subspaces".

**Known answers (refuse).** E2 from this code equals C10 U1's records at every step (max |Δ| ≤ 1e-9, `x19a.known_e2`).
η equals X19a″'s records (`data/trackC/x19p/2026-12-17-nn`) at every step within 1e-9. The identity
1 − 2φ = (1 − η)(1 − 2ρ) holds for every head at every step within 1e-9.

**Not established by design.** One seed per size. ω weighs input directions isotropically, not by the data (X19a′
reads data directions). It reads where the write lands, not what later layers read (the Talking Heads question).
"Transport" here means the linear map's geometry, not the particle dynamics' (X20e). The label bands are placed,
not calibrated against an alternative model.

**Budget.** 1 unit, CPU minutes. Code `trackC_writeup/x20a.py`, tests `tests/test_x20a.py`; output
`data/trackC/x20/2026-12-17-a/`.

## Preflight (argued, not run)

`tools.design_preflight` checks five shapes of a rule that cannot reject. Here: the counted bands (≤ 0.2, ≥ 0.5) sit
well clear of the null's 0.0625 on the side the rule reads, and (g4) runs the null through the rule. The plants at
0.05, 0.3 and 0.8 put one plant in each band, so no band is unreachable. There is no ceiling (ω can rise or fall from
chance), and no p-value floor (bootstrap intervals, not ranks). The one shape the gate cannot see is a band nearly
every head leaves: init's heads, at chance, already sit in the "transport between subspaces" band, so ω's label at
1000 says little alone. That is why Δω, the paired change from step 0, is counted too, and the reading quotes both.
