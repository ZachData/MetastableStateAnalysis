# X19 — why the OV turn happens (thread design)

**Opened 2026-12-16** on the user's "continue from state" (8-hour session), from `docs/EXTENDED_STATE.md` §1 X19
(the user's question of 2026-12-15: "why are these negative eigenvalues being implemented, and what is the
optimizer trying to do?"). Tier 1, exploratory, unregistered. Hypotheses H1 (subtracting the context), H2 (the
optimizer's), H3 (differentiation): `EXTENDED_STATE.md` §6.

## Thread exit and budget

| | |
|---|---|
| units this thread may run without the user | X19a, X19b, X19f, X19g (none is Blocked; each fixes its family below before output) |
| budget | **5 units** (the four, plus one close-out). At the budget the thread closes at what it knows |
| exit | each of X19a/b/f/g read under its own rule, or refused with its reason; a one-page "what X19 established" in `status-C.md` |
| not opened here | X19c (replacement; a design for the user to see before ≈ 1–2 GPU-h), X19d, X19e (the user's) |

## X19a: H1's three weights-and-records checks (frozen 2026-12-16, before any output)

**Model and cells.** `pythia-410m` seed 0, the released checkpoints of C10 U1's grid (`POLY`, 18 steps); 384 heads.
(3)'s layer question also on `pythia-160m` seed 0 (144 heads). v1's 7 prompts (`trackA_force.a1a.V1`), ≤ 512 tokens.

**The map read.** Per head the residual-to-write map as the head sees it: `M̃ = O_h V_h Γ Π`, with Γ = diag(LN1's γ)
and Π = I − 11ᵀ/d (LN's centring; its per-token scale is positive and drops out of every sign below). Beside, the
raw `M = O_h V_h` (C10 U1's E2 core). E2(M̃) is reported beside E2(M) at 1000, so a turn that lives only in the raw
core is visible.

**A forward pass is needed** (the row said "no forward pass"): the stored per-layer means (`data/trackC/c5/2026-10-24-u2`)
exist, but neither the top PCs nor attentions are stored for these steps (`plateau_attentions` was deleted
2026-11-01). One float32 pass per step and prompt on the 3080, `output_hidden_states` and `output_attentions`,
eager attention; ≈ 15–25 GPU-min with loading.

| check | statistic (per head h) | cell that counts | rule (placed, not calibrated on output) |
|---|---|---|---|
| (1) shape | **ρ_h = tr(M) / (√d_h ‖M‖_F)** on the raw core (−1 iff M = −c·P with P the orthogonal projector on col(O_h); ρ² is the share of the head's OV energy in "c × its projector") | the median ρ over the 384 heads at **1000**, head-bootstrap 95 % interval (5000) | **"projector-shaped"** if the interval lies wholly ≤ −0.5 (≥ 25 % of the energy in −c·P); **"spread"** if wholly > −0.25 (< 6 %); "partial" if wholly in (−0.5, −0.25]; else "not separated" |
| (2) shared component | **p_h = the share of 200 random unit directions v (Gaussian, then Π) with a(v) ≤ a(û)**, where a(u) = ⟨u, M̃u⟩ / ‖M̃u‖ is the cosine between a direction and what the head writes for it, and û the unit token mean of the layer's input (normalised tokens, `c5_mean.means`' definition), per prompt. p_h small = the head writes against the shared direction more than against a random one | the median of p over the **repulsive heads at 1000** (E2(M) < 0.5) × 7 prompts, head-bootstrap interval (heads resampled, their 7 prompts kept) | **"targets the shared component"** if the interval lies wholly ≤ 0.10; **"no more than a random direction"** if it contains 0.5 or lies above it; else "partial" |
| (3) sharpening and recovery | per head, sharpening **S_h = H_h(1000) − H_h(143000)** and recovery **R_h = E2_h(143000) − min_{512 ≤ s ≤ 4000} E2_h(s)**, with H_h(s) the mean over prompts and query positions t ≥ 16 of the attention entropy divided by log(t + 1) | the **within-layer** Spearman correlation of (S, R) over heads (ranks taken inside each layer, pooled), one-sided permutation p (heads permuted inside layers, 5000) | **"recovery tracks sharpening"** if ρ_S > 0 and p < 0.05; **"not tracked"** otherwise |

Beside (description, no rule): ρ at 0 and 143000, and ρ of M̃; per-head bunching B = |Σλ|² / (d_h Σ|λ|²) and imaginary share
Σ(Im λ)² / Σ|λ|²; (2) on the top principal direction of the layer's centred normalised tokens; (2) at 512 and 2000;
(3) pooled Spearman; per layer the mean H at 143000, and whether 410m's and 160m's layers 1–2 (0-indexed) rank
among the most diffuse; the per-head date of the steepest E2 rise against the steepest entropy fall.

**Reading against H1.** H1 predicts (1) projector-shaped or partial, (2) targets the shared component, (3) tracks.
"Worth a causal test" (the row's decision) if at least two of the three read H1's way; otherwise H1 is not carried
to X19c as the lead and the thread says so.

**Calibration gate (before any real cell; refuses on a miss).** On the real 410m step-1000 weights and pass:
(1) planted: one head per layer replaced by −c·P_{col(O)} + noise of energy share 0.5, ρ recovered within 0.02 of
−√0.5; a Gaussian M reads |ρ| < 0.2. (2) planted: M̃ replaced by −ûûᵀ + a Gaussian head of equal norm, p ≤ 0.05 on
every prompt; planted null: û replaced by a fresh random direction, the median p over heads in [0.35, 0.65]. (3)
planted: R = S + noise (Spearman ≈ 0.7) reads "tracks"; planted null: R permuted inside layers reads "not tracked"
in ≥ 17 of 20 draws (19 expected; ≥ 17 fails by chance ≈ 1.6 %).

**Known answers (refuse).** E2(M) from this code equals C10 U1's stored per-head records at every step (max |Δ|
≤ 1e-9); the pass's per-layer unit mean equals the stored `c5/2026-10-24-u2/seed0` means at 0, 1000, 143000 within
1e-4 (relative, float32 passes); every head's entropy is finite and in [0, 1].

**Not established by design.** One seed, one model for (1)–(2); "shared component" is the token mean and one PC;
diffuse attention reads the prefix as a whole, but a(û) reads the head's linear map only, not what it writes with
its real attention pattern (X19b reads that); correlation across heads, not cause.

**Budget.** 1 unit. Code `trackC_writeup/x19a.py`, tests `tests/test_x19a.py`; output `data/trackC/x19/2026-12-16-a/`.
