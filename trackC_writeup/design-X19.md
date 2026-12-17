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
among the most diffuse; the per-head date of the steepest E2 rise against the steepest entropy fall. *(The first read, 12-16, omitted this last beside: its per-step medians cannot date single heads. Added 2026-12-17 after CodeRabbit on #486 as `reading.json`'s `timing_beside`, with the E2 fall beside; `status-C.md` "X19a".)*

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

## X19f: the bridge to C8′ (frozen 2026-12-16, before any output)

**Question.** (s3m) put C8′'s early excess in Adam's first moment at 256: A0's own m with any v keeps it (XV 0.86 of
E's), 288's m with A0's own v removes it (XM 0.06). Does that carried step, on the attention weights, push the
heads toward the OV turn, and does the excess-carrying m push differently from the excess-removing one? If the own m
pushes toward the turn and 288's does not (or less), H2's optimizer artifact and the turn are one event at 256.

**Inputs (stored, CPU, float64).** A0's step-256 weights (`c4pdf_train._load_a0_256`; 70m harness, 6 layers × 8
heads, d_h 64); Adam states: A0's own at 256 (`c4pdf_bk._moments`), T288_3's at 288, F256's and G256's at 256 (the
files and digests of `c8ps3g_beside`). Directions u = −m̂ / (√v̂ + ε) per tensor (`c8ps3d_replay.adam_direction`,
weight decay left out), bias-corrected at the state's own step, and at 256 for the two mixes (as the (s3m) runs):

| state | m | v | (s3m)/(s3g) S of E's |
|---|---|---|---|
| OWN (= E's) | A0 256 | A0 256 | 1 |
| XV | A0 256 | T288 288 | 0.86 |
| XM | T288 288 | A0 256 | 0.06 |
| XA | T288 288 | T288 288 | 0.09 |
| XF, XG | F256 / G256 | same | 0.19 / 0.59 |

**Statistic.** Per head the first-order change of the projector cosine (X19a's ρ, a smooth stand-in for E2, which
jumps when an eigenvalue crosses the imaginary axis) along u: **g_h(u) = dρ_h(W + εu)/dε at 0**, analytic from
(dV_h, dO_h) (the qkv and dense parts of u), checked against a central difference. Negative = toward repulsion.
Each state's g is divided by ‖u_attn‖ (the norm of u on the 12 attention weight tensors), so states compare by
direction, not size.

| cell | rule (placed) |
|---|---|
| **(f1)** median over the 48 heads of g(OWN), against 20 random directions (per tensor Gaussian of OWN's per-tensor norms, seeds `x19f-<k>`) | **"toward the turn"** if below all 20 draws' medians; **"away"** if above all; else "not separated" |
| **(f2)** across heads, Spearman of g_h(OWN) with A0's realised Δρ_h (256 → 1000), one-sided permutation p (5000) | **"points the heads the way they turn"** if r > 0 and p < 0.05; else "not aligned" |
| **(f3)** paired over heads, median of g_h(XM) − g_h(OWN), head-bootstrap 95 % interval | **"the excess-carrying m pushes further toward the turn"** if the interval lies wholly > 0 (XM less toward); **"the other way"** if wholly < 0; else "no difference" |

**Reading.** "One event" (H2 and the turn) if (f1) "toward" and (f3) "further toward"; "the step pushes toward the
turn, but the excess's m no more than another's" if (f1) "toward" and (f3) "no difference"; otherwise "not linked
at 256". Beside: (f1)'s cell for XV, XA, XF, XG; the five states' medians set against their S (a rank, 5 points);
the same with E2's finite change at one update's size (lr 1e-3 × 1.58, E's window rate); per layer; Δρ over
256 → 512 in (f2)'s place.

**Calibration gate (refuses on a miss).** Planted effect: u = −∇_W Σ_h ρ_h (the steepest descent of every head's ρ,
of OWN's attention norm) reads "toward" in (f1) and (f3) with XM's place taken by a random direction reads "further";
planted null: 10 further random directions in OWN's place each read (f1) "not separated" in ≥ 8. Known answers: g
equals a central difference (ε 1e-6, float64) within 1e-5 relative on every head; ρ from these weights equals a
direct d × d computation within 1e-12; every state's step counter is as listed.

**Not established by design.** One order (A0's lineage, 70m harness); ρ, not E2, is differentiated; the step's
first order only (the window is 16 updates, and m decays at β₁ 0.9); weight decay left out; a push on the weights'
OV map is not the turn's cause (X19d would be).

**Budget.** 1 unit, CPU, minutes. Code `trackC_writeup/x19f.py`, tests `tests/test_x19f.py`; output
`data/trackC/x19/2026-12-16-f/`.

**Amended 2026-12-17, Blocked 240 (a), the user's, after the failed gate and before any state's output** (pushed 09:48:35; the re-gate ran on the amended code at 09:46:44, before the push; the read at 09:50:01, after it; times from the push log and the records' mtimes, corrected after #487 review 1).
(i) (f1)'s reference: **200** random directions (seeds `x19f-rand-<k>`, k < 200; the first 20 are the old ones), and
the cell reads against their **2.5 % / 97.5 % quantiles**, not their min / max ("toward the turn" below the 2.5 %,
"away" above the 97.5 %). (ii) Each g is divided by ‖u‖ on the **V and O parts** only (every head's V rows in the
fused qkv, and the dense weights), not on all 12 attention tensors: ρ does not depend on Q or K (`/challenge-pr` on
#485, finding 4). Everything else as frozen; the gate re-runs under the amended code before any read, and its
planted null (≥ 8 of 10) still applies. Post hoc in the sense that the gate's failure prompted it; no state was read.

## X19b: the sign test on identical tokens' parting (frozen 2026-12-16, before any output)

**Question.** C5 M1y: attention at layers 3–5 is needed for identical tokens to part (steps 512–1000). H1 says each
head writes "my token minus my context", so the attention write that parts a same-id pair should point **against**
their contexts' difference (each copy pushed away from its own context). Ordinary mixing (attractive OV) points the
other way, **into** each copy's context. Which, and does it change sign around the turn?

**Cells.** `pythia-410m` seeds 0, 1, 4 (C5 M1u's), steps 128, 256, 512, 1000, 2000, 4000, 143000; v1's 7 prompts
(≤ 512 tokens); the same-id pairs of `c5_m1u.same_pairs` (i < j) with i ≥ 2 (token 1 has no context once token 0
is left out); layers 3, 4, 5, 6 (0-indexed). One float32
pass per seed, step and prompt on the 3080 with forward hooks on each layer's attention and MLP (as `c5_m1v`).

**Statistic.** Per pair and layer ℓ, **c = cos(a_i − a_j, ctx_i − ctx_j)**, with a the layer's attention output
(raw residual coordinates, float64) and ctx_i = the mean of the layer's input tokens 1 ≤ k < i, each normalised to
the unit sphere (`c5_mean`'s frame; token 0 left out, as in the pairs). Per pair the mean of c over the four layers.

| cell | rule (placed) |
|---|---|
| per (seed, step): the median over pairs (7 prompts pooled) of the layer-mean c; 95 % interval by a pair bootstrap stratified by prompt (5000) | **"away from own context"** if wholly < 0; **"into own context"** if wholly > 0; else "not separated" |

**Reading.** **"H1's sign"** if "away" at both 512 and 1000 on ≥ 2 of 3 seeds; **"mixing's sign"** if "into" at both
on ≥ 2 of 3; else "mixed". **"Flips with the turn"** if, in addition to H1's sign, 143000 is not "away" on ≥ 2 of 3
seeds. Beside: per layer; per prompt (the sign agreement over 7); the cumulative version cos(u_i − u_j, ctx_i −
ctx_j) at the input of layer 7; a different-id baseline (for each same-id pair, a pair (i, k) with id_k ≠ id_i and
|k − j| smallest); the MLP write's c at the same layers.

**Calibration gate (on seed 0, step 1000's pass, before any cell is read).** Planted effect: a_i replaced by
−ctx_i reads "away"; planted null: each pair's write difference replaced by a random direction of the same norm (10
draws) reads "not separated" in ≥ 8. **Known answers:** h_{ℓ+1} − h_ℓ = a_ℓ + m_ℓ within 1e-4 relative (parallel
residual, as `c5_m1v` K2); the pairs equal `c5_m1u.same_pairs`; every cell has ≥ 50 pairs.

**Not established by design.** The sign only, not the size: how much parting a generic dynamics gives is X3g's
(Blocked 237); the attention write is the whole layer's, not the members'; diffuse attention is assumed in reading
"context" as the prefix mean (X19a's entropies say how diffuse); 410m only.

**Budget.** 1 unit; ≈ 15–25 GPU-min. Code `trackC_writeup/x19b.py`, tests `tests/test_x19b.py`; output
`data/trackC/x19/2026-12-16-b/`.

## X19g: when the members' specific share vanishes (frozen 2026-12-16, before any output; post hoc, beside U3)

**Question.** U3's arm (b), flipping the four 7d members' repulsive eigenvalues (`L5H2`, `L7H8`, `L12H5`, `L8H6`),
lowered copying (S2's G) by 1.0–1.9 % beyond 40 same-layer four-head draws at 1000–4000 ("weakened"); X5b found it
gone at 143000 ("survives", −0.1 %). Between them the heads' attractive share recovers (U2). Does the specific share
fade with the members' own recovery, or before it?

**Cells.** `pythia-410m` seed 0, steps **8000, 16000, 32000, 54000** (new); 1000, 2000, 4000 (U3's records) and
143000 (X5b's) beside, as stored. Per step U3's configurations for (b) only: base, `t_M`, `g_M`, `rnd_0`–`rnd_39`
(`c10_u3_run.cores_for`, `rnd_draws`, the same draws), S2's passes (`s2._Pass`), float32 on the 3080.

**Known answers (a step failing one is refused, the others run).** U3's (iii) on every head (the arm's read-back
E2 = 1, |Im λ| kept); (v) the hook's read-back; the float32 wiring (U3's `wiring_base`) is **recorded, not gated**:
X5b showed that the late steps' 1e-4 misses are float32 rounding, so in its place X5b's W3 is the check: the hooked
base G against the unhooked model's, and (b)'s effect is "not resolvable" where that gap is ≥ ¼ of |G_tM − G_base|.
Base V has no panel value at these steps, so (ii) is not checked (written so).

**Rule (placed; description).** Per step, G by S2's R2 against the 40 draws (`read_cells`). **v** = the first step
≥ 2000 whose label is not "weakened" (143000's "survives" bounds it). **r_M** = the first step after 1000 at which the
four members' median E2 (C10 U1's records, as stored) exceeds 0.25 (half the init's ≈ 0.5), "none" if never by
143000. **Reading:** "fades before the members recover" if v < r_M (or r_M none); "with" if v = r_M; "after" if
v > r_M. Beside: the relative excess (G_tM − median G_rnd) / G_base per step, set against the members' E2 and the
median head's E2 by step; the members' induction score (U3's `member_ind`); v1 NLL rise.

**Not established by design.** One seed; the grid is coarse (v and r_M are read on 8 steps); "the members' E2"
is the median of four heads; G is S2's copying readout on v1's prompts; post hoc beside U3, nothing scored.

**Budget.** 1 unit, ≈ 10–15 GPU-min. Code `trackC_writeup/x19g.py`; output `data/trackC/x19/2026-12-16-g/`.

## No `tools.design_preflight` report (stated 2026-12-17, after output)

None was produced and the omission was not argued before the freeze, as `CLAUDE.md` requires (CodeRabbit on #486). What stood in its place, before any output: each unit's planted gate (null and effect) on the real step-1000 weights, refusing its read on a miss. This note is written after the output and is not pre-freeze evidence; the lapse is `LESSONS.md` 6, 2026-12-17.
