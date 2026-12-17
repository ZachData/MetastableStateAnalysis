# X19′ — X19's three open rows that need no decision (thread design)

**Opened 2026-12-17** on the user's "continue from state for a minimum of 8hrs", from `docs/EXTENDED_STATE.md` §1
rows X19a′, X19a″, X19g′ (X19's Parked items; STATE's "Next" names them after the Blocked S4′ U3 (234) and X19f (240)).
X19 closed at its 5-unit budget; this is a **new thread with its own budget**, not more units of X19.
**Closed 2026-12-17 at its budget** (all three read; `status-C.md` "X19′ on one page"). After output only the
readers' `require=` key changed (a text key refused by `write_record`; `LESSONS.md` 2), each gate then re-run. Tier 1,
exploratory, unregistered. Scan: `lit-X19p.md`. Hypotheses as X19 (`EXTENDED_STATE.md` §6).

## Thread exit and budget

| | |
|---|---|
| units this thread may run without the user | X19a″, X19a′, X19g′ (none is Blocked; each fixes its family below before any output) |
| budget | **4 units** (the three, plus one close-out). At the budget the thread closes at what it knows |
| exit | each read under its own rule, or refused with its reason; a one-page "what X19′ established" in `status-C.md` |
| not opened here | X19c (replacement), X19d, X19e (the user's); X19f (Blocked 240); X1c, X6c (C8′, Blocked 241's budget) |

Order: X19a″ (weights only) → X19a′ (a short pass) → X19g′ (≈ 10–20 GPU-min). Each is pushed (code, tests) before
its first output; each gate refuses its read on a miss.

## X19a″: the turned OV map's non-normal part (frozen 2026-12-17, before any output)

**Question.** X19a found the turned heads' eigenvalues bunched and nearly real (B 0.74) but the map far from −c × a
projector (ρ −0.30). So is a turned head **repulsive as a field** (its quadratic form ⟨x, Mx⟩ negative for most
directions), or only in its spectrum, with a large non-normal part that pushes some directions out and pulls others in?
Eigenvalues alone cannot say (`lit-X19p.md`, 2607.09279 on another operator).

**Cells.** `pythia-410m` seed 0, C10 U1's 18 steps (`x19a.POLY`), 384 heads; `pythia-160m` seed 0 beside. Weights
only (no forward pass). Per head the raw map **M = O_h V_h** (d × d, rank ≤ d_h), as C10's E2 and X19a's ρ read it;
the effective map M̃ = O_h V_h Γ Π (X19a's) beside.

| statistic (per head) | definition |
|---|---|
| **η** (departure from normality) | 1 − Σ\|λ\|² / ‖M‖_F², λ the eigenvalues of V_h O_h (M's nonzero ones). 0 iff M is normal; the share of M's energy in the strictly upper part of its Schur form (Henrici) |
| **E2_sym** (the quadratic form's attractive share) | Σ_{μ>0} μ² / Σ μ², μ the eigenvalues of S = (M + Mᵀ)/2. E2's analogue for the field: 0 iff ⟨x, Mx⟩ ≤ 0 for every x |
| beside | E2 (C10's, Σ_{Re λ>0} \|λ\|² / Σ\|λ\|²); the numerical abscissa μ_max / ‖M‖_F and the spectral one max Re λ / ‖M‖_F; the same on M̃ |

**Rule (placed).** Cells that count: the **turned heads at 1000** (E2(M) < 0.5, as X19a), 410m; the median over heads,
head-bootstrap 95 % interval (5000).

| cell | label |
|---|---|
| η | **"strongly non-normal"** if the interval lies wholly ≥ 0.5; **"near-normal"** if wholly ≤ 0.2; else "partial" |
| E2_sym | **"repulsive as a quadratic form"** if wholly ≤ 0.35; **"indefinite"** if wholly inside [0.35, 0.65]; **"attractive as a quadratic form"** if wholly ≥ 0.65; else "not separated" |

**Reading.** "**A repulsive field**" if E2_sym reads "repulsive as a quadratic form"; "**spectral only**" if it reads
"indefinite" or "attractive" (the turn is in the eigenvalues, not in the sign of ⟨x, Mx⟩); "not separated" otherwise.
η's label is reported with it. Beside (description): the per-head paired change E2_sym(1000) − E2_sym(0) and η(1000) −
η(0) (step 0 is the random initialisation's reference), the medians by step, 160m.

**Calibration gate (before any real cell; refuses on a miss).** On real 410m step-1000 heads (one per layer):
(g1) a planted normal repulsion M = −Q D Qᵀ (Q = an orthonormal basis of col(O_h), D a positive diagonal) reads η ≤ 1e-9,
E2_sym ≤ 1e-12 (rounding of a rank-deficient [O, Vᵀ]), E2 = 0; (g2) a planted nilpotent M = Q N Qᵀ (N strictly upper triangular, Gaussian) reads η ≥ 0.99 (a nilpotent's computed eigenvalues are
O(ε^{1/k}), so its η reads ≈ 0.994 at d_h 64: the gate sets the rule's accuracy, not machine precision) and E2_sym in [0.40, 0.60]; (g3) 24 planted turned heads M = −Q D Qᵀ + Q N Qᵀ with ‖N‖_F² = 0.6 ‖M‖_F² read η's interval
inside [0.55, 0.65] and E2_sym's label is computed and recorded (a non-normal part this large can make the form indefinite;
that is the question, not a gate). **Known answers (refuse):** E2 from this code equals C10 U1's records at every step
(max |Δ| ≤ 1e-9); for one head per layer at 1000, η equals the dense complex Schur form's strictly-upper share of the full
d × d M within 1e-6 (amended before any output, 2026-12-17: two eigensolvers on an ill-conditioned spectrum), and S's nonzero eigenvalues from the fast route (QR of [O, Vᵀ]) equal `eigvalsh` of the dense S
within 1e-9 relative.

**Not established by design.** One seed per size; the raw map, not what the head writes with its attention pattern
(X19b reads writes); E2_sym weighs every direction of residual space alike, not the data's directions (X19a′ does
those); "field" here is the linear map's quadratic form, not the particle system's energy.

**Budget.** 1 unit, CPU minutes. Code `trackC_writeup/x19p_nn.py`, tests `tests/test_x19p_nn.py`; output
`data/trackC/x19p/2026-12-17-nn/`.

## X19a′: H1′, the top PC against other data directions (frozen 2026-12-17, before any output)

**Question** (X19a Parked (i); `/challenge-pr` on #485, finding 1). At 512–1000 the turned heads map the centred cloud's
top principal direction PC 1 against itself (p 0.0–0.015 against isotropic random directions). Any learned repulsive
map whose updates are variance-weighted would favour PC 1 over isotropic directions. Does PC 1 stand out among the
cloud's **own** directions (PCs 2–10, single tokens), and does it stand out more than a variance-weighted repulsion
would make it? The answer sets X19c's replacement family: a top-PC subtraction, a top-k whitening, or neither.

**Cells.** `pythia-410m` and `pythia-160m` seed 0 at steps **512, 1000, 2000** (one float32 pass each, X19a's
`one_prompt` setting: v1's 7 prompts, ≤ 512 tokens, eager attention). Per layer and prompt: the layer input's unit-
normalised tokens, centred; their top 10 right singular vectors PC_1…PC_10 and variance shares; 32 single-token
directions (positions ≥ 16, fixed seed), each (x_t − m) / ‖x_t − m‖; X19a's 200 random directions (`x19a.directions`,
same seed). Per head h and prompt p: a(u) = ⟨u, M̃u⟩ / ‖M̃u‖ (X19a's), and p_k = the share of the 200 random a(v) ≤ a(PC_k).

| statistic | definition |
|---|---|
| T_k | PC_k "targeted" if the head-bootstrap 95 % interval (heads resampled, their 7 prompts kept; 5000) of the median p_k over turned heads × prompts lies wholly ≤ 0.10 (X19a's (2) bar) |
| D | per head and prompt, a(PC_1) − median_{k=2..10} a(PC_k); its median and head-bootstrap interval |

**Rule (placed).** Cells that count: 410m, **1000**, the turned heads (E2 < 0.5).
"**PC 1 not targeted**" if not T_1; "**PC 1 singled out**" if T_1, D's interval wholly < 0, and T_k for at most 2 of
k = 2..10; "**a data subspace**" if T_1 and T_k for at least 5 of k = 2..10; "**graded**" otherwise.

**The variance plant (the generic rival, read beside the label and named in the reading).** Per turned head and prompt
a map M_g = −β Ĉ_p + G_h, with Ĉ_p the prompt's centred token covariance in that layer (unit Frobenius norm), G_h a
Gaussian rank-d_h head (centred like Π, unit Frobenius norm; fixed seed per head), and **one** β for the whole cell,
chosen by bisection so that the plant's median a(PC_1) equals the real median a(PC_1) at 1000. The plant is run through
the same rule. **Reading:** the label, then "**beyond variance**" if the plant's label differs from the real one, or
"**as variance alone gives**" if it is the same.

**Calibration gate (before the real cell; refuses on a miss).** On the real 410m step-1000 directions, 368 synthetic
heads (one per turned head, Gaussian G as above): (g1) −pc_1 pc_1ᵀ + G of equal norm reads "PC 1 singled out"; (g2)
−Σ_{k≤10} pc_k pc_kᵀ / √10 + G of equal norm reads "a data subspace"; (g3) G alone reads "PC 1 not targeted".
**Known answers (refuse):** a(PC_1) and p of PC_1 from this pass equal X19a's stored `a_pc`, `p_pc` at 512, 1000, 2000
within 1e-6 (the same weights and prompts; float32 passes on one device); the turned-head set equals X19a's.

**Beside (description).** T_k and D at 512 and 2000; 160m; the median p over the 32 token directions; the median
a(PC_k) against k and against PC_k's variance share (Spearman over k); the plant's β.

**Not established by design.** One seed per size; PCs are per prompt and layer, not a direction shared across
prompts; the plant is one generic rival (variance-weighted repulsion plus noise), not every one; a linear map read
without its attention pattern.

**Budget.** 1 unit, ≈ 10–20 GPU-min. Code `trackC_writeup/x19p_pc.py`, tests `tests/test_x19p_pc.py`; output
`data/trackC/x19p/2026-12-17-pc/`.

## X19g′: the members one at a time at 4000–16000 (frozen 2026-12-17, before any output)

**Question** (X19g Parked (i)). Flipping the four 7d members' repulsive eigenvalues together costs 2.9 % of copying
(S2's G) beyond 40 same-layer draws at 8000, and nothing by 16000. Is that one member's (`L8H6`, 0.98 on the probe?),
or spread over several?

**Cells.** `pythia-410m` seed 0, steps **4000, 8000, 16000**. Per step: base; for each member m ∈ {`L5H2`, `L7H8`,
`L12H5`, `L8H6`}: **t_m** (U3's arm t on m alone, `c10_u3_run.cores_for` with `which = {m}`), **g_m** (its gain arm);
and as m's null, **every head of m's layer outside 7d's 10 catalogue heads** flipped alone by the same arm (14 or 15
per layer; the exhaustive version of U3's same-layer draw, since single-head draws of 40 would repeat heads). S2's
passes (`s2._Pass`), float32 on the 3080, U3's known answers (iii), (v), and X5b's W3 as X19g.

**Rule (placed).** Per member and step, G by S2's R2 against that member's layer-mates (`s2.cell`, `r2_read`; "lower"
= below every layer-mate, chance ≈ 1/15 per cell under exchangeability); excess = (G_tm − median G_ctl) / G_base.
**Reading at 8000:** "**one head's**" if exactly one member reads "weakened" or "lost" and its excess is at most half
the joint excess (≤ −1.45 %); "**spread**" if two or more read "weakened" or "lost"; "**joint only**" if none does;
"graded" otherwise. Beside: 4000 and 16000; the sum of the four single excesses against X19g's joint one (additivity);
edit sizes; v1 NLL rise; each member's E2.

**Not established by design.** One seed; 12 cells at chance ≈ 1/15 each, so about one "lower" is expected by chance
across them (the 8000 reading uses four); a member's layer-mates are a smaller null than U3's draws.

**Budget.** 1 unit, ≈ 10–20 GPU-min. Code `trackC_writeup/x19p_g.py`, tests `tests/test_x19p_g.py`; output
`data/trackC/x19p/2026-12-17-g/`.

## No `tools.design_preflight` report (stated 2026-12-17, after output)

None was produced and the omission was not argued before the freeze, as `CLAUDE.md` requires (CodeRabbit on #486). What stood in its place, before any output: each unit's planted gate on the real design points (X19a″: a planted non-normal map and a nilpotent known answer; X19a′: the variance plant and a PC-targeting plant; X19g′: U3's gate and S2's rules unchanged), each refusing its read on a miss. This note is written after the output and is not pre-freeze evidence; the lapse is `LESSONS.md` 6, 2026-12-17.
