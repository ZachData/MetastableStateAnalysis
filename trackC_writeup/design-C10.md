# Track C — design: C10 U1, the heads' operator turn across models, seeds and schedules

**Opened 2026-12-10** (05:40). The statistic, the cells' list and the leans are the user's freeze of
ROADMAP §8 C10 (Blocked 230, "freeze as written", 2026-12-10 05:15). This file fixes what that text left
to the code: the grids, the tie rule, when a date is readable, and L3's comparison. **Pushed with the
reader and its tests before any C10 output.** Tier 1, descriptive, weights only (no forward pass), CPU.
Scan: `lit-C10.md`. **Budget: 1 unit + close-out. Exit: the table below read on every cell, or a
known answer refuses.**

## The question

On 410m seed 0 the median head's attractive share of its OV operator falls from 0.48 (128) to 0.09
(512) and 0 (1000–2000; 62 % of heads exactly repulsive at 1000, `PROJECT.md` §3.12 A). On 70m's
harness arm A0 it only dips (0.514 → 0.40, C9 U2b). Is the turn (i) a size effect, (ii) dated by the
schedule as the token-level break is, (iii) a recipe property shared by seeds?

## The statistic (frozen, Blocked 230)

Per head h and checkpoint s: **E2_h(s)**, the attractive energy fraction of the head's d_head × d_head
OV core, Σ|λ|² over Re λ > 0 divided by Σ|λ|² (`c9_u2.attractive_fraction` on `c9_u2.head_cores`,
the producer of C9 U2a, unchanged). Over all heads of all layers:

- **m(s)** the median of E2_h(s); **z(s)** the share of heads with E2_h(s) = 0 exactly (no eigenvalue
  with Re λ > 0).
- **d = 0.5 − min_s m(s)**, the turn's depth; **s\*** the step of the minimum, **the first such step on
  a tie** (410m's m reads 0 at more than one step).
- Beside: z(s\*), max_s z(s), m(0), and m on the run's whole grid.

**Readable date (fixed here).** s\* is read as a date only if the head-bootstrap 95 % interval of m(s\*)
lies wholly below that of m(0) (5000 draws over heads, `np.random.default_rng([20261210, run index])`).
Otherwise s\* is "no dip". No placed constant: the run's own init is the reference.

## The cells (fixed here; 37 runs, every grid as stored)

| family | runs | grid | where |
|---|---|---|---|
| 70m released | `pythia-70m` (seed 0), `-seed1` … `-seed9` | the 18 PolyPythias steps 0, 2, 4, …, 512, 1000, 2000, 4000, 8000, 16000, 32000, 54000, 143000 | `HDD_1TB/mets_data/hf` |
| 70m long ramp | `pythia-70m-warmup01` | the same 18 | same |
| 70m harness (C4) | A0, F, A0′, F′ | C4's 29 states 0–4000 | `HDD_1TB/mets_data/c4`, `c4pc` |
| 70m flat, part peak (C4′ (d)) | F½ (`Fh`), F⅒ (`Ft`) | their 77 steps 0–1000 | `HDD_1TB/mets_data/c4pdf` |
| 160m released | `pythia-160m`, `-seed1` … `-seed9` | the 18 | `HDD_1TB/…/hf`, `Mets_hdd_storage/hf` |
| 410m released | `pythia-410m`, `-seed1` … `-seed9` | the 18 | `Mets/data/hf` (seed 0), `HDD_1TB/…/hf` |

Seed 0's extra released steps (1, 7000, …) are not read, so every released run has the same grid.
The harness arms stop at 4000 and F½, F⅒ at 1000: their minimum is over their own window.

## The leans (frozen, Blocked 230; how each is read, fixed here)

| lean | text | reads "holds" when |
|---|---|---|
| L1 | d < 0.3 on every 70m run | d < 0.3 on all 17 70m runs (seeds 0–9, warmup01, A0, F, A0′, F′, F½, F⅒); else the runs over it are named |
| L2 | d > 0.4 on all ten 410m seeds | d > 0.4 on all ten |
| L3 | on 70m the minimum's date moves with the schedule as the break's does | (i) warmup01's s\* is later than every 70m seed's s\* (the break: 2000 against 1000, C6, C4′ U1) and (ii) F's s\* is earlier than A0's, and F′'s than A0′'s (the break: earlier with no ramp, C4, C4′ (c)). "Unread" if any of these dates is not readable; else "fails", naming (i) or (ii) |

160m is description: no lean was frozen on it.

## Known answers (each refuses)

1. **The producer.** On A0, A0′ (every step) and 410m seed 0 (its 18 steps), every head's E2 equals C9
   U2a's stored `e2` (`data/trackC/c9/2026-11-26-u2a/weights`) to 1e-12. Seed 0's 70m loader (a
   snapshot directory) is the harness loader's (`c4_read.load_local`), so one path reads every run.
2. **The reader on planted series, on every real grid:** E2 drawn at 0.5 ± 0.1 per head at every step
   reads d ≈ 0 and "no dip"; the same with every head moved to 0.1 at one planted step reads d ≈ 0.4,
   s\* that step, readable, at each grid step past 0; two equal minima read the first.
3. **410m seed 0's quoted series:** m(128) 0.48, m(256) 0.39, m(512) 0.09, m(1000) = 0 and z(1000)
   0.62, to the two digits quoted (ROADMAP §8 C10, `PROJECT.md` §3.12 A).
   **Amended after its first run (2026-12-10 06:10, before any read):** it refused at m(256) 0.3846 against
   "0.39". The ROADMAP's two digits are a double rounding, 0.3846 → `PROJECT.md` §3.12 A's 0.385 → 0.39;
   rounded once, 0.3846 is 0.38 (CodeRabbit on #478). Known answers 1 and 2 had passed (the producer equal to C9's per-head records, max
   difference 0.0). The check now compares with §3.12 A's three-decimal row (0.481, 0.385, 0.094,
   0.000) within 0.0005; z(1000) as before. The E2 records keep the code they were written under
   (the change touches `known` and the read's provenance only); `read.json` names both codes.

## Not established by design

Descriptive: no null distribution for d, no test across families. One statistic of each head's
residual-space core, energy-weighted; the token-space OV circuit (Elhage et al.'s count) is not read.
Grids differ by family (29 and 77 states against 18), so dates compare within a family only; L3's (ii)
pairs share a grid. The harness arms stop at 4000, so a minimum after 4000 is not seen there. What the
turn does for induction, and patching OV between arms, are C10's later units, not this one.

## Worth challenging

1. **The readable-date rule.** It is mine, not frozen text: a run whose median never leaves its init's
   band gets no date, so L3 can read "unread" rather than a date picked from noise.
2. **The 18-step common grid for released runs**, dropping seed 0's extra steps, so a minimum is not
   found on seed 0 only because it was sampled more often.
3. **L3 as signs of order**, not sizes: the break's dates are on coarse grids, so only "later" and
   "earlier" are claimed for it.

## U2: the late reversal and the flat arms (Blocked 231 (a), (d); description)

**Opened 2026-12-10 12:30** on the user's "continue from state", taking 231's recommendation ((a) and
(d) first; (c), the OV-patching design, after). Recorded as "(a), (d) taken, the user to confirm"; (b)
and (c) stay in Blocked 231. **Written before any U2 number was computed.** Tier 1, description, no
lean, nothing registered. Input: U1's stored E2 records only (`data/trackC/c10/2026-12-10-u1/e2/`, code
`893b86238b7f`, read-only); no forward pass. Reader `trackC_writeup/c10_u2.py`. **Budget: 1 unit**
(this, with its writing). **Exit:** both tables below filled on every named run, or a known answer
refuses. Bootstrap: 5000 draws over heads, `np.random.default_rng([20261210, 2, part, run index])`.

**(a) The late reversal** (U1 Parked (i)). Runs: the 31 released runs (70m × 10, warmup01, 160m × 10,
410m × 10) on the 18-step grid. Per run, with s\* as in U1:

| quantity | definition |
|---|---|
| r | the first grid step after s\* with m(s) > 0.5; "no reversal" if none |
| m_end, its interval | m(143000) and its head-bootstrap 95 % interval; **"above ½"** iff the interval lies wholly above 0.5 |
| share_end | the share of heads with E2 > 0.5 at 143000 |
| turned back | among heads with E2(s\*) < 0.5, the share with E2(143000) > 0.5 |
| from the dip | among heads with E2(143000) > 0.5, the share with E2(s\*) < 0.5 |
| per layer (beside) | each layer's median E2 at s\* and at 143000 |

The reading per family: how many runs read "above ½", and r's range. No null is claimed for
"turned back" (a head's E2 at two steps 142k updates apart has no exchangeable reference here).

**(d) No turn without a ramp.** Pairs that share init and data order (C4, C4′ (c), C4′ (d)): (F, A0)
and (F′, A0′) on C4's 29 steps; (F½, A0) and (F⅒, A0) on the steps the D grid shares with C4's
(≤ 1000). Per pair and shared step s, Δ_h(s) = E2_flat,h(s) − E2_ramp,h(s) on the same head, and the
median of Δ with its **paired** head-bootstrap 95 % interval (heads resampled once for both arms).
A step **separates** iff that interval excludes 0. Per pair: the separated steps and their sign; the first
step where Δ separates above 0 ("flat more attractive"); each arm's max m and its step.
**Known answers (each refuses):** (K1) at step 0, Δ_h = 0 on every head of every pair (shared init);
(K2) on A0 against itself + 0.1 at one planted step, only that step separates, above 0; against
itself, no step separates.

**Not established by design:** why 70m and 160m reverse (no forward pass, no loss read); whether the
flat arms' rise is the schedule's (one init, one order per pair, two pairs on the full window).
(d) is paired by construction, so it is not U1's unpaired readability rule (L3 stays "unread"; 231 (b)
is the user's).

## U3 (frozen 2026-12-15 14:36, the user's: Blocked 233 D1 (a-eig), D2 (c), D3 (a), D4 (a), D5 (a)): what the turn does, by undoing it

*Proposed text kept below as drafted; what the freeze fixes is in "U3: frozen" at the end of this file.*

**Drafted 2026-12-10 13:10** on the user's "continue from state", after U2 closed. **Proposed, not frozen**:
the decisions below (D1–D5) are the user's (Blocked 233), and nothing is run on GPU until they are taken.
Built before the freeze, needing no decision: the sympy check `tools/math_checks/c10_flip.py` (4 of 4) and
the weights-only edit sizes `trackC_writeup/c10_u3.py sizes` (`data/trackC/c10/2026-12-10-u3-sizes/
sizes.json`, sha256 `9c07bc8980cd`). Scan: `lit-C10.md` "U3". Tier 1.

**The question (C10's "what does it achieve").** On 410m the median head's OV is exactly repulsive at 1000, with 60–66 % of heads exactly repulsive (U1:
median E2 0 at 1000–2000) while the induction members form in (512, 4000] and the energy break sits at
128–512. If each head's operator is made attractive again, with its rotation and its magnitudes kept, does
in-context copying survive, and does the energy break move?

**The arm, t (the turn undone; D1 (a)).** Per head, K = O V in S2's frame (`s2.head_frame`: an orthonormal
basis of col(O) + row(V), 2k dims, centred W_O, LN1's γ in W_V). K has rank k, so the edit acts on its
restriction to its column space, as S2's (b-schur) does: with U an orthonormal basis of col(B), T = Uᵀ K U
(k × k) = V S Vᵀ (real Schur); each block of S with Re λ < 0 has its real part flipped (imaginary part
kept; math check facts 1–2), S′; K′ = K + U V (S′ − S) Vᵀ Uᵀ, carried by S2's rank-2k hook. This is
`c10_u3.arm_t`, the function the harness tests (the text first said "the Schur form of the 2k core", which
is a different matrix; corrected after CodeRabbit on #479 round 2). K's nonzero eigenvalues are T's, so
E2 is read on T. Read back, every head's E2 is 1 at every step measured. **Its size** (‖K′ − K‖ / ‖K‖, median over
384 heads, q90): 512: 0.33 (0.37); 1000: 0.67 (0.81); 2000: 0.75 (1.13); 4000: 0.55 (1.07); 143000:
0.26 (0.75). That is S2's arm (a)'s scale (0.66–0.71), so S2's doubly matched controls apply as built.
**Not unique (`/challenge-pr` round 2 on #479, finding 2; measured 14:47, `c10_u3.py order`, `order.json`
sha256 `e655bfcb5fa0`, code `4f60f87f9c75`):** a real Schur form is not unique for a non-normal T, and the
edit depends on the block order. Between Re-λ-negative-first ('lhp') and positive-first ('rhp') the edit
moves by a median 0.48 of its own size at 512 (q90 0.61), 0.0 at 1000 and 2000 (most heads entirely
repulsive; q90 0.42, 0.57), 0.15 at 4000 and 0.55 at 143000 (q90 0.99); read-back E2 is 1 under the
default order (the harness) and 'lhp' (`order.json`); 'rhp' was not read back. The basis-free alternative, **t-eig**: T = Q Λ Q⁻¹, each Re λ < 0 flipped, T′ = Q Λ′ Q⁻¹ (the
spectral-projector flip T − 2 Σ Re λ P_λ; S2's (b-eig) is built the same way), is defined on every head
(cond(Q) median 70–79, max 5.8e3) and larger: median 0.47, 0.78, 0.85, 0.69, 0.42 of ‖K‖ at the five
steps (q90 0.52–1.18), and 0.53–1.04 of the Schur edit's size away from 'lhp'. So D1 (a) needs its form.
**Rejected, measured:** writing the flip into W_O (W_O ← O E′ E⁻¹, math check fact 3) edits K by a median
2.2–13 ‖K‖ and up to 6300 ‖K‖ (E's condition number reaches 10⁵), which would test the blow-up rather
than the sign.

**Readouts (S2's, unchanged):** G, the repeat gain on 7d's 16 repeated random sequences (copying); V, the
energy break's violations on v1's 7 prompts; D, displacement; beside, v1 NLL and the four 7d members'
induction scores. **Steps:** 1000, 2000, 4000, 143000 (turned); 512 beside (half turned, median 0.09).
**Controls:** S2's 40 doubly matched draws per step (same ‖K′ − K‖ and ‖K′‖ per head, random in the
arm's span) and the gain arm (K := c K); S2's labeller (lower / higher than every control, beyond the gain
arm). **Readings (proposed, D3):** per step, G "survives / weakened / lost" by S2's R2 rule; V's label
by S2's R1 rule, read as description (no prediction is placed for V's direction).

**The weights-only known answers, already run (2026-12-10 13:25, before the freeze; `c10_u3.py harness`,
`harness.json` sha256 `c4ea5b0c0c92`):** arm t built in S2's own frame (`s2.head_frame`: centred W_O,
LN1's γ in W_V), parallel to `s2.arm_b_schur`. At 512, 1000, 2000, 4000 and 143000, on all 384 heads,
the read-back E2 is 1.0, |Im λ| is kept exactly (0.0 error), and one doubly matched control per head
(S2's `control_core`, arm b's span) matches the arm's two norms to 4e-16. Sizes in S2's frame (median, q90):
0.33 (0.37), 0.67 (0.81), 0.75 (1.13), 0.55 (1.07), 0.26 (0.75): the residual-metric numbers above. The
frame's own median E2 is 0.096 at 512 and 0.390 at 143000 (C10's raw-weight E2: 0.094, 0.392), so
centring and γ barely move the statistic. The forward-pass known answer (the hook reproduces the model)
is S2's G0, already passed, and is re-run at the unit's start.

**Known answers (each refuses):** the hook at the identity core reproduces the model (S2's G0); every
head's read-back E2 under t is 1 (to 1e-9) and its imaginary parts are kept; one control's two norms
equal the arm's (1e-6).

**Budget and exit (proposed, D5):** 1 unit + close-out, GPU (≈ 43 configurations × 5 steps × 23 inputs
on 410m: under an hour on the 3080, after S4′ U2's queue frees it). Exit: every cell labelled or refused
by a known answer.

| D | options | recommendation |
|---|---|---|
| D1 the edit | (a) t, the residual-metric Schur flip of every head (above); (b) a whole-head swap across arms on 70m (F's OV into A0 at 1000, A0′'s beside as the order-only control): measured 1.5–1.7 ‖K‖ against 0.24–0.48, so it replaces the operator, not the sign; (c) a transplant across time on 410m (each head's step-128 OV at 1000–4000; S2 ran this at 512–143000 as the one OV-only edit with a known destination: it halved V at 512 and 1000, left 29–61 violations, and raised V at 2000) | **(a)**: the only one that keeps every \|λ\| and Im λ and flips only Re λ < 0 (it can still move eigenvectors: on [[−1, 1], [0, 2]] the eigenvalue 2's eigenvector moves from (1, 3) to (1, 1); CodeRabbit on #479 round 2); (c) is S2's, already read. **D1's form** (finding 2 above): (a-eig) the basis-free spectral flip; (a-lhp) the Schur flip with Re λ < 0 blocks first (its edited span is then the repulsive invariant subspace, but the order inside that block stays arbitrary); (a-both) one as the arm, the other beside. **Recommend (a-eig)**: the only form whose edit is a function of K alone |
| D2 which heads | (a) all 384; (b) the four 7d induction members only, against 4 random other heads (40 draws); (c) both | **(c)**: (a) asks about the population, (b) about the members the question names |
| D3 readings | (a) S2's rules as above; (b) a placed lean first ("G survives the flip at ≥ 3 of 4 steps"), registered tier 1 | **(a)**: no prior to place a lean on; the scan found no flip experiment |
| D4 the model | (a) 410m seed 0 (the turn is complete, S2's harness built for it); (b) also 160m seed 0 (near-complete, reverses late, U2) | **(a)**, (b) as a later unit if (a) reads something |
| D5 budget | (a) 1 unit + close-out; (b) 2 units (D2 (c) split) | **(a)** |

**Not established by design:** that the turn *caused* copying (the flip undoes a state, not its history);
anything on 70m (the turn is shallow there); a minimal edit (the flip changes every repulsive block, not
the least needed).

**Worth challenging:** the flip overshoots to E2 = 1 rather than back to the init's ½. A "half flip"
(flip until E2 = ½, by energy) would sit at the init's level but needs an ordering rule for which blocks;
I chose the full flip because it is unique.

## U3: frozen (2026-12-15 14:36, before any forward pass)

**Taken by the user in the session** (Blocked 233, asked and answered 2026-12-15 14:30): D1 (a-eig), D2 (c),
D3 (a), D4 (a), D5 (a). The details below were open in the proposal and are fixed here, before any output.
Code: `trackC_writeup/c10_u3_run.py` (the arm itself stays `c10_u3.arm_t_eig`). Tier 1, unregistered.

| item | fixed as |
|---|---|
| model, steps | `pythia-410m` seed 0; **scored** 1000, 2000, 4000, 143000; **beside** 512 (half turned) |
| arm t | `c10_u3.arm_t_eig` in S2's frame: T = Uᵀ K U on col(B), every Re λ < 0 → −Re λ, Im λ kept, K′ = K + U (T′ − T) Uᵀ; the controls' span is col(B) on both sides (`s2.arm_span(·, "b")`), since the edit lies there |
| (a) all heads | configs: base; t (all 384); g_t (S2's gain arm: K := (‖K′‖/‖K‖) K); 40 doubly matched controls (`s2.control_core`, seeds `seed_for("c10u3-ctl", step, draw, l, h)`, draws 0–39); draw 40, S2's G1 check |
| (b) the members | M = the four substantial 7d members by single-ablation ΔNLL, `L5H2`, `L7H8`, `L12H5`, `L8H6` (`s2.G2_MEMBERS[:4]`). Configs: t_M (t on M only, every other head base); g_M (gain on M only); 40 draws of **4 other heads**, each member replaced by a head of its own layer that is not one of 7d's 10 catalogue heads (`s2.G2_MEMBERS`), without replacement within a draw (S2's G2 convention), seeds `seed_for("c10u3-rnd", draw)`, the same draws at every step, t applied to those 4 only |
| readouts | S2's, unchanged: V (summed violations, v1's 7 prompts), G (repeat gain, 16 sequences), D (centred displacement), v1 NLL. **Beside** (no reading): the four members' +1 induction score on the probe's second half (mean attention from position i to i − 95, i ≥ 96) in base, t and t_M; each draw's summed edit size against M's |
| labels | S2's `cell` and labeller: lower / higher than every control, else as its controls; read only beyond its gain arm (S2's R1/R2 "as its gain" rule); D beside (S2's "moved further / less") |
| readings | per scored step, (a) and (b) each: **G** by S2's R2 (`r2_read`: survives at G ≥ 0.5 G_base and not read lower; lost when read lower and below half; else weakened); **V** by S2's R1 label (`r1_read`), **description only**: no direction is predicted for V |
| G1 (S2's) | draw 40 labelled against draws 0–39 for V and G at the 4 scored steps; passes if at most 2 of the 8 cells are labelled; a failure refuses (a)'s readings (S2's fallback, a re-gate with 100 controls, is a new unit) |
| known answers (each refuses, per step, before the arms) | (i) the hook at the base core reproduces the unhooked model: logits and hidden states within 1e-4 relative (S2's G0 wiring, `WIRING_TOL`); (ii) the base V equals S2's panel (56, 56, 61, 57, 70 at 512, 1000, 2000, 4000, 143000); (iii) every head's read-back E2 under t is 1 to 1e-9, its \|Im λ\| kept to 1e-8, T′ real to 1e-8; (iv) every control's ‖C − K‖ and ‖C‖ equal the arm's to 1e-6 ‖K‖; (v) on 20 heads, the core as the hook holds it (float32) maps to Q K′ Qᵀ within 1e-6 ‖K‖ (S2's `READBACK_TOL`) |
| exit | every cell labelled, or refused by a known answer or G1. 1 unit + close-out (D5 (a)) |

**Not established by design** (as in the proposal): that the turn caused copying; anything on 70m; a minimal edit.
The (b) null asks whether the members' flip matters more than flipping four ordinary heads of the same layers;
its draws' edits are not size-matched (each draw's summed size is recorded beside), so a "lower" there is about
these heads *and* their edit sizes together.

## X5b: U3 at 143000, beside (the user's, 2026-12-15 15:45, Blocked 238 "follow your recommendation": (c) with (b) beside)

**Fixed 2026-12-15 16:00, before any pass at 143000 beyond U3's refused wiring check.** Post hoc and beside: it
cannot change U3's frozen outcome (143000 stays refused there) and nothing here is scored. U3 refused 143000 because
the hook at the base core reproduced the float32 model only to 5.15e-4 (tolerance 1e-4). Two readings of that gap:
the hook is wired wrong at 143000, or it is float32 rounding in the reconstruction Q K Qᵀ, which is larger once the
weights are trained. X5b separates them first, then runs U3's arms only if the wiring is exact.

| | rule (placed) |
|---|---|
| W1, the wiring in float64 | load step 143000 in float64; the hook at the base core against the unhooked float64 model, every v1 feed and the probe, logits and hidden states: worst relative error **≤ 1e-9** → the hook is wired right and the float32 gap is rounding. Above it → X5b stops: the hook is wrong at 143000, and S2's 143000 cells are wrong too (not only unmeasured) |
| W2, the gap's scale (beside) | the float32 model against the float64 model, unhooked (the model's own rounding at 143000), and the float32 hook against the float64 model; both written, neither gates |
| W3, the gap on the readouts (beside) | float32, base core: V and G through the hook against the unhooked model; written beside the arms' effects |
| the arms | only if W1 passes: U3's 86 configurations at 143000 in float32, as at the other steps (U3's known answers (ii), (iii), (iv), (v) each still refuse; (i) is replaced by W1); read by S2's R2 on G and R1 on V against the same 40 controls / 40 draws, every cell written "beside, post hoc" |
| what it can say | whether U3's two readings ((a) the all-heads flip breaks the model; (b) the members' flip costs a small, specific share of G) also hold in the trained model. If W3's G gap is not small against (b)'s effect (under ¼ of it, placed), (b) at 143000 is written as "not resolvable at float32" |
| cost | W1–W3: minutes (float64 on the GPU, 8 feeds; **W1–W2 moved to the CPU 12-15 18:10**: the float64 pass with attentions ran out of the 3080's memory at 17:59, before any output; float64 on either device, so W1's 1e-9 test is unchanged); the arms: ≈ 2 GPU-min; after (s3m) frees the GPU |
| output | `data/trackC/c10/2026-12-15-x5b/` (U3's own directory is untouched) |

## U4 (proposed 2026-12-15 15:56; frozen 16:05 by the user, Blocked 239: D1 (b) single layers, D2–D5 (a); "U4: frozen" below): which sign copying uses, at matched damage

**The question.** U3's all-heads flip lost copying but also broke the model (v1 NLL +4.2–6.1 nats), so it could not
say what the turn does for copying. U4 asks it at matched damage, layer band by layer band: **does removing the heads'
repulsive (negative-real) eigenvalues cost copying (G) or the energy break (V) more than a random edit of the same
heads that costs the same loss?** And, beside it, the mirror: **does removing their attractive (positive-real)
eigenvalues do so?** The copying literature (`lit-C10.md` "U4") predicts the mirror costs copying more.

**Exit condition:** every (band, arm, step) cell read or refused, after the calibration gate passes. **Budget:** one
unit plus close-out, ≈ 2 GPU-h; at the budget it closes at what it has (CLAUDE.md "Phases").

| | proposed (D1–D5 are yours; the recommendation is marked) |
|---|---|
| model, hook, readouts | `pythia-410m` seed 0; S2's hook, frames, V, G, D and v1 NLL, as in U3 |
| D1, the partition | **(a) 6 bands of 4 layers (0–3, …, 20–23), all 16 heads of a band (recommended)**; (b) single layers (24, ≈ 4× the cost); (c) every head at half strength (Re λ → ½ Re λ for Re λ < 0; global, so it localizes nothing) |
| D2, the arms | **(a) flip (U3's arm t restricted to the band) and mirror (each Re λ > 0 → −Re λ, Im kept, same heads) (recommended)**; (b) flip only |
| D3, the controls | **(a) per arm and band, 20 random edits of the same heads (S2's `control_core` direction), each scaled by bisection until its v1 NLL rise is within ±10 % of the arm's (≤ 8 evaluations; a draw that does not match is dropped and counted; < 15 matched refuses the cell) (recommended)**; (b) 40 draws (≈ 2× the cost) |
| D4, the steps | **(a) 1000 and 4000 (U3's "lost" steps), plus 143000 if X5b's W1 passes (recommended)**; (b) 1000 only |
| D5, the budget | **(a) 1 unit + close-out (recommended)**; (b) 2 units, the second for single layers in the band(s) that read |
| the reading (description, as U3's D3) | per (band, arm, step): G by S2's R2 against its damage-matched controls, V by S2's R1; "**specific**" is written only when G reads "lost" or "weakened" *and* below all matched controls. Beside: the specific excess (G_arm − median G_ctl) / G_base, D against the controls' D, and the arm's NLL rise |
| calibration gate (before any band is read; CLAUDE.md) | at 1000: **planted null**: one matched control read as the arm against the other 19, for 20 rotations, must read "as its controls" in ≥ 18; **planted effect**: the four 7d members' OV set to zero (a known copying edit) against its own damage-matched controls must read G "lower than all". Either failing stops U4 before any band |
| known answers, at every step (`LESSONS.md` 2) | U3's (i) wiring (at 143000, X5b's W1 in its place), (ii) base V equals the panel, (iii) the flip's and the mirror's read-back (E2 after = 1 for the flip; the mirror's positive-real mass after = 0; Im kept within 1e-8), (v) hook read-back; heads outside the band keep their base core exactly; every kept control's NLL rise within ±10 % of its arm's |
| cost | per step ≈ 6 bands × 2 arms × (1 + 20 × ≤ 8) configurations ≈ 1 900 at ≈ 1.2 s ≈ 40 min worst case (bisection usually ≤ 5: ≈ 25 min); 2–3 steps plus the gate ≈ 1.5–2 GPU-h |
| output | `data/trackC/c10/<date>-u4/` |

**What it can say, and what it cannot.** If the flip in some band is "specific" for G and the mirror is not, copying
uses the repulsive part there, beyond damage; the reverse says it uses the attractive part (the literature's
expectation); both or neither are written as such. It cannot say the turn *caused* copying (an edit of a trained
state, not its history), and a band reading is about the 16 heads of 4 layers together, not one head.
*Note 2026-12-17, after output (CodeRabbit on #486): the flip and the mirror are each read against their own
controls (different control draws, and below the floor size- rather than damage-matched). "Uses the repulsive part"
is this design's reading of the pattern, not a direct sign comparison, which no unit ran; results quote the pattern.*

**Worth challenging.** Matching on v1 NLL uses the same prompts V is read on (G is on the probe, so G is not affected).
Bands of 4 layers are a placed granularity. The mirror is not size-matched to the flip; each is compared only with
its own damage-matched controls, never with the other directly.

## U4: frozen (2026-12-15 16:05, the user's D1 (b), D2–D5 (a); details fixed and pushed at `7ed9532f`, before any U4 pass)

| | frozen |
|---|---|
| cells | per step, per layer L ∈ 0–23, per arm: **t** (every head of L, U3's `arm_t_eig`) and **m** (the mirror, `c10_u4.arm_m_eig`: Re λ > 0 → −Re λ, Im kept); 48 cells a step. A layer whose arm edits no head is written "empty" |
| steps | 1000, 4000; 143000 only if X5b's W1 passes (otherwise written "skipped"); 512 is not run |
| controls | per cell, 20 draws (seed `c10u4-<arm>`, step, draw, l, h): per head a Gaussian direction in the arm's span (col(B) both sides), orthogonal to K's projection there, of norm ‖K′ − K‖ (`ctl_dir`), scaled by one factor c for the whole layer. c is found by `match_scale`: from c = 1, doubling until the rise brackets the arm's, then geometric bisection, ≤ 8 v1-NLL evaluations, matched when within ±10 % of the arm's NLL rise; an unmatched draw is dropped and counted; < 15 matched refuses the cell |
| damage floor | an arm whose v1 NLL rise is below **0.005 nats** (or negative) is not damage-matched: its controls are run at c = 1 (edit-size-matched) and the cell is written "size-matched" |
| reading (description) | per cell: G by S2's R2, V by S2's R1, against the matched controls (no gain arm); **specific** = G below every matched control (raw "lower"); beside: (G_arm − median G_ctl) / G_base, the arm's NLL rise, D |
| calibration gate, 1000, before any cell | planted effect: the four 7d members' cores set to zero (`members_zero`), against 20 controls drawn in each member's whole frame and damage-matched the same way: G must read "lower" than all; ≥ 15 matched; planted null (**corrected at `a34bb777`, before any U4 output**): 5 further damage-matched draws with their own seeds (`c10u4-gate-null`), each read against the 20, must read G "as its controls" in ≥ 4 (an unmatched null draw does not count). Either failing stops U4 before any cell (`c10_u4 run` refuses without a passed gate). *The first null rule (each control against the other 19, ≥ 18 of 20) could not fail: the smallest and largest of 20 are always extreme, so it always gives exactly 18. A CPU smoke test with 2 controls showed it; nothing of U4 had run on the GPU.* |
| known answers, every step | (i) U3's wiring (at 143000, X5b's W1 in its place); (ii) base V equals the panel; (iii) per head, E2 after = 1 (t) or 0 (m) within 1e-9, \|Im λ\| kept and the real-part residue within 1e-8 (a failing layer is refused, the others run); (v) every arm's hook read-back within S2's 1e-6 of ‖K‖; heads outside the edited layer keep their base core exactly (`layer_cores`) |
| budget | one unit and close-out (D5 (a)); ≈ 45–70 GPU-min a step, ≈ 2.5–3.5 GPU-h in all; queued after (s3m) and X5b |
| code | `trackC_writeup/c10_u4.py` (`gate`, `run`, `read`), tests `tests/test_c10_u4.py`; output `data/trackC/c10/2026-12-15-u4/` |

**Worth challenging (frozen details).** The damage floor (0.005 nats) and the ±10 % match are placed. One scale c for
the whole layer matches the layer's total damage, not each head's. The controls' span for the gate (each member's
whole frame) differs from the arms' (col(B)), because zeroing has no span of its own.

## No `tools.design_preflight` report (stated 2026-12-17, after output)

None was produced and the omission was not argued before the freeze, as `CLAUDE.md` requires (CodeRabbit on #486). What stood in its place, before any output: U3's and U4's calibration gates (a planted effect and null draws through S2's rules at the real steps). This note is written after the output and is not pre-freeze evidence; the lapse is `LESSONS.md` 6, 2026-12-17.

## U2r: the two residuals of Blocked 231, (b) and (e) (the user's 2026-12-20 05:07 pick of spare time; description, post hoc)

**Written 2026-12-20, before any U2r number was computed.** The user picked "C10 residuals 231 (b)/(e)" for spare time,
described as post hoc description. Tier 1, nothing registered, no label moves U1's or U2's. Input: U1's stored E2
records only (code `893b86238b7f`, read-only); CPU seconds. Reader `trackC_writeup/c10_u2r.py`, record
`data/trackC/c10/2026-12-20-u2r/read.json`. Bootstrap: 5000 draws over heads, `np.random.default_rng([20261220, part,
run index])`. **Budget: 1 unit. Exit:** both parts written, or a known answer refuses.

**(b) L3 under a paired readability rule** (#478 review finding 3). A run's date s\* (U1's: the first minimum of the
median) is **readable (paired)** iff the paired head-bootstrap 95 % interval of median_h(E2_h(s\*) − E2_h(0)) lies
wholly below 0 (heads resampled once for both steps). L3's (i) and (ii) are then read exactly as U1's `leans` with
this rule in place of U1's. **Calibration, fixed now:** because s\* is the minimum over the grid, the paired interval at
s\* is selected; on 1000 planted nulls per grid (each head a persistent offset N(0.5, 0.05) plus independent step
noise whose SD is the run family's median within-head SD over steps 0–64; no dip), the share read "readable (paired)"
is reported. If that share exceeds 0.05 on a grid, the paired rule is **not usable on that grid** and its L3 cells are
"unread (rule fails its null)".

**(e) F½'s dip at 384.** On F½ (`Fh`, D grid): the median E2 at 352 and 384 with the paired interval of the change
from step 0; the per-layer medians at 384 against step 0; A0's at 384 and 1000 on the same heads' layers; the paired
F½ − A0 median Δ at 384 (U2's (d) said "not separated"). Description; no rule.

**Not established by design:** a post hoc rule after U1's read; one planted-null family; (e) is one run.
