# X19d — the training counterfactual: train with the heads kept non-repulsive (design, 2026-12-21; 70m pilot frozen 12-23)

**The 70m pilot is frozen ("The 70m pilot, frozen" below; read 12-24). The 160m run is frozen ("The 160m run, frozen" below, 12-24); the sections before it are the draft it came from.** Written by Claude on the user's 12-20 20:35 queue ("X19d (design drafted
only, as a ROADMAP §8 candidate)"). The delegation in STATE excludes X19d from Claude's freezes. Opening it, its
budget and every D below are the user's. The ROADMAP row is §8 C11 (candidate). The row it comes from is
`docs/EXTENDED_STATE.md` X19d: "160m … trained with OV kept non-repulsive …; what the optimizer builds instead …, whether
induction forms, the loss cost".

**Before it can freeze** (CLAUDE.md "Literature scans", "Calibration gate"): a scan (a new lit-X19d file, not written yet: spectral or
PSD constraints on attention's value/output maps during training, Lipschitz and "symmetric V" attention, Geshkovski et
al.'s V = ±I, attention-sink and centring substitutes), and a `tools.design_preflight` report, or the argued omission
that this draft gives below.

## The question

X19 asked why the OV turn happens. The rows read so far describe the turn (C10, X19a–X19a⁗), remove it (U3, U4) or
replace it by hand (X19c, refused at its gate). None of them can say what the turn is **for**, because the model that
was trained with it is the only one there is. X19d trains a model that **cannot** turn. It then reads three things:
what the loss costs, whether induction still forms and when, and what the network builds in the turn's place.

| hypothesis (`EXTENDED_STATE` §6) | predicts, in the constrained arm Π against A0 |
|---|---|
| **H1, subtracting the context** (the turn is the cheapest way to write "token minus context" while attention is diffuse) | a loss cost while attention is diffuse (to ≈ 2000), shrinking as copying takes over; **a substitute**: the MLPs or LayerNorm write against the context mean (the C5 M1ae write grows; the same-id cosine still parts) |
| **H2, the optimizer's route** (Adam, the ramp and weight decay make the turn wherever the loss allows it) | little or no loss cost; no substitute beyond A0's own; the turn's energy goes elsewhere in the heads (the skew part, or Re λ ≈ 0) |
| **H3, differentiation** (interchangeable heads pass through repulsion while they take roles) | the heads' roles (previous-token, induction) form **later** in Π; the loss gap sits at the formation steps, not across the window |

The three are not exclusive. The design reads all three outcomes, and a pattern can be H1 with H3.

## The constraint (`tools/math_checks/x19d_psd_projection.py`)

Each head's core is C = V_h O_h (C9 U2's `head_cores`, raw weights, dh × dh). C9's E2, the producer C10 reads, is the
energy share of eigenvalues with Re λ > 0.

- **Π, a projection after every optimizer step.** Split sym(C) = P − N into PSD parts with PN = 0. Set O_h ← O_h +
  pinv(V_h) N. Then V_h O_h = C + N, whose symmetric part P is PSD. The check proves three things: a PSD symmetric part
  gives Re λ ≥ 0 for every eigenvalue, so no repulsive energy; C + N is the Frobenius-nearest core with a PSD symmetric
  part, with the skew part unchanged; and pinv(V_h) N is the minimum-norm change of O_h. Adam's moments are left as
  they are, as in ordinary projected gradient descent.
- **It is stricter than "no repulsive eigenvalue".** A core can have every Re λ > 0 while its symmetric part is
  indefinite (the check's 2 × 2 counterexample). A spectral projection (clip Re λ on the eigenvectors) would be the
  exact constraint. It is ill-conditioned on non-normal cores, though, and X19a″ found η ≈ 0.97 at init. D1 names both.
- **The constraint depends on the head's internal basis** (`/challenge-pr` on #493, round 3, finding 3). V_h → G V_h,
  O_h → O_h G⁻¹ leaves the head's map O_h V_h unchanged and turns C into G C G⁻¹: the eigenvalues (and so E2) stay, but
  "sym(C) PSD" can flip (the reviewer's G on the check's 2 × 2 moves min eig sym from −0.45 to +0.21). So Π in the stored
  basis also constrains the parametrisation. The residual-stream version, sym(O_h V_h) ⪰ 0, is basis-free but much
  stronger: on a rank-dh map it forces O_h's columns onto V_h's rows, so it forbids far more than repulsion (with
  O = e₁, V = e₂ᵀ, sym has eigenvalues ±½). **The similarity-invariant options are spectral:** D1 (b), the projection
  of Re λ, or **D1 (e), a penalty on E2's own repulsive energy**, Σ_h Σ_{Re λ<0} |λ|² / Σ |λ|², differentiable away from
  repeated eigenvalues.
- **The init confound.** On a Pythia-like random init (dh 64, d 768, sd 0.02), projecting removes a median 0.25 of
  each core's energy (check 4), so Π cannot start from Pythia's own init. Π's step 0 is A0's step 0 projected once, and
  the static projection (K2 below) measures what that alone costs.

## The arms (160m unless D2 says otherwise; C4's harness, `c4_train.py`, extended to 160m's config)

| arm | what | to step |
|---|---|---|
| **A0** | Pythia's own recipe from seed 0's released init on Pythia's data order (C4's A0, at 160m) | the horizon (D4) |
| **Π** | A0 with every head projected after every step, and once at step 0 | the horizon |
| Π₁₂₈ (D1 (c)) | A0 to 128, then Π: the turn's onset on released 160m is 256–512 (m 0.43 → 0.23), so 128 starts before the turn, from the trained state | the horizon |
| Pen (D1 (d)) | A0 plus λ Σ_h ‖N_h‖²_F in the loss (soft; λ placed at freeze from a 16-step sweep on the loss scale) | the horizon |

The checkpoints are saved on Pythia's grid, plus 1250, 1500, 3000 and 3500 as C4's A0 did.

## Readouts (the family is fixed at freeze; leans are not readings)

| # | readout | producer | its own noise bar |
|---|---|---|---|
| R0 | manipulation check: every head's E2 = 1 − (energy at Re λ = 0) at every saved step of Π; A0's E2 median against released 160m seed 0's (d 0.476) | `c10_u1` | — |
| **R1 (primary)** | **the cost**: held-out loss Π − A0 at the horizon, and its curve over the grid | `c4_train h4` | the released 160m seeds 0–9 at that step (seed spread, no training) and A0 against released seed 0 (harness gap) |
| R2 | **induction**: A3's E3 (`L·H` induction at +1, top heads), dated by A3's half-point on each arm's grid | `a3.rows_e3_e4` on the arm's checkpoints | A3's bootstrap σ |
| R3 | **the substitute**: (a) the MLPs' write along the context mean (C5 M1ae's producer); (b) the same-id cosine (C5 M1u, raw and centred); (c) effective rank (E5); (d) the energy break (E1) | as named | released seeds (a–d) |
| R4 | where the heads' energy went: the skew share of the core, and the energy at Re λ ≈ 0 | `x19p_nn` | — |

**Readings (to fix at freeze; the draft's proposal):** R1 "costs" if Π − A0 exceeds the larger of the seeds' spread and
the harness gap at the horizon. R2 "later" if Π's E3 date is a grid step or more after A0's, and "absent" if E3 never
passes A3's floor by the horizon. R3 is description, each row against the seed spread. The H1/H2/H3 mapping above is
the interpretation, not a rule.

## Known answers and calibration (each refuses)

- **K1, the harness at 160m:** H1 (step 0 bit-equal to the released init), H3 (the bias increments' sign agreement at 2
  and 4, ≥ 0.95) and H4 (A0's held-out loss at 1000 within 2 % of the released run), as C4 at 70m.
- **K2, the static projection (the positive control; no training):** project released 160m seed 0 at 128, 512, 1000
  and 2000 once and read R1–R3. This is what removing the turn costs **without** the network adapting. Π's recovered
  share, (L_static − L_Π) / (L_static − L_A0), is read against it.
- **K3, the projection's known answer:** after each projection, every head's min eig(sym C) ≥ −1e-6·‖C‖ and
  ‖V_h ΔO_h − N_h‖ ≤ 1e-5·‖N_h‖ (float64 on the GPU). The run refuses a step that fails.
- **K4, the planted null for R1–R3:** released seed 0 against seeds 1–9 at every step. Two runs of one recipe differ by
  this much, so no Π − A0 difference inside it is read.
- **The pilot (D2 (b)):** Π on 70m to 1000 against C4's A0 (on disk to 4000, the same harness, H1–H4 passed). It tests
  K3 and a stable run before any 160m GPU-day. 70m's turn is shallow (d 0.098 on A0, 0.14 released), so the pilot's
  R1–R3 are not the answer.

**Preflight (argued now; the report is due at freeze).** R1's statistic is a difference of two runs. Its null (K4) is
the released seeds, and K2 is the positive control. The preflight tool's synthetic population has no training run to
stand in for, so the omission will likely be argued again at freeze.

## Decisions (the user's; recommendations first)

| D | choice | recommend |
|---|---|---|
| D1 the constraint | (a) Π from step 0 (basis-dependent); (b) the spectral projection (invariant, ill-conditioned); (c) Π₁₂₈, from A0's 128; (d) the penalty Pen on N (basis-dependent); (e) a penalty on E2's repulsive energy (invariant) | **(e), with (a) as the 70m pilot's comparator** (revised after round 3's finding 3: the first draft recommended (a) and (c), before the basis dependence was found) |
| D2 model | (a) 160m only; (b) a 70m pilot (one Π arm to 1000, ≈ 8 h) first, then 160m | **(b)** |
| D3 control | (a) an A0 arm at 160m to the horizon; (b) only A0 to 256 for K1, with the released seed 0 as the control beyond | **(a)**: precision (bf16 against Pythia's fp16) and the harness gap are only measured on a run of our own |
| D4 horizon | (a) 2000 (past the floor, 1000–2000 on 160m); (b) 4000 (the recovery starts, m 0.125) | **(a)**, extended to (b) only if R2 reads "absent" at 2000 |
| D5 registration | (a) tier 1, description; (b) register R1's reading after K1–K4 and the pilot, before Π passes step 256 | **(a)**; (b) is open to the user if R1 is to be cited |

## Cost and data

Throughput is unmeasured at 160m. C4 measured 70m at 28 s an update (micro-batch 2). 160m is ≈ 2.3× 70m's parameters
and ≈ 3× its attention FLOPs, so the estimate is ≈ 65–85 s an update (the round-3 review estimates 75–85), ≈ 19–24 h to 1000 and ≈ 38–47 h to
2000 per arm.
`c4_train theta` measures it first. Under the recommendations: the pilot ≈ 8 h, A0 + Π + Π₁₂₈ to 2000 ≈ 4–5 GPU-days,
and K2 is forward passes only (≈ 1 h). **Storage:** ≈ 650 MB a float32 checkpoint, ≈ 25 checkpoints and a resume file
an arm, so ≈ 20 GB an arm and ≈ 60 GB in all. HDD_1TB is 98 % full and Mets_hdd_storage is at 82 %, over the ≈ 80 %
target. **WDS_500 (215 GB free) is the place**, unless the user frees one of the others.

## Exit and budget (proposed)

Exit: R0–R4 read on A0 and Π at the horizon, with K1–K4 passing, one table and a page. Budget: **5 units + close-out**
(U0: the scan, the preflight, the harness at 160m, theta, K2; U1: the pilot; U2–U3: the 160m arms; U4: the read), and
≈ 5 GPU-days. At the budget it closes at what it knows.

## Lean (placed by Claude at drafting, before any output)

| | P |
|---|---|
| Π trains stably to 2000 (K3 holds, no divergence) | 0.80 |
| R1 "costs" at 2000 | 0.65 |
| Π's recovered share against K2 ≥ 0.5 | 0.60 |
| induction forms by 2000 in Π | 0.70; later than A0: 0.55 |
| a visible substitute in R3 (a) | 0.40 |
| the energy break (E1) still at A0's step | 0.60 (C5 M1ae: the MLPs write the raw break) |

## The 70m pilot, frozen 2026-12-23 (before any training output)

**The user's choices (12-23):** open X19d; run the 70m pilot; D1 "penalty + projection" ((e) with (a) as
comparator). Kept as recommended: D2 (b), D3 (a), D4 (a) (2000 at 160m), D5 (a) (tier 1, no registry). D3 to D5 bear
on 160m, which is not frozen. Scan: `lit-X19d.md`. Producer: `x19d_train.py`.

| arm | what | to step |
|---|---|---|
| control | C4's **A0** on disk (same init, rows, optimizer, precision, `n_micro`, compile) | 1000 of its 4000 |
| **Pi** | A0, with every head projected after every update and once at step 0 | 1000 |
| **Pen** | A0 with λ Σ_h (repulsive share of head h, Re λ < 0) added to the loss; the sum of loss and penalty gradients is clipped at 1.0 | 1000 |

- **Gate (`check`):** 8 unconstrained updates reproduce A0's logged losses within 1e-3 relative, else nothing runs.
- **λ (`sweep`):** from A0's resume state (step 4000), 16 updates on rows 0–15 at each λ ∈ {0, 0.003, 0.03, 0.3, 3}.
  Among λ whose loss (mean of the last 4) stays within 5 % of λ = 0's, **the smallest that at least halves the median
  repulsive share**; if none does, the largest within the bound, recorded as not met. The run order is Pi, sweep, Pen.

**What the pilot reads** (it decides whether 160m runs, not what the turn is for):

| # | reading | passes if |
|---|---|---|
| P1 | manipulation | Pi: K3 holds at every update (share 0 by construction). Pen: median share ≤ half of A0's at each saved step from 128 on |
| P2 | stability | no divergence (`c4_train.diverged`) or non-finite loss in either arm |
| P3 | cost in GPU time | measured, for the 160m budget |
| P4 | **still learning** (added 12-23 16:10, below) | each arm's loss at 1000 is below A0's at 500; Pen's is at most 5 % above Pi's |

**P4, added after the freeze and before any Pen or sweep output** (`/challenge-pr` on #494 at `4d00c8f`, findings
1–2): P1–P3 all pass for an arm that stops learning. Losses are means over updates 985–1000 (A0: 4.93 at 500, 3.68 at
1000; both bars placed, not calibrated). It was written with Pi's first 49 losses seen (they match A0's: 9.567 against
9.567). An arm that fails P4 has no reading taken as the constraint's effect, and 160m does not follow without the
user's call. The same review: λ‖∇penalty‖ is ≈ 0.5–0.9 at λ = 0.03 and 5–9 at λ = 0.3, against A0's loss gradient of
0.5–2.8, so from λ ≈ 0.3 the O and V weights follow the penalty. **Read `sweep.json` (`lam`, `met`) before Pen's
result.** Before 160m: Pi and Pen have no sham (a same-size constraint that does not target the repulsive sign), and
forbidding repulsion from step 0 removes far more than the turn (median share 0.49 at init, 0.60 at 1000), so a loss
cost cannot yet be attributed to the sign.

Beside, as description only: each arm's training loss against A0's on the same rows (paired), and R1–R4 at the saved
steps. 70m's turn is shallow (d 0.098), so none of these is read as X19d's answer.

**Preflight omitted, argued:** the pilot has no count rule and `tools.design_preflight`'s synthetic population has no
training run to stand in for; its known answers are the gate, K3 and `tests/test_x19d_train.py`.

**Known limits:** λ is calibrated at step 4000 and applied from step 0; the penalty changes the global-norm clip's
factor (logged: `pen_grad_norm`, `grad_norm`); Pi's constraint depends on the head's basis (above); one seed, one order.

**Lean (placed by Claude, before any output):** Pi stable to 1000, 0.85; Pen meets P1, 0.60; Pi's training loss above
A0's at 1000, 0.65. **Data:** `data/trackC/x19d/` (WDS_500), ≈ 10 GB an arm; ≈ 7.3 h an arm at 26 s an update.

## A sham arm for 160m (draft by Claude, 2026-12-24; **taken by the user the same day**, frozen below)

Why: forbidding repulsion from step 0 removes about half of each core, so a loss cost in Pi cannot be attributed to the
**sign** without an arm under a constraint of the same size that does not target it.

**Pi_R.** As Pi, after every update and once at step 0, but on a rotated core: C' = Rᵀ proj(R C), R one fixed random
dh × dh **rotation** per head (det +1, asserted; drawn once, recorded by seed. `/challenge-pr` on #494: numpy's QR gives
det −1 at even size, which would force det C ≤ 0 and rule out a wholly repulsive full-rank core). `tools/math_checks/x19d_rotated_sham.py` shows: C' is
the nearest core with sym(R C) ⪰ 0; some cores whose eigenvalues all have negative real part satisfy it (a negative
*real* eigenvalue still needs directions R turns by ≥ 90°, so it is not sign-blind in every respect); on a Gaussian init it removes the same
share as Pi in distribution. It is the same code as Pi with V_h read as R V_h.

| reading (proposed) | what it would mean |
|---|---|
| Pi costs more than Pi_R by more than the seed spread and the harness gap | the cost is in forbidding the **sign** |
| Pi_R costs as much as Pi | the cost is a constraint of that size, whatever it forbids |
| Pi_R costs more than Pi | the rotated cone is the harder one: the sham is not neutral, no reading |

**Not matched:** the two are equal in size at the init only. The per-update removed share is logged by both
(`removed_med`), and a gap between them over training limits the comparison; a head can rotate V_h's basis to absorb R
(both constraints are basis-dependent). Cost: one more 160m arm, ≈ 40 h to 2000. The alternative shams (random noise of
Pi's per-update size; the mirror constraint that forbids attraction) are weaker: noise is not a constraint the
optimizer pushes against, and the mirror removes the sign the trained model uses to copy.

## The 160m run, frozen 2026-12-24 (before any 160m training or control output)

**The user's choice (12-24):** "Launch with sham arm"; frozen by Claude, delegated the same day ("Yes, freeze and
run"; `state_log.md` "Decided 2026-12-24 17:35"). Producer `x19d160.py`. Scan: `lit-X19d.md`. Tier 1; nothing
registered. This section replaces the draft's arms, readouts and decisions above where they differ.

| arm | what | to step |
|---|---|---|
| **A0** | Pythia's recipe from seed 0's released step 0 on Pythia's data order (C4's harness at 160m's rate: 6 × 10⁻⁴, floor 6 × 10⁻⁵; micro-batch 2; bf16) | 2000 |
| **Pi** | A0, every head projected to a PSD symmetric part after each update and at step 0 | 2000 |
| **PiR** | A0, the same projection on C' = Rᵀ proj(R C), R one drawn rotation (det +1) per head | 2000 |

Run in that order, each arm resumable. Pen and Π₁₂₈ are not run (the option taken names three arms).

**Known answers (each refuses).** H1: the saved step 0 is bit-equal to the released one. H3: the zero-initialised
biases' increments agree in sign with the released run's at steps 2 and 4 (≥ 0.95). H5: at step 0, the median share the
sham removes is within 10 % of Pi's. K3 after every projection. H4, at read time: A0's held-out loss at 1000 within 2 %
of released seed 0's, else R1 is refused.

**Gate (before any arm trains).** Planted effect: the static projection of released seed 0 at step 2000 must read as a
cost by R1's bar. Planted null fails if the loader that reads an arm's state disagrees with the controls' loader on the
same released state by more than 10⁻⁴ relative. **No statistical planted null exists for this bar:** it is the released
seeds' range, so any difference among them is inside it by construction; how often a run on this harness strays past it
with no constraint is not measured (A0's own distance from released seed 0 widens the bar).

**R1 (primary).** Held-out loss on C4's 64 rows at step 2000. D = L_Pi − L_A0, D_R = L_PiR − L_A0, bar B = the larger of
the range of released seeds 0–9 at 2000 and |L_A0 − L_released seed 0|.

| in this order | label |
|---|---|
| D_R − D > B | sham harder: no reading |
| D ≤ B | no cost larger than the bar (amended below) |
| D − D_R > B | costs, and more than the rotated constraint (amended below) |
| D_R > B | costs, as a constraint of that size does |
| otherwise | costs, not separated from the sham |

**R0 (validity).** If PiR's median repulsive share at 2000 is below half of A0's, the sham removed the sign too, and a
"costs" label attributes nothing.

**R2.** Induction's onset: the first saved step at which `x13f`'s probe (largest head) is ≥ 0.5 and stays; each arm
against A0: same step, later, earlier, or not formed by 2000.

**R3, description, none counted:** the static projections' losses at 128–2000 (what removal costs without adapting), the
removed shares over training, repulsive and skew shares, previous-token and copy gain. The draft's substitute readouts
(MLP write along the context mean, same-id cosine, effective rank, the energy break) are a later unit from the saved
states.

**Exit and budget.** R0–R2 read. A diverged or refused arm is reported as such and the others go on. GPU: measured by
`theta` before the launch.

**Preflight omitted, argued:** `tools.design_preflight`'s synthetic population has no training run to stand in for; the
positive control is the static projection and the null is the loader check above.

**Lean (placed by Claude, before any 160m output).** Pi reaches 2000 without divergence: 0.85; PiR: 0.85. R1 reads "no
cost": 0.3; "the sign's": 0.35; "as a constraint of that size": 0.2; other: 0.15. Induction forms in Pi by 2000: 0.85.

**Not established by this design.** One seed, one data order. The constraint is basis-dependent: a head can turn V's basis.
The sham is matched in size at the init only, and it leaves some but not all sign patterns open (a negative real
eigenvalue needs directions R turns by ≥ 90°).

### Amendment, 12-24 19:15, before any 160m output (`/challenge-pr` on #494, comment 8051782849)

| finding | what changes |
|---|---|
| **The rotated sham does not constrain the repulsive sign** (checked: `C = ±I` on R's invariant planes satisfies `sym(RC) ⪰ 0` with about half its eigenvalues −1). Sign is basis-invariant; a rotated cone is partly absorbed by the head's basis | the label "costs, and the cost is the sign's" becomes **"costs, and more than the rotated constraint"**. It does **not** attribute the cost to the sign. R0 and "as a constraint of that size does" stand. The per-update removed share of `Pi` and `PiR` after step 100 is printed beside (R3): the sizes are matched at step 0 only |
| The bar (released seeds' range) may be far wider than a sign's cost (on 70m's numbers the rule reads no cost) | the rule stands; its label reads **"no cost larger than the bar"**, and D / bar and A0's own gap are printed. A second A0 as the noise term would be about two more GPU-days and is not added |
| The runner did not compare the hashes of `c4_train` and `x19d_train` it recorded | every record and resume state carries both; a start, a resume and the read refuse on a difference |

**Open for the user, before `PiR` starts (it runs third, ≈ 2 days after `A0`):** keep it as is (a congruent constraint
that allows repulsion), replace it with a rank cap (basis-invariant and sign-free, but not matched in severity), or drop
it for a second `A0`. A replacement goes in its own module; `x19d160.py` is not edited once an arm has started.

### Gates, 12-24, before any arm trained (all pass)

Run 19:36–20:05 under code `54ee9d3d21ee`, then again 20:30–20:38 under the fixed code `9a9978d74a10` (the amendment
below) with the same numbers. Current records `data/trackC/x19d/m160/` (a restart of the chain rewrites `check.json`):
`check.json` sha256 `a33cf26ec987`, `controls.json` `f622f6f4017c`, `gate.json` `52ef73663571`; the first run's are in
`m160_v1/`. Three fixes came first, none touching a number an arm will produce: the held-out loss is read two rows at
a time (eight do not fit at 160m), the launch sets PyTorch's expandable segments, and a stale step-0 checkpoint is
refused.

| check | result |
|---|---|
| H1, H3, H5 | step 0 bit-equal; bias signs agree 0.999 / 0.993 at steps 2 / 4; sham removes 0.503 against `Pi`'s 0.504 |
| throughput (`theta`, at code `f7a16af0175c`, before the loss fix) | 63.5 s an update, projection 0.5 s, 7.5 GB peak: ≈ 35 h an arm |
| resume (added by the next amendment) | a restart from step 8 reproduces steps 9 and 10 to 2 × 10⁻⁶; no out-of-memory |
| planted null (loader) | relative difference 0 |
| planted effect | static `Pi` at 2000: D = 0.051 nats against B = 0.035 (the released seeds' range), D / B = 1.43 |

**Read beside before the arms:** B is 70 % of the cost of projecting a released model and not letting it adapt. A cost
a training run has adapted to is likely smaller, so "no cost larger than the bar" is the likelier label than the lean
placed (0.3). Static held-out loss, released / `Pi` / `PiR`: 128: 7.169 / 7.181 / 7.171; 512: 4.790 / 4.813 / 4.793;
1000: 3.655 / 3.690 / 3.661; 2000: 3.114 / 3.165 / 3.125.

### Amendment, 12-24 20:35, A0 at step 11 (`/challenge-pr` on #494, comment 8053260428, and a failed resume)

**Two defects in what was launched at 20:08; both fixed, and the gates and A0 run again from nothing.**

| defect | fix |
|---|---|
| A resume ran out of GPU memory (`train` loaded the whole state onto the card and kept it), found by restarting at step 11 | the state is loaded on the CPU and freed; the resume is exercised before the arms are left |
| "A diverged or refused arm is reported as such and the others go on" was not implemented: a failed `Pi` stopped the chain before `PiR`, and `read` needed all three | `Pi` and `PiR` are soft stages; `read` handles a lost arm (below) |

**Reading with an arm lost** (frozen here, before any arm has passed step 11). Lost = the harness refused it
(`refused.json`) or the user dropped it (`read --without`). An arm merely unfinished is refused by `read`.

| lost | R1 | R2 |
|---|---|---|
| A0 | nothing is read | |
| `Pi` | "no reading: `Pi` did not reach 2000", with why; D_R beside if `PiR` finished | `PiR` only |
| `PiR` | D ≤ B: "no cost larger than the bar"; else "**costs; no sham, so no attribution**" | `Pi` only |

A lost arm's `held` values in `reading.json` are description only, and **any at or past the refusal's `first_bad` are
states of a bad stretch, not a number to quote** (`/code-review` on the reader, 12-24; `lost` names `first_bad`. Not
filtered in code: an edit to `x19d160.py` would restart the arms).

A second control in `PiR`'s place (260) has no code path: if chosen it is its own module and reading.

**H4 looked at early, 12-25 14:30, on CPU** (`held_of` on `A0/ckpt/step1000`, the 64 held rows, code `9a9978d74a10`):
A0 **3.6310** against released seed 0's 3.6549, 0.65 % (limit 2 %), inside the ten seeds' 3.604–3.681. One arm only, no
difference read. `read` computes H4 again from `probe_A0.json`, and that is the one that counts.

## The substitute readouts, frozen 2026-12-27 (before `Pi` or `PiR` trained at 160m)

The draft's R3 ("what the network builds in the turn's place"), made countable. **The user's pick** (12-27, "160m
substitute readouts") with "Yes, freeze and run" (`state_log.md` "Decided 2026-12-27 05:12"). Producer
`x19d_subst.py`. Scan: `lit-X19d.md`. Tier 1; CPU only. It adds no arm and changes none of R0–R2. A0 was at update
≈ 1090 when this was written and A0's loss at 1000 had been seen (H4, below); no substitute readout of any arm had
been computed, and `Pi` had not started.

**States and prompts.** Step 2000 (primary) of `A0`, `Pi`, `PiR`; released seeds 0–9 at 2000. The 7 `V1` prompts,
≤ 512 tokens, float32 on the CPU. h_l is block l's input (l = 0…11), a_l and m_l its attention and MLP outputs,
state 12 is after the final LayerNorm. μ_i is the mean of h_l over positions 0…i.

| q | one number per state | the question |
|---|---|---|
| `q_attn` | c = Σ_{i≥1}⟨a_l,i, μ_i⟩ / Σ_{i≥1}‖μ_i‖², mean over blocks, median over prompts | does attention write along or against the context mean |
| `q_mlp` | the same with m_l | does the MLP (H1's substitute predicts more negative in `Pi`) |
| `q_break` | Σ_{t=1…11} max(0, (E₁(t−1) − E₁(t)) / E₁(t−1)) on the raw unit cloud, median over prompts | the energy break's depth |
| `q_part` | median cosine of identical-token pairs (i < j, i ≥ 1, pooled), token-centred cloud, state 12 | do identical tokens still part |
| `q_rank` | effective rank (`normed`) averaged over prompts, then median over states 1…11 (`c4_beside`'s `er_mid`) | directional spread |

**Reading, per q, two-sided.** D = q(`Pi`) − q(`A0`), D_R = q(`PiR`) − q(`A0`), bar B = the larger of the released
seeds' range at 2000 and |q(`A0`) − q(released seed 0)| (R1's construction).

| in this order | label |
|---|---|
| \|D\| ≤ B | no difference larger than the bar |
| `PiR` lost | differs; no sham |
| \|D − D_R\| ≤ B and \|D_R\| ≤ B | differs, not separated from the sham |
| \|D − D_R\| ≤ B | differs, as the rotated constraint does |
| \|D\| > \|D_R\| or D·D_R < 0 | differs, beyond the rotated constraint |
| otherwise | differs, less than the rotated constraint |

`A0` or `Pi` lost: nothing is read. `x19d160`'s H4 failing: description only. R0 failing (the sham removed the sign):
printed beside every label that mentions the sham. No count rule over the five and no p-value: each is its own
description, and "the substitute" is whichever q differs, with its sign.

**Printed beside, not counted:** each q at 128, 512 and 1000 for the arms; per-block `q_attn` and `q_mlp`; the direct
effect S = q(static `Pi` of released seed 0 at 2000) − q(released seed 0) and the rotated one, with |S| / B (what
the projection does to q with no adaptation); the heads' skew share (`x19d_beside.core_shares`).

**Gate (before `Pi`'s first output; each refuses unless said).**

| | check |
|---|---|
| G1 | h_{l+1} = h_l + a_l + m_l (blocks 0–10) and LN(h_11 + a_11 + m_11) = state 12, to 1e-5 relative |
| G2 | planted null: released seed 0 at 2000 saved as an arm's state reads the same five q as the Hub's, to 1e-6 |
| G3a | planted, known answer: attention outputs zeroed: `q_attn` = 0 and `q_part` = 1 (identical tokens then have identical states), to 1e-5 |
| G3b | planted, known answer: every MLP writes −0.1 μ on top (0.1 placed): block 0's `q_mlp` moves by −0.1, to 1e-5 |
| G4 | readability, not a refusal: a q that neither planted edit moves by more than the seeds' range is printed "not read (bar blind)" and gets no label |

**Lean (placed by Claude, before any output).** All five inside the bar: 0.45. `q_mlp` differs, `Pi` more negative:
0.25. `q_attn` differs, `Pi` higher: 0.4. `q_part`, `q_rank`, `q_break` differ: 0.3 each.

**Preflight** (`tools.design_preflight`) omitted, argued as above: no training run to stand in for; the planted null is
G2 and the planted effects G3.

**Amendment, 12-27 05:35, after the gate's first output and before any arm's readout** (`Pi` not started). The gate
passed G1–G3 (code `50a89353934d`, records kept in `data/trackC/x19d/subst_v1/`) and found **`q_mlp` bar blind**: the
released seeds' range was 0.157 and the planted write moved it 0.077. Released states only, per block: block 0's
coefficient is +1.1 to +2.9 across seeds (range 1.85) against ranges of 0.03–0.12 in blocks 1–11, so block 0 alone set
the bar. **`q_mlp` is now the mean over blocks 1–11**; the all-blocks number is printed beside. The reason is the
architecture, not the arms: with a parallel residual, block 0's MLP reads the token's embedding alone and cannot
write "token minus context". Chosen after seeing the released spread, so it is a calibrated choice, not a blind one.

**Amendment 2, 12-27, `/challenge-pr` on #495, before any arm's readout** (`Pi` not started; released states only seen).

| finding | what changes |
|---|---|
| The edit itself raises `q_attn` (static `Pi` +0.055 against a seeds' range of 0.049; `PiR` −0.003), so the frozen rule would have called the constraint's own effect "the substitute" | a q whose static `Pi` effect S alone exceeds the released seeds' range **is never the substitute**. Beside its label it is read against S with the same bar: \|D − S\| ≤ B "as the edit alone: training kept the direct effect"; else \|D\| ≤ B "restored: the edit alone moves it and the trained arm does not"; else "beyond the edit alone" |
| Block 0 sets `q_attn`'s spread too (seeds' range 0.63 in block 0 against ≤ 0.16 in any other) | **both writes are read over blocks 1–11**; block 0's and the all-blocks numbers are printed beside. Block-0 attention does read context, so this one is a sensitivity choice, not an architectural one |
| G4 compared against the seeds' range while the label uses the larger of range and `A0`'s gap | a q is "not read (bar blind)" when no planted edit moves it by more than **the bar actually used**; the gate prints each q's largest planted move over the range |
| `q_mlp` as redefined had no check through the hooks | G3c: every block 1–11 coefficient falls under the planted MLP write |
| Records carried the producer's digest only | they also carry the digests of the modules that compute them and of each released weight file |
| H4 failing still printed labels; R0 was one top-level flag | as the table above says: H4 failing gives "description only" per q; R0 failing is written beside each label that names the sham |

**Amendment 3, 12-27 11:05, `/challenge-pr` on #495 (second round), before any arm's readout** (`Pi` not started).
Amendment 2's two windows against the static effect S overlap when |S| < 2B, and "kept" silently won: on the gate's own
numbers (S +0.023, B ≥ 0.019 for `q_attn`) a D of +0.005 would have read both "no difference larger than the bar" and
"training kept the direct effect". **A D inside both windows now reads "not separable: within the bar of the edit alone
and of the control".** For `q_attn`, |S| / B is at most 1.24, so that word is the likely one for a small D, and "kept" is
claimed only for a D that is also outside the bar of `A0`.

**Not established.** One seed and one data order. A q inside the bar is not "no substitute": the bar is between-seed
spread, and the list of five is a guess at where a substitute would show. The static effect S says how far each q
responds to the edit itself. A q that differs is a difference between two trained networks, not shown to be what
pays for the missing repulsion.

## Not established by design

- What the turn is for in models other than 160m, or on other data orders (one seed and one order).
- Which part of the cost is the constraint's strictness (it forbids some attractive non-normal cores) and which is the
  turn itself. The spectral projection, D1 (b), separates them only if it runs stably.
- Causation in the original run. A substitute that appears under the constraint shows what the network can use, not
  what the unconstrained network used.
- Anything after the horizon (160m's late reversal from 4000 to 143000).
