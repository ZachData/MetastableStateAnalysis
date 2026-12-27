# Extended state: the queue behind `STATE.md`

**Created 2026-12-12 at the user's request.** No length cap (`STATE.md` has one, 8800 bytes; this file has none).
`STATE.md` says what is true now and what is next *this week*. This file is everything after that: the things
that matter but are third or fourth in line, the ideas that need planning before they are work, and the old
decisions that are waiting on the user and no longer need to sit in `STATE.md`'s first screen.

## How the files divide the work

| File | Holds | Rule |
|---|---|---|
| `STATE.md` | what is true now; what is being worked on or will be within about a week | capped; overwritten, never appended |
| **this file** | the queue beyond that week; planning notes; old waiting decisions; parked discoveries worth keeping | uncapped; add and reorder freely |
| `docs/ROADMAP.md` | the plan: tracks, why each exists, §10 decisions | the *why*; this file is the *when and in what order* |
| `docs/state_log.md` | `STATE.md`'s old text, verbatim | history; grep, never read whole |
| `LESSONS.md` | what went wrong and why a rule exists | |
| `<thread>/status-N.md`, `handoff-N.md` | a thread's numbers and its own Parked items | an item that outlives its thread gets a row here |

**Promotion.** An item moves up to `STATE.md`'s "Next" when it will start within about a week, and its row here
becomes a pointer ("in STATE"). When a unit closes, its Parked items come back here, one row each, with the
three things `CLAUDE.md` asks (why, cost, which decision it could change). An item leaves STATE for here when
it stops being this week's. **A closed row leaves in the commit that closes it** (verbatim to `docs/state_log.md`; its ID joins the section's closed list).

**Row shape.** `ID` · what · the decision it could change · cost · blocked on · where the detail is. A row that
cannot say which decision it could change is a note, and goes in §6.

**Order inside a tier is the proposed order**, cheapest-and-most-decisive first. The user reorders; Claude
proposes and does not freeze a design that a Blocked item reserves (`LESSONS.md`, the delegation rule).

## 1 · Next, once something frees up (candidates for STATE's "Next")

**X19 · Why the OV turn happens** (the user's question, 2026-12-15 evening: "why are these negative eigenvalues being implemented, and what is the optimizer trying to do?"). Lead hypothesis H1, "subtracting the context", and its rivals: §6 below. Order: X19a first (CPU, files on disk); X19b when the GPU is free; X19c after U4's read; X19d and X19e are larger and the user's to open. Each row is tier 1 until X19e registers something. **Thread closed at its 5-unit budget 2026-12-16** (`status-C.md` "X19 on one page"); the open rows below need the user to open a unit or a budget.

| ID | What | Decision it could change | Cost | Blocked on | Where |
|---|---|---|---|---|---|
| X19d | **70m pilot read 12-24, all bars pass; 160m with a sham arm opened by the user 12-24 (in STATE)** (`trackC_writeup/design-X19d.md`; ROADMAP §8 C11). **The training counterfactual**: 160m (70m's turn is shallow) trained with OV kept non-repulsive (PSD symmetric part, or a penalty on negative real eigenvalues); what the optimizer builds instead (MLP centring? embedding isotropy?), whether induction forms, the loss cost | what the turn is *for* (the goal, read off its substitute) | GPU-days; a phase-sized design | the user (a ROADMAP candidate first) | ROADMAP §8 when promoted |
| X19e | **Predictive power off the exploration rungs**: freeze X19a–b's predictions and register them before looking at an unseen model (Pythia-1b, or another family with public checkpoints) | whether the account predicts, not only describes | a design + forward passes | the user (registry) | `claims/registry.json` when registered |

**X20 · The rotational (antisymmetric) part of OV** (the user's 2026-12-17 question, added on their word: "test them whenever we're free next"). Per head M = O_h V_h = S + A, with S = (M + Mᵀ)/2 and A = (M − Mᵀ)/2. Every Track C statistic reads S. E2 classes eigenvalues by the sign of Re λ (|Im λ| is only a weight); E2_sym is S's; ρ's numerator is tr S, with A only in the norm; X19f's g = dρ is likewise; C10 U3's flip holds |Im λ| fixed. Phase 2b's one rotation test was withdrawn as a Gram-invariance identity (`p2b_imaginary/math-2b.md` §3); its §3.4 tests never ran; Phase 7 writes `rotational_channel: "absent"` (P6-R2 waits on `p7_io.rotational_channel_from_blocks`); the φ question (`p6_subspace/lit-6.md` §4.1, `p8_scale_ladder/design-8.md`) is unanswered. **Order: X20a first (CPU, weights only; it can run beside a GPU unit), then X20b–c, X20d once the GPU is free; X20e needs X20a's sympy check.** It opens as a thread with a design page (design-X20, not yet written: an exit condition, a unit budget, a calibration gate on a planted rotation and a planted null) before any output.

**Closed** (rows verbatim in `docs/state_log.md` "Moved 2026-12-23: EXTENDED_STATE's closed rows"; \* = its text holds Parked items): X1, X1b, X1c\*, X1d\*, X1e\*, X1f, X2, X3, X3b, X3c, X3d, X3e, X3h, X3i\*, X3j\*, X3k\*, X3r, X3q, X3p, X3o, X3n, X3m, X3l, X3s\*, X3t\*, X3g, X3f, X4, X5, X5b, X5c, X5d, X19a, X19a′, X19a″, X19a‴\*, X19a⁗, X19b, X19c\*, X19f, X19g, X19g′, X19g″, X19g‴, X19h, X19h′, X19h order, X19h″\*, X20a, X20b, X20c, X20d, X20e, X20f\*, X20g.

Still open from those (all yours to open; X19c′ read 12-24, refused at its gate):
- ~~X19a‴: how far the data's span reaches~~ **answered by X19a⁗ (12-19: past PC 50, fading)**; the line was stale (12-24).
- X19h″: a turn-sized edit on IOI (not run: an arbitrary choice). Its other two variants were X19h‴ (read 12-24: single cells at 2000; seed 1 not read, its gate 3 failed).
- X20f: a causal key-read ablation.

## 2 · Two to four weeks out, cheapest first

| ID | What | Decision it could change | Cost | Blocked on | Where |
|---|---|---|---|---|---|
| X12 | **Registry outcome column**: an `outcome` field (held / does not hold / falsifier met) and a column in `claims/EXPERIMENTS.md` | how the paper and a reader cite the 52 registered entries | small; a schema change | the user's schema decision; before the paper cites the entries | ROADMAP §5 "Registry outcome column" |

**Closed** (rows verbatim in `docs/state_log.md` "Moved 2026-12-23: EXTENDED_STATE's closed rows"; \* = its text holds Parked items): X6e\*, X6d, X6b, X6c, X6\*, X7, X8, X9, X10 (C10 U2r; row moved 12-27), X11, X11b.

Still open from those: X6e, the sign flip on BK_3 as a window-only intervention.

## 3 · Later, unscheduled

| ID | What | Where |
|---|---|---|
| X13 | **(f) done 2026-12-24** (on B_P at 264 one shared vector swamps the MLP input, the unigram collapse; F's does not); **X13w done 2026-12-27** (`status-C.md` "X13w on one page": the control's writers, their mean outputs 170–480 × the control's; no state both has the collapse and breaks, and removing the remaining mean at 280 / 288 does not remove the break). B_P's states 257–260 were read by it (attribution only). Parked: whether the writers' growth during updates 257–272 drives the later break through training (why: the static knock-out cannot say; cost: a training intervention with its own design; the updates from 256 to 288 are ≈ 14 GPU-min an arm at C4's 26.5 s an update (`design-C4pdf.md`), a held-down arm and its control under an hour; the GPU is free ≈ 12-30; could change: what the B_P transient is). **(e) done 2026-12-24** (the re-gated log rule reads "silent"; `status-C.md` "C8′ (e) on one page"). **(f)'s previous-token date done 2026-12-24** (after the transient's window on F and B_P; `status-C.md` "C8′ (f) on one page"; the per-neuron variance split is what is left of (f)). **(d) done 2026-12-23** (`status-C.md` "C8′ (d) on one page"). **Parked from (d):** the later runs at the last transition (from 1768 or 2000 by τ), against F and A0 at the same records (CPU; could change which transition (f) splits). **(e)** the (i) gate re-run on a trend-relative baseline; **(f)** what the transient does (attention against MLP split; previous-token heads' date); **(g)** (iv)'s other arms | ROADMAP §8 C8′ |
| X14 | **C4′'s seven candidates** (none scheduled; each one design with its rule fixed before its output) | ROADMAP §8 C4′, §10 item 17 |
| X15 | **Library L′ (b)**: near-duplicates of `val` and `test` against the Pile's train split (CPU hours, 335 GB streamed), before a registry entry names `test` | ROADMAP §5 "Library L′" |
| X16 | **Training symmetry**: 11 analytic questions and 5 weights-only tests (`MATH_TRAINING_SYMMETRY.md`); what the step-0 nulls of Tracks A/B/S are. **E1–E4 run 2026-12-24** (§13.1, so all five tests have run): OV's symmetric fraction leaves random (z +11 at 512, +75 at 1000 on 410m) while OV's imbalance has moved 4 % of itself; QK's has moved 16 % by 1000 (post hoc ratio); no rotary pair decayed away; no stable-rank step at induction. Parked: the PolyPythias seeds; δ split along Ψ₀. **Q9's toy run 2026-12-24** (§14.1): the V/O parametrisation alone moves induction's onset 1.9 × under gradient descent, not under Adam; parked: the stable rank's path, Q and K rescaled. **Unit 4 run 2026-12-24** (§15.1): from (256, 512] on no layer matrix of 70m or 410m keeps one sign over a whole doubling interval, and it moves less than a random walk. **Not a date** (a stationary drift reads the same way on that grid). **Q11's reachable form run 2026-12-27** (§17.1, thirty runs): QK leaves random first on 70m and OV first on 160m and 410m, each on 10 of 10 seeds; a head's init predicts its symmetric fraction at 512 (survival) and nothing from 2000, nor the part training adds; §18.1: OV's fraction leaves random before its imbalance moves on every seed of 160m and 410m, imbalance first for QK on all sizes and for both on 70m; parked: whether directions (not invariants) are inherited. **§19.1, run 2026-12-27:** of gradient descent's speed-up, rescaling QK alone gives 1.25 ×, OV alone 1.87 ×, both 2.6 ×. Still open: Q9 (after §16.2: rank growth from a *small* init, never run; not taken 12-27: Pythia's init is not small (§16.2), and with uniform token frequencies the copying map's directions are degenerate, so deep-linear theory predicts no order among them; it needs a skewed-frequency task and its own design) | ROADMAP §5 "Training symmetry"; Blocked 158, 163–165 (§5 below) |
| X17 | **C3** (after B4), **C6**, **C7**, **C9** U0/U1 | ROADMAP §8 rows |
| X22 | **Init and transport** (the user's, 2026-12-27: is the init a bad region that training leaves, and can the movement be derived): plan and stages, not a phase until you say | `docs/PLAN_INIT_TRANSPORT.md` |

**Closed** (rows verbatim in `docs/state_log.md` "Moved 2026-12-23: EXTENDED_STATE's closed rows"; \* = its text holds Parked items): X18\*.

Still open from that: **B4** (phase-sized, its own design).

## 4 · Writing and pages (not experiments)

| ID | What | Owner |
|---|---|---|
| W1 | `trackC_writeup/paper/` §4.1: "the mean's term carries the drops" should say "at β = 1" until X2 reads other seeds | the user's (the paper is theirs; C5 M1 did not edit it) |
| W2 | The Overleaf zip into the main tree (Blocked 215) | the user |
| W3 | Post the HDBSCAN reports (`docs/upstream/hdbscan_ties.md`, Blocked 12); outreach and the PhD list (memory notes, ROADMAP C7 (i)) | the user |
| W5 | **Pages moved here from STATE 2026-12-17 (its cap):** Overview page (warmup thread): https://claude.ai/artifact/TA1LKXPqxiK8aBTPTYazuJ; The two "repulsive phases" defined (12-11): https://claude.ai/artifact/3g4FFjpQAiZCVrYTCWpKSu; The C5 chain (12-13): https://claude.ai/artifact/SksUL1X24Kk5dADJqbaTtA; Prompt library, length or text (12-13): https://claude.ai/artifact/1wo9GNYkUEPq8mRjiku4eV; C10 U3, undoing the OV turn (12-15): https://claude.ai/artifact/NgMDFwy67HaTc3fr7XzpSs ; C8′, Adam state and the overshoot (12-16, moved from STATE 12-19): https://claude.ai/artifact/3Hfnfc4KfhKyzLB6nURbge; X19g″ and X19h (12-19): https://claude.ai/artifact/5Xq7k6zewBK8ndJfdpbwrM; C8′ (c), early sharpness and batch size (12-19): https://claude.ai/artifact/LYURYBvERpXmMmRb5NL3oJ | Claude |

**Closed** (rows verbatim in `docs/state_log.md` "Moved 2026-12-23: EXTENDED_STATE's closed rows"; \* = its text holds Parked items): W4, W6.

## 5 · Waiting on the user (older open decisions, moved out of `STATE.md` 2026-12-12, verbatim)

*Numbers are stable; full texts of decided items are in `docs/state_log.md`. Items 231–236 are this week's
and stay in `STATE.md`.*

- 2. P-I1's 12 prompts (`tools/run/behavioural.py` refuses them until you decide). *(P-I5 on `L0H3`: (c) none, yours 12-10.)*
- 5. **Still open:** whether `model` fits Pythia before P6-R4 runs (`docs/PHASE_REVIEW.md` Parked 6).
- 6. **Still open:** which runs P-T1 / P-M1 are scored on; the 10 `data/analysis/` scripts' default tree.
- 7. Which rung for P-I7 and the first Phase 8 registration (`status-8.md` card). *(P-ST1: (a) dropped, yours 12-10.)*
- 9. P-S1's matched-k rule (`docs/PHASE_SYNTHESIS.md` §3.2); CLAIM-C's scorer: pin or recalibrate.
- 11, 19. 1d: unit 2's trained readings, whether the next unit reads L0, (b)'s specificity (`status-1d.md`).
- 12. **Still open:** you post the HDBSCAN reports (`docs/upstream/hdbscan_ties.md`).
- 40. 10.3: dropped from Phase 10, or run after it (F14 keeps both).
- 78. Whether H0-RESIST implies P-A5's h0 (`claims/CLAIMS.md` H-RESIST (i)).
- 158, 163–165. §7's second C4 paragraph; training symmetry 163 (b′), (c), (d).
- 215. **Still yours:** the Overleaf zip into the main tree (`state_log.md`, 2026-12-09 21:55).
- 220–223, 226: taken; `docs/state_log.md` "Blocked, moved 2026-12-11 05:10".

## 6 · Notes and ideas that are not yet rows

- **Done 2026-12-19: a lint for written times**: `tools/lint_repo.py` rule 14 (`written-commit-time`, tier 0;
  `LESSONS.md` 1): "committed HH:MM" beside a commit hash must be the commit's minute, "pushed HH:MM" 0–5 min after
  it. Not covered: "opened" / "read" times, and times with no hash on the line (those stay the written rule's).
- The ROADMAP's §8 rows are single paragraphs of 1–3 KB each. When an item here is promoted, its row in
  ROADMAP §8 is the place for the design's history; this file keeps only the one-line version.
- A cheap check on any "carried to ROADMAP X" pointer in a status file: grep this file for the item. If it is not
  here, it will be forgotten. (Candidate for `tools/lint_repo.py`: a status file's "Parked … carried to X"
  line must find X in this file or the ROADMAP.) *Surveyed 2026-12-17: 183 "carried to" pointers in status and handoff
  files, with free-form targets (a unit, a phase, "the user", a section, "the close-out"); a rule would mostly misfire
  until pointers take a fixed form (e.g. "carried to EXTENDED_STATE X19a‴"). Not built; the form is a convention choice.*
- **Done 2026-12-19 (X19h: same window; X19h′: flipping the copying heads reads inside the nulls); noted 12-24.** **The IOI floor and the OV turn share a window** (scan 2026-12-19, `lit-X19p.md` X19g″ addendum): Dahiya and Blondin
  (arXiv 2610.04119) put 410M's below-chance IOI floor at step 2000, with copying heads leading and the suppressor
  `L12H12` engaging by 3000; the OV turn's floor is 1000–2000. Whether the repulsive turn and their copying-before-
  suppression imbalance are one event: untested. Cost: their IOI set on our checkpoints plus C10 U1's E2 per head,
  ≈ 1 GPU-h. Could change X19's hypothesis list (an H4: the turn as the copy/suppress imbalance's weight-space face).
- **Done 2026-12-17: a mechanical `require=` check**: `tools/lint_repo.py` rule 12 (`require-text-key`, tier 0; `LESSONS.md` 2).
- **Done 2026-12-17: a preflight-section check**: `tools/lint_repo.py` rule 13 (`design-preflight`, tier 0; `LESSONS.md` 6):
  a design saying "frozen" must mention `design_preflight`; the 39 frozen before it without one are listed, and the list only shrinks.
- **Trainer metadata before completion** (CodeRabbit on #486, `c8ps3[mpqr]_train.py`): a resume at the last step returns
  done before checking `meta.json`; a per-tensor NaN would drop out of `delta_stats`' extremes. Not fixed: the trainers'
  hashes are in every run's `meta.json`, so an edit would make the readers refuse the recorded runs; the reader still
  refuses a bad `meta.json`, and no tensor in the sources has ‖f − o‖ = 0 (checked 2026-12-17). Fix with the next trainer.
- **C8′ records bound to checkpoint contents** (CodeRabbit on #486, `c8ps3p.py:182`): per-item records name the checkpoint
  path, not its digest. Not retrofittable to the recorded runs (a digest taken now proves nothing about then). For the
  next producer: record the step-352 checkpoint's sha256 once per arm and check it on resume and read.
- **The earlier C8′ readers do not record their input set** ((s3v), (s3f), (s3g), (s3m); (s3p) done 2026-12-17, CodeRabbit on #486: library hash, item
  keys and sha256, environment; CodeRabbit on #485 round 4 found it in (s3q), fixed there and in (s3r) with
  `c8ps3q.inputs`). Their S arrays are positional over `c8pn2._items()`, and each per-record check binds the item
  sha256, so nothing is unidentified in practice. A sweep re-reads each in order, re-pinning every later unit's pin of
  it ((s3q), (s3r), `c8p_spike`). Bookkeeping, about 15 CPU-min; the user's call whether it is worth the pin churn.
- Reading the series: the three piles C5 M1 splits a drop into (k = 1, k = 2, k ≥ 3) add to the whole series; the
  k ≥ 3 pile is structure, not a truncation error (k = 24 is the cut and its remainder is below 5·10⁻⁹).
- **Why the OV turn (X19; in session 2026-12-15, nothing run).** **H1, subtracting the context:** while attention is
  diffuse (before ≈ 1000), a head reads roughly its context's average, so an OV near −c·I on its subspace writes "my
  token minus my context", a prediction-error (whitening) filter against attention's rank collapse. Fits, on record:
  U3's all-heads flip turns subtraction into addition at every layer (NLL +4–6, the stream moved 4–12× the controls');
  the floor (1000–2000) sits by the effective-rank peak (2000–4000, `PROJECT.md` §3.8.1); the recovery comes as
  attention sharpens and copying (positive OV) pays; ALBERT, one layer's weights reused at every depth, is 100 %
  repulsive (archived Phase 3). Co-location, not tested. **H2, the optimizer's:** Adam, the ramp and weight decay make
  the turn whatever the loss wants (U2 (d): the flat twins turn less; (s3d)/(s3m): the early excess is momentum-led).
  **H3, differentiation:** interchangeable heads pass through repulsion while they take roles. X19a–b test H1's
  predictions, X19f bridges H2, X19d separates the goal from the route. **Undo standard (the user's):** a mechanism
  is understood when it can be removed *and replaced* by a hand-written equivalent at no cost (X19c); a flip alone
  only removes, and X5b shows that at 143000 even size-matched random edits break the model.

## 7 · Log of promotions and demotions

| Date | Item | Moved |
|---|---|---|
| 2026-12-12 | Blocked 2, 5, 6, 7, 9, 11, 19, 12, 40, 78, 158, 163–165, 215, 220–223, 226 | STATE → §5 |
| 2026-12-12 | X1 | §1 → STATE "Active" |
| 2026-12-13 | X1, X2, X3, X3b, X3c, X3d, X3e, X3f, X3h, X3i, X3j, X3k, X3l | done; §1 rows kept as pointers (X1b new); X7 and X8 found stale (closed 2026-11-30) and marked done |
| 2026-12-14 | X1b | done (C8′ (s3g)); X1c new; X6 re-read |
| 2026-12-15 | X5, X6 | X5 done (C10 U3; X5b, X5c, X5d new); X6 → STATE "Active" as (s3m) | 
| 2026-12-15 | X5b, X5d, X6; X5c; X19a–g, X6b, X6c | done (X5b, X5d by X5b; X6 as (s3m)); X5c running as U4; new: the OV turn's "why" (the user's question, evening) and (s3m)'s Parked |
| 2026-12-16 | X19a, X19b, X19g; X19f; X19a′, X19a″, X19g′ | done (`design-X19.md`); X19f gated, not read (Blocked 240); new from their Parked |
| 2026-12-17 | X19a′, X19a″, X19g′ | done as thread X19′ (`design-X19p.md`, 4 units); X19a‴, X19g″ added |
| 2026-12-16 | X6b; X6d | X6b done as C8′ (s3p); X6d new from its Parked |
| 2026-12-16 | X6d; X6e | X6d done as C8′ (s3q); X6e new from its Parked |
| 2026-12-16 | X6e | done as C8′ (s3r); its two Parked items left to the user |
| 2026-12-17 | X20a–e | new (the user's question on OV's antisymmetric part; "test them whenever we're free next"); X20 is in STATE's "Next" after S4′ U3 |
