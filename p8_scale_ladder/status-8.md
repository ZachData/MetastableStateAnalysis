<!-- p8_scale_ladder/status-8.md -->
# Phase 8 — STATUS

<!-- phase-card -->
## Card

- **Question:** Which of the structural signatures 7d/7e found in `pythia-410m`'s induction set (a small heavy-tailed membership, one formation window, alignment at birth then divergence, a low-rank majority with one anti-ordered member, one super-additive set) are properties of induction and which are properties of that one model, read on a second rung of the Pythia ladder?
- **Inputs:** published `pythia-70m` (all 48 heads) plus `pythia-410m` re-run under `mean` to match; weights-only head ablation `ov` (a bias-ablation), `zero` and `mean`; probes `wide`, `freq` and (in `probe_distribution.py` only) `text`; 8 sequences; step 16000, plus the matched grid 256–143000 (and 64000 at 70m). No battery prompts. The sister project's 70m retrain fork is cited, not read. Outputs `data/analysis/*pythia-70m*.json`, `*pythia-410m*mean*.json`, `data/analysis/probe_distribution.json` and `data/analysis/p8_rung_comparison.json`, git-ignored, 2026-09-11 to 09-13. Rerun lines: `p8_scale_ladder/status-8.md` "Reproducing"
- **Results:**
  - Invariant 1 replicates in shape: under `mean` both rungs put their effect in about two effective heads, and about 15 % of heads clear each rung's own bulk — `p8_scale_ladder/status-8.md` "The ablation-mode A/B"
  - The ablation mode's effect depends on scale: 410m is mode-invariant, 70m (one head = 1/8 of a layer) is not, so a 1b prediction must name `mean` — `p8_scale_ladder/status-8.md` "The ablation-mode A/B", "The matched cross-rung read"
  - Invariant 2 replicates at both rungs; 70m's window is narrower, everything above noise by step 1000 — `p8_scale_ladder/status-8.md` "The matched cross-rung read"
  - Invariant 3 cannot be read on published checkpoints: all six 70m heads turn on inside one gap, a six-way tie — `p8_scale_ladder/status-8.md` "What is open — in order"
  - Invariant 4 on the set: born aligned at both rungs, diverging at both (70m more), different fates: 410m keeps a locked core with `L11H14` anti-aligned in mean direction only, 70m re-coheres after step 32000 — `p8_scale_ladder/status-8.md` "Invariant 4 as a set-level trajectory"
  - Invariant 5 fails at 70m on both halves, under both modes and both probes: no low-rank majority, no anti-ordered member (`L3H1` is unordered, a third class), and the energy leg fits less — `p8_scale_ladder/status-8.md` "Invariants 5 and 6 on the `freq` probe"
  - Invariant 6's direction replicates on `freq` (no readable cell sub-additive, a layer-3 block), but the `L2H1` row stays censored and the geometric member-vs-null gap is about five times smaller at 70m — `p8_scale_ladder/status-8.md` "Invariants 5 and 6 on the `freq` probe", "The matched cross-rung read"
  - 70m's late-checkpoint collapse on `wide` is the probe's token distribution, not the model; `freq` added as an arm, not a replacement — `p8_scale_ladder/status-8.md` "The probe, not the model"
  - The relay's downstream support lands on the causal catalogue's top 10, five of five at both rungs; how tightly it tracks magnitude does not replicate — `p8_scale_ladder/status-8.md` "What DOES replicate"
  - At 70m the relay replicates (`L2H1`); the matcher (`L0H3`, layer 0, upstream of the relay) and the MLP backup's structure do not — `p8_scale_ladder/status-8.md` "The self-repair chain at 70m"
- **Superseded / wrong:**
  - The first Q1 read's "far less extreme tail" imported a bar across rungs; its layer-0 negatives and `L0H0`'s prominence were zero-ablation artifacts — `p8_scale_ladder/status-8.md` "The ablation-mode A/B"
  - "70m never separates" came from one pair, 70m's most aligned; on the set 70m separates more. Invariant 4 was reworded to stop at the minimum — `p8_scale_ladder/status-8.md` "Invariant 4 as a set-level trajectory", `p8_scale_ladder/design-8.md` "The six invariants"
  - 70m's "11/15 sub-additive" was manufactured sub-additivity at the ceiling; `L0H0` as a second anti-ordered head was a denominator artifact — `p8_scale_ladder/status-8.md` "Invariants 5 and 6 on the `freq` probe"
  - The "Literature scan" section's 2026-09-10 source is superseded: the headline question is already answered in the literature, and no SVD paper covers invariant 5's anti-ordering — §3.16
  - "Reproducing" said `--probe` was on three runners; `member_subspace_geometry.py` has it too, and invariant 4's `freq` column used it (fixed 2026-09-24) — `p8_scale_ladder/status-8.md` "Reproducing"
- **Registry:** none, because 70m and 410m are exploration rungs and `pythia-1b` / `pythia-1.4b` are reserved until a prediction naming them is registered (`p8_scale_ladder/design-8.md`); `claims/EXPERIMENTS.md` lists 8 as an active phase with no prediction. `P-I7` (`H-BRIDGE`, active) is satisfiable on either reserved rung. `design-8.md` asked for a recorded call on whether 70m goes to `P-I7` before exploration, and exploration ran on 2026-09-11 without one, so 70m is spent for it by default. With 1b measured by outside groups, `P-I7` and any invariant registration now compete for 1.4b, which is the user's call
- **Depends on:** 7d@14927fe3d6, 7e@0c1071db50
- **Feeds:** 7, 9, 10
- **Open threads:**
  - Invariant 3 needs a dense, faithful axis: a 70m retrain from step 512 on Pythia's published data order, GPU work this box cannot do — `p8_scale_ladder/status-8.md` "What is open — in order"
  - The `L2H1`×`L3H6` cell (relay × top member; `L3H6` is not a matcher, so this is not 410m's prev-token × matcher cell) is unmeasurable at raw ΔNLL on either probe; it needs a graded readout — `p8_scale_ladder/status-8.md` "Invariants 5 and 6 on the `freq` probe"
  - `ambient_budget.py`'s docstring promises a `--text` arm; the flag still does not exist
  - Why 70m's core re-coheres between steps 32000 and 64000
  - Which invariants to register and on which rung: `pythia-1b` is now measured on the induction axis by two outside groups, so 1.4b is the cleaner reserved rung; the "externally spent" rule 4 was proposed, not taken — `p8_scale_ladder/lit-8.md` §3
- **After Phase 10:**
  - The formation-point equation predicts the same formation step at every Pythia rung; score it against 70m and 410m's recorded windows (free) — §3.37
  - Invariant 4's set-level trajectory on 410m under `freq`, so both rungs' columns share a probe (forward pass: the matched 9-step grid, 410m)
  - The `L2H1`×`L3H6` relay × top-member cell on a graded readout, KL or λ, to complete invariant 6's 70m matrix (forward pass: one 70m checkpoint)
  - A registered invariant-4 or invariant-5 prediction on `pythia-1.4b`, registered first (forward pass: the matched grid on 1.4b; plan `HF_HOME` for disk first)
- **Reviewed:** 2026-12-04 · body `34690b6fd9`
<!-- /phase-card -->

**Registered predictions:** none yet. The 70m and 410m rungs are exploratory;
`1b` and `1.4b` are RESERVED for a prediction that names them before any
induction measurement is taken there. Until one is registered nothing in this
phase may carry an e-value (`claims/EXPERIMENTS.md`).

**Last verified:** 2026-09-12.
**Overall:** the de-hardcoding blocker is cleared, the 70m rung is measured on
invariants 1/2/4/5/6 under both ablation modes, and invariants 5 and 6 are now
also read on the `freq` probe — which uncensors invariant 6's matrix and
confirms invariant 5's failure on a third instrument. **Invariant 4, the
load-bearing card, is now a set-level trajectory at both rungs and it needed
correcting**: "70m never separates" was a single-pair artifact, 410m's fan-out
is one head leaving a locked core, and 70m *re-coheres* after step 32000 —
a fate the invariant as worded has no room for. Read `design-8.md` first — it
carries the rung policy, which is the phase's whole epistemic value.

## Corrections received

Corrections to this phase written elsewhere, one line each (`CLAUDE.md` Stop
step 2; `docs/phase_card.md`). Backfilled 2026-09-24.

- 2026-09-12 · the phase's headline question is answered in the literature (circuits consistent across 70M–2.8B); reframed to the substitution's geometry, invariant 4 first · `p8_scale_ladder/literature-8.md` §1, §3.16
- 2026-09-12 · the 2026-09-10 scan this file cites is superseded; invariants 1, 2 and 6's super-additive half are replication, and no SVD paper covers invariant 5's anti-ordering · §3.16
- 2026-09-16 · `pythia-1b` is no longer untouched by the field: two outside groups measure it on the induction axis, so 1.4b is the cleaner reserved rung; a rule 4 ("externally spent") was proposed, not taken · `p8_scale_ladder/lit-8.md` §3, §3.37
- 2026-12-04 · "The self-repair chain at 70m" (and `PROJECT.md` §3.26) gives `L0H3`'s catalogue ΔNLL as −0.839 ("ablating it improves the readout") without its mode: that is the zero-ish catalogue; under `mean`, the mode §3.15 requires at 70m, it is **+2.744** (`data/analysis/redundancy_catalog_pythia-70m_step16000_mean.json`) · `p7_motifs/draft-P-I5-L0H3.md`

## What is decided

- **The ladder is Pythia only**, by user decision 2026-09-10: the suite is
  already wired into `core/pythia_registry.py`, shares one data order and one
  checkpoint schedule across sizes, and is convenient enough that other families
  are not worth the setup cost right now.
- **Rung policy — explore low, validate high.** 70m and 410m are exploration;
  **1b and 1.4b are reserved** and may not be measured on any induction quantity
  until a prediction naming them is registered.
- **1.4b is NOT to be cleaned up.** It was briefly proposed to delete its
  existing analysis to keep it pristine. Unnecessary: CLAIM-C measured it on
  Phase-1 phenomenology metrics only (`mass_near_1`, `effective_rank`,
  `cluster_membership`, `cluster_count`, `cka_prev`, `fiedler_mean`), none of
  which is an induction quantity, so it is already clean on this phase's axis.
  Deleting it would have cost a registered claim for nothing.
- **P-I7's "not yet measured by this project" is not binding to the letter**
  (user, 2026-09-10) — it was written on a whim and still roughly stands. Under
  the rung policy it is satisfiable on either reserved rung.
- **70m is the training rung** (user, 2026-09-10). It is the only size this box
  can train, so it is also where **activations** and **custom checkpoints** come
  from — if a question needs a checkpoint Pythia never published, 70m is where
  that is affordable. 1b and 1.4b are validation only and are never trained here.

### The fork problem, and the fix that makes a dense axis faithful

**The existing retrain is a fork, not pythia-70m.** Beyond §3.9's
"reachability, not development" caveat, the **dataset batching seeds differ**, so
it is not the trajectory published pythia-70m would have had — it is a sibling
that shares only checkpoint A (step 512). The user's own read, 2026-09-10: the
training "probably needs to be redone."

That splits cleanly into two artifacts, and **both are useful for different
questions**:

| artifact | dense through `(512, 1000]`? | developmental? | good for |
|---|---|---|---|
| published pythia-70m | **no** — same sparse gap as 410m | yes | invariants 1, 2, 4, 5, 6 |
| the existing fork | yes, stride 4 | **no** | invariant 3 only (ordering as an independent draw) |

**A differently-seeded fork is exactly what invariant 3 wants** — cascade
predicts the order reproduces, recruitment predicts the window reproduces and
the order scrambles. So the fork is not damaged goods for that question; it is
the right instrument. It is damaged goods for anything developmental.

**If a dense *and* faithful axis is wanted, the fix is to retrain on Pythia's
published data order** rather than a fresh seed — EleutherAI released the exact
batch ordering, so a continuation from step 512 that replays the true sequence
is a faithful dense interpolation of the published trajectory rather than a
sibling. That is the version worth spending GPU time on. **Do not re-run the
old fork protocol.**

## Literature scan — read before measuring

> **Superseded 2026-09-12 by `p8_scale_ladder/literature-8.md`** (every id
> fetched), then `p8_scale_ladder/lit-8.md` (2026-09-16). The paragraphs below
> are the first, unverified scan; its FWSVD cover for invariant 5 does not hold
> (§3.16).

`archive/docs/literature_scan_2026-09-10.md`. **Leads, not readings**; no paper has been
read and every arXiv id needs verifying. Three of §3.12-V's four headlines are in
populated territory: SVD-ordering-is-a-poor-importance-proxy is **FWSVD, 2022**
(2207.00112); super-additive co-ablation is the **Hydra-effect self-repair
signature** (2307.15771), with 2607.01940 looking structurally like our own
pairwise matrix; and the developmental axis is covered recently by 2502.14010 and
**2606.02378**, the latter across three 1B-class models **including Pythia-1B**.

**Two consequences for this phase.** Do not frame invariants 5 or 6 as novel
phenomena — they are replications, which is still worth doing across a ladder but
is a different claim. And **check what 2606.02378 measured on Pythia-1B before
treating that rung as untouched by the field** — our reserve protects it from
*us*, not from everyone.

The strongest remaining card is methodological: **causally-defined membership
plus the demonstration that structural proxies fail**, and the measured-null
discipline (§3.12-V3, §3.12-V5).

## What is open — in order

1. ~~De-hardcode the architecture constants.~~ **Done 2026-09-11.**
   `tools/run/induction_rank_sweep.py`'s `ov_factors`/`write_ov` now read
   `(d_model, d_head, n_heads)` from `model.config` via a new `arch_dims(model)`
   helper; `truncate` derives them from the factor shapes it is handed instead
   (which also fixes the pre-existing `d_head=64` mismatch
   `induction_qk_sweep.py`'s docstring flagged for its 48-dim static core — see
   that file's inline comment, now stale but left as a paper trail). Propagated
   into the six runners the design doc names: `redundancy_catalog.py`,
   `member_formation_curves.py`, `pairwise_interaction_matrix.py`,
   `member_subspace_geometry.py`, `ambient_budget.py`, `useful_rank.py`.
   Verified against the real pythia-410m cache (matches `PROJECT.md`'s recorded
   numbers to the sequence-count difference) and the full test suite (2839
   passed, 37 skipped, 0 failures).
2. ~~Registry entries~~ for `PYTHIA_70M_REPO` and `PYTHIA_1B_REPO`. **Done
   2026-09-11**, in `core/pythia_registry.py::build_pythia_model_configs`, over
   `PYTHIA_ALL_STEPS` (every published step) for both — unlike 410m/1.4b, which
   carry earlier phases' historical schedules, these two exist for the ladder
   alone and the ladder wants one shared schedule. **Adding 1b is not measuring
   it** — nothing reads the 1b entries until a prediction names that rung.
3. ~~7d's Q1 on pythia-70m~~ — full 48-head causal ablation sweep. **Done
   2026-09-11**, see "Pythia-70m Q1 results" below. `redundancy_catalog.py`
   gained a `--model` flag (default `pythia-410m`, so the existing 410m
   artifact and its filename are untouched) to make this runnable at all.
4. ~~Invariants 2–6 on 70m~~ — **first pass done 2026-09-11**, see below. All
   five remaining runners gained the same `--model` treatment
   `redundancy_catalog.py` got, plus two correctness fixes the multi-rung case
   exposed: `member_formation_curves.py`'s `--pair` and
   `member_subspace_geometry.py`'s `--controls` both defaulted to 410m head
   coordinates that don't exist at 70m's 6 layers (`L7H8`, `L12H15`) — both
   now refuse a mismatched default rather than silently measuring the wrong
   heads or crashing obscurely, and `members()` (shared by all five) now reads
   a model-keyed catalogue instead of always the 410m one. This is a single
   pass, one checkpoint (or the 19-step formation grid for invariants 2/4) —
   not the full per-invariant workup 7d/7e gave 410m.
   **Both rungs are now on one instrument** (`mean`, 8 sequences) for invariants
   2, 4, 5, 6 and the energy leg — see "The matched cross-rung read" below.
5. **Invariant 3 against the dense bracket** — the sister project's cascade
   versus 70m's published-checkpoint ordering. **CANNOT RUN AS WRITTEN, and
   this is a scoping finding, not a to-do.** All six 70m heads cross from noise
   to full effect inside the single published `(512, 1000]` gap, so the
   published trajectory yields a **six-way tie, not an ordering**, and there is
   no second ordering for the fork's cascade to be compared against. It needs a
   second differently-seeded dense fork, or the published-data-order retrain
   `status-8.md`'s fork section describes — **GPU work this box cannot do**.
   Raise it as a scoping decision rather than letting it sit as an open item.
6. **Register what survives, then measure 1b.** Not before. On the evidence so
   far the registrable candidates are invariant 5 (fails, sharply, and now on
   three instruments — both ablation modes and both probes — with its
   anti-ordered half failing too) and the *born-aligned* half of invariant 4
   (holds at both rungs — but **only that half**: see the set-level trajectory
   below, where the *fate* diverges and the current wording covers neither
   ending, so invariant 4 must be reworded before it is registered);
   invariant 6's direction holds and on `freq` holds
   unanimously over every readable 70m cell, though the prev-token × matcher
   cell stays censored; invariant 2 holds but is nearly unfalsifiable as
   stated. **Any
   1b prediction must name mean-ablation** — 1b is 8 heads/layer, 70m's
   exposure, not 410m's.
7. **Not measured, and it is the probe rather than the instrument.** pythia-70m's
   baseline second-copy NLL rises to **14.25 at step 143000**, past uniform
   (10.83): the language prior overrides literal copying on random-token input,
   so late-checkpoint small-model readings may measure that conflict rather than
   induction. `ambient_budget.py`'s docstring promises a `--text` natural-text
   arm and the flag does not exist. Building it is the single cheapest way to
   find out how much of the 70m column survives.

### Invariants 2, 4, 5, 6 — first pass on pythia-70m (2026-09-11, exploratory)

Same six heads throughout (item 3's top-6 by `|dNLL|`, step 16000):
`L2H1, L0H0, L3H6, L3H1, L0H2, L3H5`. `L2H1` is the previous-token partner, not
an induction head itself — included because the catalogue ranks by causal
effect, not role, the same convention 410m's own set used for `L5H2`.

**Invariant 2 (narrow formation window) — replicates, more sharply.**
`member_formation_curves.py --model pythia-70m --pair L2H1,L3H6`, 19 steps.
Every one of the six heads sits at noise (`|dNLL| < 0.007`) through step 512,
then **all six** turn on between step 512 and step 1000 — `L2H1` +0.002 → +7.28,
`L3H6` +0.002 → +5.21, `L3H1` −0.002 → +2.08 — a single-step jump on the
published grid, narrower than 410m's `(512, 2000]` window. Consistent with the
sister project's own dense bracket (`PROJECT.md` §3.9), whose onset at step 620
falls inside this same published gap.

**Invariant 4 (born aligned, then fans out) — replicates in shape, smaller in
degree.** Same run's pair cosine (`L2H1`×`L3H6`): ~0 through step 256 (noise),
**+0.499 already at step 1000** (birth, not a gradual climb from zero), peaks
**+0.777 at step 2000**, then declines to **+0.574 by 143000** — a 26 % loss
from peak, against 410m's 56 % (design-8.md invariant 4, peak at step 5000).
Same shape (aligned at birth, peaks shortly after, partially decoheres), a
smaller and slower fan-out.

**Invariant 5 (low-rank majority, one full-rank exception) — does NOT
replicate.** `useful_rank.py`, step 16000, `--controls 2`:

| head | effect `dNLL` | `r*` (of 64) | control `r*` |
|---|---|---|---|
| `L0H2` | +1.385 | **12** | never |
| `L2H1` | +6.166 | **24** | 48 |
| `L3H6` | +2.150 | **48** | never |
| `L3H1` | +1.889 | **64** | never |
| `L3H5` | +1.248 | **64** | never |
| `L0H0` | +2.701 | **64** | 3 |

410m's set (`status-7e.md`): `r*` = 1, 1, 2, 12, 24, and one exception at 64,
five of six summing to 40 -- comfortably inside one head's budget. 70m's set is
the mirror image: **three of six are full-rank**, and even the two lowest
(12 + 24 = 36) leave nothing to spare once the 48 and two 64s are added — sum
276 against a 64-dim budget. Design-7e's consolidation premise (fold a
low-rank aligned core into one head) would fail at 70m on the usefulness
criterion alone, before energy is even asked. `L0H0`'s own curve is worth a
second look: real recovery goes **as negative as −1.44** at r=8 (a rank-8
truncation is worse than deleting the head outright) before climbing back to
0.96 at r=64 -- a candidate second anti-ordered head, though `--bottom` was
not run so this is not yet the direct measurement `L11H14` got.

**Invariant 5's energy criterion (design-7e's other capacity test) also fails
harder at 70m.** `ambient_budget.py`, step 16000, same six heads: ambient PR
**7.3 of 512**, joint effect needs
**170** dims in its own basis and **357** in ambient ordering for 90% energy,
and only **49.6%** of the joint effect's energy sits in the top-64 ambient
directions. 410m's canonical run (`status-7e.md`, same budget size since
`d_head = 64` at both rungs): **73.2%** (step 16000), **78.0%** (143000). Same
instrument, same absolute budget, `d_head`-matched rungs -- and 70m recovers
two-thirds as much. **DOES NOT FIT**, where 410m's did.

**Invariant 6 (redundancy set structure) — causal route is UNREADABLE here,
not merely negative.** `pairwise_interaction_matrix.py --model pythia-70m
--steps 16000`: baseline NLL 5.73 leaves only 5.1 nats of headroom (410m's is
~10.2), and **13 of 15 cells** land within the ceiling-warn band or past the
uniform ceiling itself (joint NLL up to 12.94 against `ln 50304 = 10.83`).
Checking the two-head arm (`L2H1`+`L3H6`) across the whole 19-step formation
grid confirms it is not a step-16000 accident: joint NLL exceeds the ceiling at
**every** measured step from 1000 through 143000. The naive raw-`dNLL`
interaction sign at 70m (11/15 cells nominally sub-additive) is **exactly**
the manufactured-sub-additivity artifact `PROJECT.md` §3.14.4-D/§3.12-M5
warns about, not a scale finding, and must not be read as one.

The ceiling-immune geometric route (`member_subspace_geometry.py`, same six
heads, three near-median controls `L2H0`/`L4H5`/`L5H2`) gives a real if
smaller-magnitude answer: **centered CKA 0.374 (members) vs 0.205 (null)**,
same direction as 410m's own emphasis that centered CKA is the quantity to
trust (`status-7d.md`: birth-step centered CKA 0.693 vs null 0.128 -- not the
same checkpoint, so not a magnitude comparison, only a directional one). Every
one of the 15 member pairs' `cka_centered` (0.23–0.77) sits above the
three-control-pair floor. **Uncentered CKA does not discriminate** (0.506 vs
0.546) -- the same trap 410m's own status doc names ("quote `cka`/
`cka_centered`, never the unweighted `subspace_*_cos` alone") reproduces
itself at this rung. `coverage_by_others` saturates to 1.000 for every head
including controls, as expected at `d_model = 512` with ~100–190-dim effect
subspaces per head -- unusable here for the same reason it was unusable at
410m.

**Net for the rung policy:** invariant 2 and invariant 4's *shape* replicate;
invariant 5's low-rank majority does NOT -- both its causal (`useful_rank`) and
energy (`ambient_budget`) legs fail harder at 70m than they did at 410m,
where the same design-7e capacity question resolved the other way; invariant 6
needs its ceiling-immune instrument at this scale even at a single checkpoint,
where 410m only needed it inside the formation window. All of this is `n = 1`
per invariant per rung and unregistered -- exactly the case this phase exists
to accumulate before anything here can be adjudicated.

### Pythia-70m Q1 results (2026-09-11, exploratory — not registered)

`redundancy_catalog.py --model pythia-70m --step 16000 --seqs 8`, all 48 heads
(6 layers × 8 heads/layer — pythia-70m's *entire* head count, not a sample).
Step 16000 matches 410m's own Q1 default exactly, and is well past the sister
project's located onset (`PROJECT.md` §3.9: PMS crosses 0.10 at step 620, on a
72-step-per-4-checkpoint bracket that ends at 852) — a fair "settled, not mid-
formation" comparison point. Full row data:
`data/analysis/redundancy_catalog_pythia-70m_step16000.json`.

**Median +0.0156, not +0.001.** > **SUPERSEDED the same day — see "The
ablation-mode A/B" below. The +0.05 comparison in this paragraph imports a bar
`design-8.md` forbids transferring across rungs, and it reverses when the
count is taken against each rung's own bulk instead.**
410m's Q1 (`PROJECT.md` §3.12-Q/T) found the
median head moves `ΔNLL` by ~0.001 of 384; here the median is **16x larger**
against a head count 8x smaller. 19/48 heads (40%) clear +0.05, against 410m's
handful of 384 (~1-3%). **Invariant 1's heavy tail is present but far less
extreme** — at 70m, mattering-at-all is closer to the rule than the exception.
Whether that is a real scale effect or an artifact of 70m having 8x fewer
heads to spread the same induction computation over is not decidable from one
rung; it is exactly the question the ladder exists to ask, and this is the
first data point.

**Large NEGATIVE effects, more of them than 410m's.** > **SUPERSEDED — these
are mostly zero-ablation artifacts. Under mean-ablation `L0H6` goes −3.34 →
−0.22 and `L0H5` −2.81 → −0.06. The paragraph below argues explicitly against
dismissing them, and was wrong to.**
16/48 heads (33%) clear
−0.05 (410m has isolated anti-copiers, `L2H10`/`L9H8`, `PROJECT.md` §3.14.3
M4/§3.12). Layer 0 is where they concentrate: `L0H4` −1.74, `L0H5` −2.81,
`L0H6` −3.34 (the single largest-magnitude effect of any sign), `L0H7` −2.03.
Ablating these heads makes the second-copy prediction *easier*, which is a
real finding to carry into invariant 6 (redundancy-set direction-coupling) —
it should not be waved off as noise; `−3.34` is far outside anything readable
as a null at 8 sequences.

> **Role labels below are the sister project's (PMS), not this project's.**
> On attention (2026-09-13, "The self-repair chain at 70m") `L3H6`'s induction
> score is 0.009 at steps 16000 and 143000; 70m's only strong same-token
> matcher is `L0H3`, in layer 0 (`data/analysis/prev_token_profile_pythia-70m.json`,
> `wide`). Do not cite this table for "70m's matcher".

**Independent cross-validation of the sister project's cascade — unprompted,
different method entirely.** The sister project (`PROJECT.md` §3.9-A) located
`L3H6` as pythia-70m's induction head and `L2H1` as its previous-token partner
via PMS onset tracking on a differently-seeded retrain fork. This causal
ablation sweep, on the **published** checkpoint, at a **later** step, with a
**different instrument** (`ΔNLL`, not PMS), ranks:

| head | this sweep's `ΔNLL` (rank) | sister project's role |
|---|---|---|
| `L2H1` | **+6.17 (1st of 48)** | previous-token partner |
| `L3H6` | **+2.15 (3rd)** | induction head (cascade position 1, PMS onset 640) |
| `L3H1` | +1.89 (4th) | cascade position 2 (onset 652) |
| `L3H5` | +1.25 (6th) | cascade position 6 (onset 832) |
| `L3H0` | +0.64 (12th) | cascade position 5 (onset 760) |
| `L4H7` | +0.12 | cascade position 4 (onset 724) |
| `L4H6` | below +0.05 print threshold, see json | cascade position 3 (onset 696) |

All six cascade heads and the previous-token partner land in the causally
meaningful region at a checkpoint 15,148 steps after the onset bracket ends,
on the actual published trajectory rather than the reachability fork. This is
independent agreement, not a repeated measurement — worth citing as such, but
it is one model's worth of it (`n = 1` for the cross-validation itself) and
carries no p-value. **The causal-effect ordering at step 16000 does NOT match
the PMS onset order** (`L2H1`/`L3H6` swap to top by causal effect while
`L3H6` was PMS-first; `L4H6`/`L4H7` fall from mid-cascade to near-null) — which
is itself invariant-3-relevant: onset order and later causal-effect order are
already dissociating within a single model, before any cross-model ordering
question is asked. `L0H0` (+2.70, 2nd overall) is causally prominent and
appears in neither the cascade nor the previous-token role — unexplained,
flagged rather than investigated further here.

**Undecided and needing a human call, recorded rather than drifted into:**
whether P-I7 is adjudicated on 70m *before* exploration touches it, or 70m goes
to exploration and P-I7 moves to 1b. Either is consistent with the rung policy.

## Inputs this phase depends on

| what | where | note |
|---|---|---|
| 410m results | `p7d_redundancy/status-7d.md`, `p7e_consolidation/status-7e.md`, `PROJECT.md` §3.12-V | the baseline all six invariants are drawn from |
| 70m dense bracket | `/var/home/iron/Desktop/lora_ind/data/retrain/cb25e3f6c2185c1e/` | 67 GB local, 249 checkpoints, stride 4 |
| 70m cascade re-probe | `data/reprobe_merged.json` on `origin/main` of the sister repo | 82/82, all 48 heads, `n_eval=512` |
| the sister project | `git@github.com:ZachData/Lora_inductionhead.git` | **upstream, stays separate** — §3.9-A |

**The 70m bracket is `reachability, not development`** — Adam cold-starts at step
512, so it diverges from published pythia-70m from the first step. It is an
independent draw of an *ordering*; it is not pythia-70m's trajectory. Published
70m and the retrain bracket are **two different artifacts** and must be labelled
as such in every result.

### The ablation-mode A/B (2026-09-11) — **how much of the above survives**

Run because zero-ablation puts the residual stream off-distribution, and one
head is **1/8** of a pythia-70m layer against **1/16** at 410m, so the
off-distribution component of `ΔNLL` cannot cancel in a cross-rung comparison.
`redundancy_catalog.py --ablation {ov,zero,mean}`; instrument in
`induction_rank_sweep.ablate_heads`; statistics in `compare_rungs.py`
(participation ratio, Gini, top-k share, own-bulk count — all threshold-free,
because `design-8.md` forbids importing a bar across rungs and the first
write-up imported one anyway).

**Two instrument facts, both checked rather than assumed.** `write_ov`'s
zero-factor path zeroes `W_V`'s *weight* and leaves its *bias*, so the head
goes on writing a constant — 0.1007 at every position at 70m `L3H6` against an
unablated 2.1–3.2. It is therefore a **bias-ablation, not a zero-ablation**,
and every 7d/7e/8 number to date is one. It is also **immaterial**: true
zero-ablation via the activation hook reproduces the `ov` path's NLL
*bitwise*. Separately, the de-hardcoding refactor reproduces the stored 410m
catalogue bitwise on spot-checked heads (`L5H2` +1.966230, `L7H8` +1.018922,
`L11H14` +0.189625), so the historical artifact is a valid matched arm.

| rung | mode | median | PR | PR/n | gini | top-5 share | > own bulk |
|---|---|---|---|---|---|---|---|
| 70m | `ov` | +0.01557 | 5.05 | 0.105 | 0.677 | 0.465 | 8/48 |
| 70m | `mean` | +0.01953 | **2.12** | 0.044 | 0.779 | 0.659 | 7/48 |
| 410m | `ov` | +0.00107 | 1.71 | 0.004 | 0.828 | 0.567 | 60/384 |
| 410m | `mean` | +0.00091 | **1.47** | 0.004 | 0.859 | 0.592 | 58/384 |

**The mode sensitivity is itself scale-dependent, which is the finding.** 410m
barely moves (PR 1.71 → 1.47, same five top heads). 70m moves a lot (PR
5.05 → 2.12, Gini 0.677 → 0.779) **and its top-5 changes identity**: `L0H6`,
`L0H5`, `L0H0`, `L1H4` drop out and the cascade heads `L3H1`, `L3H6`, `L3H5`
come in. Zero-ablation was surfacing layer-0 heads whose apparent importance is
off-distribution response, and hiding the real induction set behind them.

**What that does to the three Q1 claims.** (a) The layer-0 negatives are
artifacts — `L0H6` −3.34 → −0.22, `L0H5` −2.81 → −0.06 — and the paragraph
above arguing they were not noise is withdrawn. (b) `L0H0`, flagged there as
causally prominent and unexplained, is +2.70 → **+0.27**: ~90 % was artifact,
and the anomaly dissolves rather than needing a mechanism. (c) The "far less
extreme heavy tail" claim half-survives: the median ratio falls 49.1x → 27.5x
and the Gini gap 0.151 → 0.080, so roughly half the apparent difference was
the instrument.

**And read absolutely, invariant 1 replicates better than the first pass
said.** Invariant 1 claims a *shape* — "a heavy tail with an identifiable end,
not the count". Under mean-ablation both rungs concentrate their effect into
**2.12 (70m) and 1.47 (410m) effective heads**, out of 48 and 384 respectively.
The *fraction* differs 11x; the *effective count* is the same small number at
both scales, which is what the invariant actually asserts. The count of heads
clearing each rung's own bulk agrees: **14.6–16.7 % at 70m, 15.1–15.6 % at
410m** — indistinguishable, against the 40 %-vs-1–3 % the imported bar produced.

**Forward-looking, and it bears on a reserved rung.** `pythia-1b` is 16 layers
× **8 heads/layer** (`design-8.md`), the same 1/8 exposure as 70m — so it
inherits 70m's vulnerability to this artifact, not 410m's robustness. Any
prediction registered against 1b should name **mean-ablation**, or it will
spend the rung on an instrument this A/B has already shown to distort at that
head count.

### Invariants 2/4/5/6 re-read under mean-ablation (2026-09-11)

All five runners now carry `--ablation`, and `head_means` takes the means on a
**clean** pass so a multi-head arm cannot depend on layer order (checked: the
joint arm is identical forward and reversed; taken in-pass it differed by 0.17
nats). Single-head arms are unchanged by the precomputation, as they should be
(gap 1e-8). Every re-read below is 70m, step 16000, 8 sequences.

**Invariant 2 (narrow window) — unchanged, replicates.** All six heads still sit
at `|dNLL| < 0.02` through step 512 and turn on together by step 1000 (`L2H1`
+7.25, `L3H6` +5.01, `L3H1` +2.00). The onset location is an ablation-mode
invariant, as expected — the mode changes effect *size*, not when effect exists.

**Invariant 4 (born aligned, then fans out) — replicates BETTER than the `ov`
read suggested.** Pair cosine (`L2H1`×`L3H6`):

| step | 512 | 1000 | 2000 | 4000 | 8000 | 16000 | 32000 | 143000 |
|---|---|---|---|---|---|---|---|---|
| `ov` | 0.041 | 0.499 | **0.777** | 0.713 | 0.611 | 0.497 | 0.172 | 0.574 |
| `mean` | 0.041 | **0.934** | 0.928 | 0.897 | 0.793 | 0.709 | 0.682 | 0.685 |

Under `mean` the peak is **at birth** and the decline is orderly — 0.934 → 0.685,
a 27 % fan-out — against 410m's birth-pair rank-1 cosine **0.857** and 56 %
fan-out (`status-7d.md`). The `ov` read's wrinkle, a climb to a later peak at
step 2000, was instrument noise. "There is no private-subspace phase" holds at
this rung too.

**Invariant 5 (low-rank majority) — still fails, and slightly harder.** The
denominator logic runs the opposite way to what I first wrote: `mean` gives a
*smaller* `d0`, so `recovery = 1 - dNLL(r)/d0` falls and `r*` **rises**.

| head | `ov` effect | `ov` `r*` | `mean` effect | `mean` `r*` | control |
|---|---|---|---|---|---|
| `L2H1` | +6.166 | 24 | +5.970 | 24 | 48 |
| `L3H6` | +2.150 | 48 | +1.268 | **64** | never |
| `L3H1` | +1.889 | 64 | +2.070 | 64 | never |
| `L3H5` | +1.248 | 64 | +1.124 | 64 | never |
| `L0H0` | +2.701 | 64 | +0.273 | — | 24 |
| `L0H2` | +1.385 | 12 | −0.264 | — | 1 |

Restricted to the four heads still above noise under `mean`, `r*` is
**24, 64, 64, 64** against 410m's **1, 1, 2, 12, 24** plus one exception at 64.
The invariant does not replicate, under either mode.

**Instrument limit found in doing this, and it is the reason for the two
dashes.** `useful_rank`'s `r = 64` row carries a known float32 refactorisation
residue (`__doc__`: ~1.7e-4 at 410m, but −0.147 for 70m `L0H2`). That is
harmless while `|d0|` is large and fatal once `mean` shrinks `d0` to the same
order — `L0H2`'s residue is 56 % of its own denominator, so `recovery` never
approaches 1 and `r*` is not meaningful. **`useful_rank` needs `|d0| >>` the
full-rank residue**, and mean-ablation and that requirement pull against each
other. `L0H0`/`L0H2` are below the geometry runner's noise floor under `mean`
anyway, so nothing is lost here — but at a rung where a real member has a small
effect this would silently produce a garbage `r*`.

**Invariant 6 — partially RESCUED, and the sign flips to agree with 410m.**
Ceiling-contaminated cells fall **13/15 → 7/15**; all five cells involving
`L2H1` stay censored, because that head alone (+5.97 on a 5.73 baseline) exhausts
the headroom regardless of mode. Among the **8 readable** cells: 5 super-additive,
2 sub, 1 ~0. Over the whole matrix the count goes 4/15 super under `ov` to
**8/15 under `mean`**. The earlier "11/15 sub-additive at 70m" — which I was
careful not to call a scale finding — was indeed the manufactured
sub-additivity of §3.12-M5, and **the direction now matches 410m's 44/45
super-additive** rather than inverting it. Ratios are mild (0.99–1.16) against
410m's headline 2.2x, but 410m's headline pair is prev-token × matcher and
70m's analogue (`L2H1`×`L3H6`) is exactly the pair that stays censored, so the
direct comparison is still not available.

**Geometry — survives, weaker.** Centered CKA members vs null goes 0.374/0.205
(`ov`) to **0.232/0.174** (`mean`): the gap narrows from 0.169 to 0.058 but keeps
its sign. Subspace cosine 0.746 vs null 0.556. Union ratio over formed members
0.361 vs null 0.654. `L0H0` and `L0H2` now both fall below the noise floor, so
the formed set is four heads, not five.

**Energy leg — conclusion unchanged.** Joint effect energy inside the top-64
ambient directions: **0.556** under `mean` (0.496 under `ov`), against 410m's
**0.732**. Still `DOES NOT FIT`; 70m still fits materially less than 410m into
the same absolute budget at the same `d_head`.

**Net.** Of the four invariants re-read, the instrument changed one conclusion
(6, from unreadable-and-apparently-inverted to partially readable and agreeing
with 410m), strengthened one (4), left one intact (2), and left the failure of
invariant 5 standing slightly harder. The mode is not a detail at this rung.

### The matched cross-rung read (2026-09-11) — **both rungs, one instrument**

The section above compared 70m under `mean` against 410m numbers taken under
`ov` at 16 sequences. That is two confounds stacked on the comparison the phase
exists to make, so 410m was re-run under `mean` at **8 sequences**, same rank
grid, same six canonical members (`status-7e.md`'s set, which is also the
catalogue's own top six). Everything below is now one instrument at both rungs.

**410m is mode-invariant, which is the premise the rest rests on.** `r*` under
`mean` reproduces the canonical `ov` values for five of six heads
(`L7H8` 1, `L12H5` 1, `L8H9` 2, `L5H2` 12, `L11H14` 64; only `L8H6` moves,
24 → 32). Ambient top-64 energy is **0.729** against the canonical 0.732. The
`L5H2`×`L7H8` interaction ratio is **2.22**, reproducing §3.12-S's "joint 2.2x
the parts-sum". So the 410m body of work is not an artifact of its ablation
mode, and the 70m/410m differences below are about the rungs.

> **Updated 2026-09-12** — the two 70m rows marked † were re-read on the `freq`
> probe (see the section below) and both moved. The `wide` values are kept here
> because 410m's column is on `wide`; the `freq` values are the better estimate
> of 70m and are given beside them.

| | pythia-70m | pythia-410m |
|---|---|---|
| **invariant 5** — `r*` of members | **24, 64, 64, 64** (4 above noise) — unchanged on `freq` | **1, 1, 2, 12, 32, 64** |
| sum of the low-rank majority | 216, no majority to sum | **48, inside one head's 64** |
| **invariant 5** — anti-ordered member | **none** (`L3H1` is *unordered*, not anti-) † | **`L11H14`**, bottom > random > top 11/11 |
| **invariant 6** — super-additive cells | 8/15 (5 of the 8 readable); on `freq` **8/15, and 0 of 10 readable are sub** † | **12/15** |
| ceiling-censored cells | **7/15**; on `freq` **5/15**, all of them the `L2H1` row † | **0/15** |
| **invariant 6** — centered CKA, members vs null | 0.232 / 0.174 (gap 0.058) | **0.552 / 0.246** (gap 0.306) |
| **energy leg** — joint energy in ambient top-64 | 0.556 | **0.729** |
| ambient participation ratio | 7.3 of 512 | 20.3 of 1024 |

**Invariant 5 does not replicate, now on a matched comparison.** 410m keeps five
of six members at `r* <= 12` summing to **48**, still inside one head's 64-dim
budget — `design-7e.md`'s consolidation premise survives mean-ablation at 410m.
70m has no low-rank majority to consolidate: three of its four above-noise heads
need the full 64. This was the strongest claim of the first pass and it is the
one that survives every check applied to it.

**Invariant 6's direction replicates; its strength does not.** Both rungs lean
super-additive under the same instrument, so 70m's earlier apparent inversion is
closed out as instrument. But 410m shows it on a clean matrix (0/15 censored,
12/15 super) where 70m shows it on half a matrix (7/15 censored). The
censorship asymmetry is now quantified rather than asserted: at 8 sequences and
step 16000, 410m has ~10.2 nats of headroom and 70m ~5.1, and 70m's per-head
effects are the larger of the two in absolute nats.

**The geometric leg separates the rungs more sharply than the causal one.**
Centered CKA member-vs-null gap is **0.306 at 410m against 0.058 at 70m** — a
five-fold difference in how distinguishable the members are from near-median
controls. Note the unweighted `subspace_mean_cos` gap runs the *other* way
(70m 0.190, 410m 0.087), which is exactly the trap `status-7d.md` names when it
says to quote `cka`/`cka_centered` and never the unweighted cosine alone. Read
on the quantity 7d says to trust, 70m's set is much closer to its own null.

`L11H14`'s signature also survives the mode change: participation ratio **60.4**
against 10.9–31.8 for every other member, still the 3–4x-higher-dimensional
outlier `status-7d.md` singled out.

**Invariants 2 and 4 matched too (2026-09-11).** 410m formation curves re-run
under `mean` at 8 sequences. **The `--pair` default had to change to read this
at all**, and the reason is §3.12-V5's changing-membership hazard biting live:
at step 1000 the formed heads are `L5H2` (+5.01) and **`L11H14`** (+3.53) while
`L7H8` is still at −0.01, so the default `L5H2`×`L7H8` cosine there (−0.334) is
taken between a formed head and one that does not exist yet. `status-7d.md`
already used the *extant* pair; re-run on `L5H2`×`L11H14` it reads:

| step | 512 | 1000 | 2000 | 16000 | 143000 |
|---|---|---|---|---|---|
| 410m `mean` | 0.233 | **0.888** | 0.887 | 0.340 | **−0.009** |
| 410m canonical `ov` (`status-7d.md`) | — | 0.857 | — | 0.344 | 0.004 |
| 70m `mean` (`L2H1`×`L3H6`) | 0.041 | **0.934** | 0.928 | 0.709 | **0.685** |

Mode-invariance holds here too — 410m's `mean` trajectory reproduces its
canonical `ov` one to within 0.03 at every shared step.

**Invariant 2 replicates at both rungs, and 410m reproduces its own "five of
six" shape.** At step 2000 five members carry effect (`L5H2` +8.08, `L11H14`
+2.31, `L12H5` +0.69, `L8H6` +0.30, `L8H9` +0.15) and `L7H8` does not (−0.03),
forming only later — exactly `design-8.md`'s "five of six inside `(512, 2000]`".
70m's window is the narrower of the two: everything above noise arrives by 1000.

**Invariant 4 splits in half, and only one half replicates.** *Born aligned*
replicates cleanly — 0.888 at 410m against 0.934 at 70m, both at birth, neither
with a private-subspace phase. *Then fans out* does **not**: 410m decoheres to
**−0.009**, complete orthogonality, while holding interaction +1.65 at 16000 and
+0.88 at 143000 (`status-7d.md`'s "redundancy survives the separation, routed
through downstream computation" — reproduced under `mean`). 70m never separates:
0.934 → 0.685, a 27 % loss where 410m loses everything. The first pass called
this "same shape, smaller degree"; on the matched instrument it is better read
as **the same birth and a different fate**.

**One hedge on the 70m end of that row** — chased down below, and it is larger
than a hedge.

### The probe, not the model: 70m's late-checkpoint collapse is the token distribution (2026-09-11)

pythia-70m's baseline second-copy NLL reaches **14.25 at step 143000**, past
uniform (`ln 50304 = 10.83`). `probe_distribution.py` separates the candidate
explanations. **It is not a broken load** — natural-text NLL is 3.85 (70m@16000),
3.68 (70m@143000) and 2.74 (410m@143000), so all three checkpoints are healthy
language models, and 70m is *better* at English at 143000 than at 16000.

**First-copy NLL is above the ceiling at every rung** — 13.48, 13.46, 12.57
median, true-token median rank ~23000 of 50304. Uniform-random ids from
`[1000, 40000)` are so far out of distribution that every model orders them
near-randomly. That is the *baseline* on this probe, not an induction failure,
and the second-copy number inherits it.

Three arms, same length and repetition structure, induction window only:

| model / step | arm | ind. median NLL | top-1 | median rank | ICL gap (median) |
|---|---|---|---|---|---|
| 70m @ 16000 | `wide` U[1000,40000) | 4.769 | 0.366 | 8 | 8.71 |
| 70m @ 16000 | `freq` U[1000,5000) | 1.475 | 0.742 | 1 | 10.35 |
| 70m @ 16000 | `text` repeated prose | 0.009 | **0.992** | 1 | 1.70 |
| 70m @ 143000 | `wide` | 9.699 | 0.242 | **1305** | 3.76 |
| 70m @ 143000 | `freq` | 1.428 | 0.668 | 1 | 10.41 |
| 70m @ 143000 | `text` | 0.020 | **0.992** | 1 | 1.79 |
| 410m @ 143000 | `wide` | 0.085 | 0.954 | 1 | 12.49 |
| 410m @ 143000 | `text` | 0.004 | 0.989 | 1 | 0.99 |

**On repeated natural text, 70m at step 143000 copies at 99.2 % top-1 — identical
to its own step-16000 number and to 410m's.** Induction is completely intact.
The collapse exists only on the arm where the prior most strongly disagrees with
copying, and it deepens as the prior strengthens with training: `wide` top-1
falls 0.366 → 0.242 and median rank 8 → 1305 between 16000 and 143000, while
`text` does not move at all. **410m is nearly arm-independent** (0.954 / 0.963 /
0.989) — it has the capacity to model language *and* copy arbitrary tokens; 70m
has to trade off, and by 143000 the prior has won on the OOD arm.

**§3.13 again, and harder than anywhere it has bitten so far.** At 70m@143000
`wide` the mean is 14.25 against a median of 9.699, and on `freq` the mean is
8.097 against a median of **1.428** — a factor of 5.7 between mean and median on
the same rows. 43 % of `wide` positions sit above the ceiling and drag the mean
past it while the median position is *better* than uniform. The "worse than
chance" headline is a mean artifact on a heavy-tailed distribution.

**What this costs the phase — tested, and the answer is less than feared.** The
obvious casualty was 70m's end-of-training column in the invariant-4 table
above, whose 0.685 would have to be read as "the pair stays aligned in a regime
where the readout is degenerate". So it was re-measured on `freq`, where that
checkpoint is **not** degenerate — baseline NLL **8.13**, below the ceiling,
against `wide`'s 14.25. Prediction stated before running: if the "never
separates" result were a probe artifact, the late cosine should fall toward
410m's decoherence.

| step | 1000 | 2000 | 16000 | 143000 |
|---|---|---|---|---|
| 70m `mean`, `wide` | 0.934 | 0.928 | 0.709 | **0.685** |
| 70m `mean`, `freq` | 0.936 | 0.951 | 0.559 | **0.750** |
| 410m `mean`, `wide` | 0.888 | 0.887 | 0.340 | **−0.009** |

**The prediction is falsified and the finding survives.** On a probe where the
readout is sound, 70m's pair still sits at 0.750 at the end of training — if
anything *higher* than on `wide`. Invariant 4's second half genuinely does not
replicate: 410m decoheres to orthogonality and 70m does not, and that is a
property of the rungs, not of the probe. Step 16000 moves more (0.709 → 0.559)
than the endpoint does, so there is real probe sensitivity in the middle of the
trajectory — but none of it in the direction that would explain the result away.

The scope limit still stands for anything else read on `wide` at a small model's
late checkpoints; it simply does not happen to bite this particular claim. It
does **not** touch step 16000 on `wide` either (top-1 0.366, median rank 8), nor
anything at 410m.

**What to do about it, in order of cost.** `freq` (ids from `[1000, 5000)`) keeps
almost all of the induction dynamic range — ICL median gap **10.41** against
`wide`'s 3.76 at 70m@143000 — while cutting above-ceiling positions from 42 % to
8 %. It is a one-constant change to `VOCAB_HI` and is strictly the better probe
on this evidence. It must be an **added arm, not a replacement**: every existing
number in 7d/7e/8 is on `wide`, and swapping the constant would silently
invalidate the comparison. `text` is the honest in-distribution control and is
the arm `ambient_budget.py`'s docstring has promised as `--text` all along;
its drawback is little headroom (ICL gap 1.7–1.8), which is why the random
probe exists in the first place.

### Invariants 5 and 6 on the `freq` probe (2026-09-12) — **the ceiling was the instrument, and both readings change**

The matched read above left two holes, both of them the ceiling: invariant 6's
70m matrix had **7 of 15 cells censored** under `mean`, and invariant 5's `r*`
rested on a `d0` the `useful_rank` float32 residue was eating. `--probe freq`
(ids from `[1000, 5000)`) is the handle on both — it drops 70m's step-16000
baseline NLL from **5.73 to 2.67**, buying headroom **5.10 → 8.15 nats**.
`--probe` was ported to `pairwise_interaction_matrix.py` and `useful_rank.py`
to run this; `wide` stays the default and no existing number moves.

**Invariant 6 — the readable matrix is now unanimous, and `wide` was hiding the
three biggest cells in it.**

| | `mean`/`wide` | `mean`/`freq` |
|---|---|---|
| baseline NLL / headroom | 5.73 / 5.10 | **2.67 / 8.15** |
| censored cells | 7/15 | **5/15** |
| readable: super / sub / ~0 | 5 / **2** / 1 | **8 / 0 / 2** |

**Not one readable cell is sub-additive.** The two that were sub under `wide`
(`L3H1`×`L0H0` −0.035, `L0H0`×`L0H2` −0.067) both involve heads that sit below
noise under `mean`, and on `freq` they read +0.025 and +0.0007. The `wide`
read also produced a `ratio_joint_to_parts` of **−6.39** on `L0H0`×`L0H2` — a
near-zero denominator, not a measurement, and a reminder that the ratio column
is unreadable wherever `parts_sum ≈ 0`.

**And the three largest interactions in the matrix were censored under `wide`**:
`L3H1`×`L3H5` **+0.793**, `L3H6`×`L3H1` **+0.736**, `L3H6`×`L3H5` **+0.671**,
at ratios **1.23–1.31**. These are the three layer-3 cascade heads against each
other. Every cell pairing one of them with a below-noise layer-0 head sits at
+0.001–0.13. So 70m's readable matrix has **block structure** — a mutually
super-additive layer-3 core — where 410m's had none. Read only on the four
heads above noise under `mean`, the three member×member cells are all
super-additive, which is invariant 6's direction replicating on 70m's own
members for the first time.

**Still censored, and it is one head.** All five remaining cells are the `L2H1`
row: at **+6.88** on a 2.67 baseline it exhausts any headroom `freq` buys, so
`L2H1`×`L3H6` — the relay × top-member pair, in the position of 410m's headline
prev-token × matcher pair, though `L3H6` is not a matcher (see "The self-repair
chain at 70m") — **remains unmeasurable at raw `dNLL` at this rung**. That is not a probe
choice left to make; it needs §3.12-M's graded readout.

**Invariant 5 — `r*` is probe-invariant, so the failure survives a third
check.** Four above-noise members, `r*` = **24, 64, 64, 64** on `freq`,
*identical* to the `mean`/`wide` values, against 410m's 1, 1, 2, 12, 32, 64.
The float32 residue is also better conditioned (`L3H1` −6.6e-03, `L3H5`
−3.2e-03 full-rank, against −0.147 for `L0H2` under `wide`), so the negative is
not a denominator artifact. Invariant 5 does not replicate under either mode or
either probe.

**The anti-ordered half of invariant 5 also fails, and `status-8.md`'s own
candidate was the wrong head.** The first pass nominated `L0H0` as "a candidate
second anti-ordered head, though `--bottom` was not run". Under `mean` `L0H0`'s
`d0` is **−0.09**, so its recovery fractions are unconditioned garbage (values
of +63.7 against a control of +31.9) — it is not evidence of anything. The real
candidate is **`L3H1`**, which sits below its matched-norm control at **11 of
11 ranks** on both probes, which is how `L11H14` first announced itself.

`--bottom` settles it, and the answer is no:

| head | top-`r` best | bottom-`r` beats random | bottom beats top | class |
|---|---|---|---|---|
| `L2H1` | 11/11 | 0/11 | 0/11 | gain-ordered |
| `L3H6` | 11/11 | 0/11 | 0/11 | gain-ordered |
| **`L3H1`** | **1/11** | **0/11** | 6/11 | **unordered** |
| `L11H14` (410m) | 0/11 | 11/11 | 11/11 | anti-ordered |

`L3H1`'s top and bottom curves coincide (r=8: +0.239 vs +0.238; r=24: +0.538 vs
+0.485) and a matched-random subspace beats both. **That is a third class, not
a second `L11H14`**: the SVD basis carries *no* usefulness ordering rather than
a reversed one. *Margin caveat — `--controls 2`, and top-vs-random differs by
only 0.02–0.08, so "top loses to random" is the weak half. The half that kills
the anti-ordering hypothesis is **bottom beats random 0/11**, which is not
marginal: for `L3H6` and `L2H1` bottom is worst at every rank by 0.2–0.9.*

**Net: invariant 5 fails at 70m on both halves.** No low-rank majority, and no
anti-ordered member. `L11H14` stays a **pythia-410m singleton** — which
strengthens §3.16's reading that invariant 5 is a 410m property rather than an
induction one, and it is now the *sharpest* form of that negative rather than
the softest.
### Invariant 4 as a set-level trajectory, both rungs (2026-09-12) — **the load-bearing card, and it needed correcting**

`literature-8.md` §7 says to sequence invariant 4 first because it is the only
card that is both unclaimed and replicates. Its evidence, until now, was **one
pair per rung** from `member_formation_curves.py` — while the set-level
instrument (`member_subspace_geometry.py`) had a 13-step trajectory at 410m on
the **superseded `ov` mode** and a **single checkpoint** everywhere else. So:
both rungs, `mean`, on the matched grid, 8 seqs.

**A cache constraint that shapes every cross-rung trajectory, and was not
written down.** The two rungs' locally cached checkpoint grids differ — 410m
carries earlier phases' log-spaced fills (**3000, 5000, 7000, 9000, 54000**),
70m carries the 19-step behavioural grid and **64000**, and neither has the
other's. `HF_HUB_OFFLINE=1` turns a missing revision into a mid-run `OSError`,
which is how this was found. **The intersection is `256, 512, 1000, 2000,
4000, 8000, 16000, 32000, 143000`** and that is the only grid on which a
cross-rung trajectory is matched.

**410m is mode-invariant on the published statistic.** The fixed-15-pair rank-1
mean peaks at **+0.753** and ends at **+0.327** (57 % loss) under `mean`,
against `status-7d.md`'s canonical `ov` **+0.744 → +0.327** (56 %). The
endpoint reproduces to three decimals. **The number `design-8.md` states
invariant 4 on is safe.**

**But that statistic averages two populations that do opposite things.**
Splitting 410m's set on `L11H14` — singled out by four independent
`status-7d.md` measurements *and* 7e's anti-ordering, all before this
trajectory existed, so this is not a post-hoc split:

| step | core (5 heads, no `L11H14`) | `L11H14`'s pairs | null CKAc |
|---|---|---|---|
| 1000 | — (n=0) | **+0.888** (n=1) | +0.156 |
| 4000 | **+0.903** (n=10) | +0.303 (n=5) | +0.216 |
| 16000 | +0.814 (n=10) | +0.136 (n=5) | +0.246 |
| 32000 | +0.766 (n=6) | +0.059 (n=4) | +0.225 |
| 143000 | **+0.751** (n=3) | **−0.099** (n=3) | +0.179 |

**410m's "fan-out" is one head leaving a locked core**, not the set spreading.
At the endpoint **all five of `L11H14`'s pairs are the bottom five of fifteen**;
every other pair is ≥ +0.201. The core loses 17 % of its peak over 139,000
steps; `L11H14` crosses zero between 32000 and 54000.

**And the two instruments disagree about `L11H14`, which is the §3.13 rule
paying off.** Its **rank-1 mean-delta cosine** inverts to −0.099, but its
**centered CKA** ends at **+0.317 against a measured null of +0.179** — still
clearly above chance. So `L11H14`'s *mean write direction* anti-aligns with the
set while its *effect subspace* keeps real overlap. That is consistent with its
participation ratio of ~60 against everyone else's 8–28: a rank-1 summary is a
poor instrument for that head specifically. **"`L11H14` goes orthogonal" is a
statement about mean direction only, and must be written that way.**

**`status-8.md`'s own "70m never separates" was a single-pair artifact, and
this section withdraws it.** That conclusion rested on `L2H1`×`L3H6`, which
turns out to be **70m's most-aligned pair at every late checkpoint**. On the
set-level core (the four layer-2/3 cascade heads; `L0H0`/`L0H2` excluded as the
layer-0 heads the ablation A/B above already identified as zero-ablation
artifacts):

| step | 70m core, `freq` | 70m `L2H1`×`L3H6` alone | 410m core |
|---|---|---|---|
| 1000 | **+0.922** (n=3) | +0.936 | — |
| 4000 | +0.524 (n=6) | +0.884 | +0.903 (n=10) |
| 16000 | **+0.321** (n=6) | +0.559 | +0.814 (n=10) |
| 32000 | +0.302 (n=6) | +0.548 | +0.766 (n=6) |

At step 16000 70m's core sits at **+0.321 against 410m's +0.814**. On the
set-level instrument **70m separates *more* than 410m**, which is the opposite
of what the single pair said.

**A third state the invariant does not have a name for: 70m RE-COHERES.**

| step | 8000 | 16000 | 32000 | **64000** | 143000 |
|---|---|---|---|---|---|
| 70m core rank-1 (`freq`) | +0.468 | +0.321 | **+0.302** | **+0.580** | **+0.611** |
| 70m core CKAc (`freq`) | +0.402 | +0.385 | +0.365 | +0.502 | +0.473 |
| mean delta norm | 319 | 315 | 349 | — | **575** |

The minimum is at step 32000 and the recovery is **complete by 64000**. It is
**all six core pairs**, not one (`L2H1`×`L3H1` 0.227 → 0.711, `L3H6`×`L3H1`
0.217 → 0.741, the smallest mover 0.479 → 0.533), and delta norms *grow*
through it, so it is not a shrinking-signal artifact. **410m does the opposite
over the same interval** — monotone decline to the end.

**Checked against the probe, because 70m's endpoint on `wide` is the degenerate
regime.** `wide` reads the 143000 core at +0.535/CKAc +0.703; `freq`, where the
baseline NLL is **8.13** against `wide`'s 14.25 and the ceiling's 10.83, reads
+0.611/+0.473. The two probes disagree on magnitude and **agree on the
direction and the timing**, so the re-coherence is a property of the rung, not
of the readout — the same verdict, on the same axis, that the single-pair
version of this check reached above.

**Net for invariant 4.** *Born aligned* replicates at both rungs and is the
solid half (+0.888 at 410m, +0.922 at 70m, both at step 1000, neither with a
private-subspace phase). *Then fans out* replicates at both rungs — **more** at
70m, once measured on the set rather than one pair. What does **not** replicate
is the **fate**: 410m's set ends with a locked core and one inverted defector,
70m's ends re-cohered. The invariant as `design-8.md` words it stops at the
fan-out and has no room for either ending, so **it needs rewording before it is
registered** — and rewording it is cheap now and impossible after.

### What DOES replicate (2026-09-13) — the relay supports the causally-defined set

`p7d_redundancy/relay_support_profile.py`. Synthesis in `PROJECT.md` §3.27.
The section below found the relay replicates and the circuit around it does
not; this is the better-posed question, and the first positive replication in
the thread beyond the relay itself.

**The instrument needed a measured null.** Raw TV between clean and
relay-ablated put `L7H8` at rank **191 of 288**, *below* the population median,
though §3.20 measured that same ablation dropping it 0.938 -> 0.751 — because
the relay's removal moves every downstream head by ~0.24 and a specific 0.19
does not stand out. Calibrating each head against its own sensitivity to
generic ablation (4 non-member heads, §3.12-V3) recovers `L7H8` at **rank 7**,
74x its own null, and `L6H0` at rank 8, 67x.

| | 410m (`L5H2`) | 70m (`L2H1`) |
|---|---|---|
| downstream heads | 288 | 24 |
| carry half the above-median support | **5** | **2** |
| **top-5 by support in the catalogue top-10** | **5 of 5** | **5 of 5** |
| Spearman(catalogue ΔNLL, support) | +0.312 | **+0.727** |

**Replicates:** the support is concentrated and lands on the causally-defined
catalogue — five of five at both rungs. Stated over a causal population rather
than head names, so it is a candidate for the registrable list.

**Does not:** how tightly support tracks causal magnitude. 70m's support
ranking is nearly the catalogue order (`L3H6` +2.150 → `L3H1` +1.889 → `L3H5`
+1.248 → `L3H0` +0.644, ρ +0.73); at 410m ρ is +0.31, with `L8H6` taking the
top slot at **632x its null** on +0.212 while `L7H8` (+1.019) sits seventh.

*Caveats:* 24 downstream heads vs 288, so only counts and ranking compare, not
the concentration shares; 70m read on `freq` (§3.17) and 410m on `wide`, which
the within-rung ratio mitigates but does not erase.

`data/analysis/relay_support_profile{,_pythia-70m}.json` — git-ignored.

### The self-repair chain at 70m (2026-09-13) — the relay replicates, the circuit does not

`p7d_redundancy/mlp_backup_attention_scan.py`, `prev_token_profile.py`.
Synthesis in `PROJECT.md` §3.26; §3.20–§3.25 are the 410m chain this ports.

**The ceiling blocker, worked around rather than waited on.** §3.17 recorded
that 70m's `L2H1` (+6.88 on a 2.67 baseline) censors its own cells against
`ln 50304` even on `freq`, so every ΔNLL interaction in the 410m chain is
unavailable here. Attention is immune to that bound, which is what made the
port possible.

**Replicates: the relay.** `L2H1` has prev-token attention **0.950** (rank 1 of
48; next 0.347) *and* the largest catalogue effect (**+6.17**) — the same double
signature as `L5H2` (0.970, rank 1 of 384, +1.97).

**Does not replicate: the matcher, and the ordering.** 70m's only strong
same-token matcher is `L0H3` at **0.906 / 0.957**, as high as `L7H8`, but in
**layer 0** — upstream of the relay — with catalogue ΔNLL **−0.839** (zero-ish; +2.744 under `mean`, Corrections 2026-12-04). It matches
on embeddings directly; it cannot compose. So the relay → matcher ordering is
reversed and the 410m circuit cannot exist here. Not a convention artifact:
§3.12-Q1 measured `L7H8` at 93.4 % on exactly `j`, nothing at `j+1`. And **no
70m head above +1.0 in the catalogue has an induction score over 0.024.**

**Does not replicate: the MLP backup's structure.** Step 16000, validated
instrument (zero mode, second-copy queries):

| | 410m (`L5H2`, layer 5) | 70m (`L2H1`, layer 2) |
|---|---|---|
| parallel MLP (cannot see relay) | MLP 5, +0.0377 | **MLP 2, +0.0944 (`freq`) / +0.0528 (`wide`)** |
| first MLP that can see it | **MLP 6, +0.1099** | MLP 3, **−0.0153 / −0.0083** |
| separation over next | 2.1x | 1.4–1.8x |

The winner at 70m is *parallel* to the relay and so cannot be responding to its
output; MLP 3, the analogue of MLP 6, is negative on both probes. Its targeted
consumer is consistently `L3H6` (a member, +2.15), so there is a backup
pathway — just not 410m's.

**Read 16000, not 143000.** The endpoint is degenerate on *both* probes here:
TV saturates (0.90–0.98 for MLPs 0–2). That is §3.15's late-`wide` degeneracy
appearing in attention rather than NLL, and `freq` does not rescue it.

**Limitation stated rather than buried.** 6 layers against 24: "parallel to the
relay" and "first sublayer that can see it" are adjacent in a network a quarter
as deep. This supports *the MLP-6 structure is 410m's, not induction's* — the
same verdict as invariant 5 and `L11H14` — but it is not evidence that
relay-backed matching is missing at 70m, because 70m does not do relay-backed
matching at all.

`data/analysis/mlp_backup_attention_scan_pythia-70m{,_freq}.json`,
`prev_token_profile_pythia-70m.json` — git-ignored.

## Reproducing

```
pairwise_interaction_matrix.py --model pythia-70m --heads L2H1,L0H0,L3H6,L3H1,L0H2,L3H5 \
                               --steps 16000 --seqs 8 --chunk 2 --ablation mean --probe freq
useful_rank.py               --model pythia-70m --heads L2H1,L0H0,L3H6,L3H1,L0H2,L3H5 \
                               --step 16000 --seqs 8 --chunk 2 --ablation mean --probe freq --controls 2
useful_rank.py               --model pythia-70m --heads L3H1,L3H6,L2H1 --ablation mean \
                               --probe freq --controls 2 --bottom \
                               --out data/analysis/useful_rank_pythia-70m_mean_freq_bottom.json

# invariant 4, set-level, on the MATCHED grid (the intersection of the two
# rungs' locally cached revisions -- 410m's 3000/5000/7000/9000/54000 and 70m's
# 64000 exist at one rung only, and HF_HUB_OFFLINE turns a miss into an OSError)
member_subspace_geometry.py  --model pythia-410m --top 6 --seqs 8 --chunk 2 --ablation mean \
                               --steps 256,512,1000,2000,4000,8000,16000,32000,143000 --append
member_subspace_geometry.py  --model pythia-70m --heads L2H1,L0H0,L3H6,L3H1,L0H2,L3H5 \
                               --controls L2H0,L4H5,L5H2 --seqs 8 --chunk 2 --ablation mean \
                               --steps 256,512,1000,2000,4000,8000,16000,32000,143000 --append
member_subspace_geometry.py  --model pythia-70m --heads ... --controls ... --ablation mean \
                               --probe freq --steps 1000,2000,4000,8000,16000,32000,64000,143000

redundancy_catalog.py        --model pythia-70m --step 16000 --seqs 8 --ablation mean
useful_rank.py               --model pythia-70m --heads ... --ablation mean --controls 2
pairwise_interaction_matrix.py --model pythia-70m --heads ... --ablation mean
member_subspace_geometry.py  --model pythia-70m --heads ... --controls L2H0,L4H5,L5H2 --ablation mean
ambient_budget.py            --model pythia-70m --heads ... --ablation mean
member_formation_curves.py   --model pythia-70m --pair L2H1,L3H6 --ablation mean [--append]
compare_rungs.py --files data/analysis/redundancy_catalog*.json
```

**Machine note, 2026-09-11:** background jobs on this box were repeatedly killed
by a memory watchdog that appears to read `free` (~1 GB, because reading
checkpoints fills the page cache) rather than `available` (~23 GB). Long runs
survive better as short foreground calls — `member_formation_curves.py` takes
`--append`, so a 19-step grid splits cleanly into batches of four.

The 7d/7e commands in `p7d_redundancy/status-7d.md` and
`p7e_consolidation/status-7e.md` are now per-rung commands with a `--model`
argument. **All six runners carry `--ablation`**, and the invariant 2/4/5/6
re-read under `mean` is the section above. *(This paragraph claimed the
opposite — "only `redundancy_catalog.py` carries `--ablation`… none of them has
been re-read under `mean`" — from the moment the re-read landed on 2026-09-11
until 2026-09-12. It is exactly the stale-handoff failure `CLAUDE.md` opens on,
and it cost a session's start.)*

**`--probe` is on four runners, not six**: `member_formation_curves.py`,
`pairwise_interaction_matrix.py`, `useful_rank.py` and
`member_subspace_geometry.py` (the invariant-4 `freq` column above ran on it).
`redundancy_catalog.py` and `ambient_budget.py` are `wide`-only. *(Until
2026-09-24 this paragraph said three, with the geometry runner `wide`-only.)* `wide` remains the default everywhere, so
no recorded number changes meaning.

**Machine note carried from 7d/7e:** use `--chunk 2` and `OMP_NUM_THREADS=4`;
those runners were killed for memory twice at `--chunk 4` on this box. Disk is
the other constraint — `/run/media/system/WDS_500` has ~95 GB free with
`data/hf` already at 51 GB for 410m alone, while `/var/home` has ~634 GB. **A
full 1b or 1.4b checkpoint grid will not fit beside the 410m cache**; plan
`HF_HOME` placement before pulling a second large rung.
