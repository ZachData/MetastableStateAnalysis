<!-- p7_motifs/status-7.md -->
# Phase 7 — STATUS

<!-- phase-card -->
## Card

- **Question:** Is a named mechinterp phenomenon, induction, the same object as a motif in the particles' typed interaction graph (a two-stage relay of attention forces, split into the value operator's sign channels), and does that motif form on the checkpoint axis when the behaviour does?
- **Inputs:** `pythia-410m`, the registered 19 checkpoints (step 0 to 143000), the v1 8-prompt battery (`camus_letranger+hdbscan_code+homer_iliad+latex_monograph+paper_excerpt+repeated_tokens+sullivan_ballou+wiki_paragraph`), `schur` sign channel, top 16 edges per target, rotational channel absent: `data/phase7/step*/interaction_table.npz` (generated 2026-09-01, 17 of 19 recompressed 2026-09-03: `archive/docs/results_provenance_audit_2026-09-05.md`). `P-I1` scored on `data/analysis/relay_null_series.json` and `data/analysis/behavioural_series.json`, hashed in `claims/audits/p_i1_real_run.json`. `P-I5` ran on `pythia-70m` step 143000, `L3H6`, `mean` ablation, 8 prompts (`claims/calibration/p_i5_real_ablation.json`)
- **Results:**
  - `P-I1` on the real 19-step sweep: INSUFFICIENT, 116 forming heads, mean distance about 2 log-steps, floor 0.0005; at K = 100 1,910 of 2,001 pairings tie the observation exactly, so since 2026-12-04 the arm emits no p (the tie-share refusal, Blocked 210 (c)); K = 50 not re-run — `claims/audits/p_i1_real_run.json`, §3.7, §3.99, §3.100
  - The raw relay count is almost entirely the prompt's own induction-pair supply, so the gate scores an above-null excess from a relay-count null built for it — §3
  - `P-I5` built, calibrated and run, then parked: the control does not tell `L3H6` from other heads, and a single-head diagnostic explains the readout — §3.33, §3.34
  - The build, oracle tier through the driver: artifact contract, typed-edge primitive, motif alphabet, statistics, IO, events, producer, `run_7.py` — `p7_motifs/status-7.md` "Build order"
  - `P-I3`'s registered null permutes a label that is a function of the correlated score; replaced by a matched-control null that enumerates — `p7_motifs/status-7.md` "Findings from implementation"
  - A mean+kσ hub rule cannot find a hub at n ≤ 4; an absent projector is not a zero channel; a missing null is not a cleared one — `p7_motifs/status-7.md` "Findings from implementation"
  - B-pre (2026-10-13): on 410m none of `P-ST1`, `P-AB1`, `P-I3` can be an adjudication (the rung, and `P-I1` already read the per-head relay series). `P-AB1` has no producer; `P-I3` meets its requirement only with weak members; `P-ST1` is built and is the one candidate cheaper than B0 for the reserved rung — `p7_motifs/status-7.md` "B-pre (2026-10-13)"
  - `P-ST1`'s readability (2026-12-04, synthetic placements of the real spectra): at the gate's α it reads only cells with raw ER under exp(h(q)/q) = 69.3 (23 of 1,080, none at ratio ≤ 4, none on the long passages' low ratios); neither B-pre's ratio table nor the α plateau transfers — `p7_motifs/status-7.md` "`P-ST1`'s readability from the real spectra"
- **Superseded / wrong:**
  - This file said nothing had run against a model and listed `P-I1` as "not run"; all 19 tables were written by 2026-09-03 and `P-I1` scored 2026-09-04 — `p7_motifs/status-7.md` "Corrections received"
  - "p = 0.1414" was quoted as `P-I1`'s result in four documents; it is 0.14 at K = 50 and 0.89 at K = 100 — §3.45
  - `P-I1`'s 0.89355 at K = 100 (and the forming axis's 0.420 against the measured B side) came from a pairing count that broke ties by rounding (order-dependent); exact: 0.9545 both; K = 50 not re-run — §3.99. Since 2026-12-04 both are no p (tie-share refusal) — §3.100
  - `P-AB1`'s arm counted the observation twice: floor 2/(2^n+1), six units, until 2026-12-04; now 2^-k, five (unscored) — `p7_motifs/status-7.md` "Corrections received"
  - `P-I5`'s min-rank statistic controlled only the complete null; replaced by intersection-union, `L3H6` 0.0234 → 0.0312, five overclaims withdrawn — §3.38
  - `design-7.md` carries "cone collapse is universal" from a 1b result that 1b says not to cite — `p1b_hemisphere/status-1b.md`
  - `P-I5`'s target `L3H6` was chosen as 70m's `L7H8` analogue, but 70m has no relay-fed matcher (its matcher is `L0H3`, layer 0) — `p8_scale_ladder/status-8.md` "The self-repair chain at 70m"
- **Registry:** nine `H-BRIDGE` rows, all `active`, none adjudicated. `P-I1` e-value, real run recorded, INSUFFICIENT; `P-ST1`, `P-AB1`, `P-I3` e-value, built, calibrated, unrun (`P-AB1` and `P-I3` have no known-answer dry run); `P-I5` needs-null with a gate and a real-run record, parked; since 2026-09-29 every P-I5 loop reads its calibrated 8 prompts (`p_i5_gate.p_i5_battery`, hash `e77b5528f536`, refuses on a change), not the live battery, and `run_7.py` refuses a live text that does not reproduce the run's `tokens.txt` (finding 9); `P-I2`, `P-I4`, `P-I7` nothing built; `P-SA1` instrument frozen — `claims/EXPERIMENTS.md`
- **Depends on:** 1@30c0d54cc5, 2@5e9fc59e62, 8@433fbe92e5
- **Feeds:** none
- **Open threads:**
  - The rotational channel is not wired: `U_S`/`U_A` absent and `real_frac`/`imag_frac` NaN in every table — `p7_motifs/status-7.md` "Build order"
  - Whether the battery supplies enough induction pairs on the NeoX tokenizer was never checked (`core/battery_structure.py`) — `p7_motifs/status-7.md` "Known blockers"
  - `P-I5`'s problem moved from the control to the readout; no construction found yet — §3.34
  - `P-ST1`, `P-AB1`, `P-I3` each need a sweep meeting its own pre-computed requirement — `claims/EVALUABILITY.md`
- **After Phase 10:**
  - `P-ST1`'s real placement on 410m (projectors from the weights, then D on the clouds' own directions; tier 1) *(free: no forward pass; ≈ 1 h CPU + 1.5 h GPU)* — `p7_motifs/status-7.md` "`P-ST1`'s readability from the real spectra" Parked
  - Decide `P-I5`'s target (`L3H6` is not an induction head by attention score; 70m's matcher is `L0H3`): a new registration on `L0H3` on a named battery version, or withdraw (free, the user's decision). Its battery is pinned (2026-09-29). Decided 2026-12-03: re-register on `L0H3`; drafted 2026-12-04 with three problems for the user (the statement's "induction head", a pair set `L0H3` does not couple, and a control smaller than the real arm by construction for any head, `tools/math_checks/p_i5_control_differential.py`) — `p7_motifs/draft-P-I5-L0H3.md`
  - Wire the rotational channel from 2b's Schur blocks and rebuild the tables (forward pass: `run_7.py`, about 16 min per checkpoint × 19)
- **Reviewed:** 2026-12-04 · body `ed16082c18`
<!-- /phase-card -->

**Registered predictions (9):** e-value — `P-ST1` (`steering_gate.py`),
`P-AB1` (`patching_gate.py`), `P-I1` (`formation_gate.py` +
`relay_count_null.py`), `P-I3` (`cross_head_gate.py`), each with a null built
and calibrated. `P-ST1`, `P-AB1` and `P-I3` have no run against real artifacts. `P-I1` **has**
been scored on the real 19-step sweep (INSUFFICIENT, 2026-09-04; the p is K-dependent and not quotable — 0.14143 at K = 50, 0.89355 at K = 100, §3.7), and the run is recorded in `claims/audits/p_i1_real_run.json`, which the registry's
`real_run_record` points to (2026-09-19; "E-value audit" below).
needs-null — `P-I5` (built, calibrated, run on real `L3H6`, and **parked**:
two head-comparison controls failed to discriminate it from `L4H6`/`L5H3` and a
single-head diagnostic explained the readout, `PROJECT.md` §3.31–§3.34; statistic
corrected to intersection-union 2026-09-17),
`P-I2`, `P-I4`, `P-I7` (nothing built), `P-SA1` (instrument frozen). Nulls and
evidence paths are `claims/registry.json`; the per-phase view is
`claims/EXPERIMENTS.md`.

**Last verified:** 2026-08-31 for the build; the runs since are in "Corrections received".
**Overall:** Design plus build steps 1-8, both halves. The artifact contract, the typed-edge
primitive, the motif alphabet, the statistics, the IO layer, the event level, the
producer and now the driver exist and pass their oracle tier. The driver was then run
on real Pythia artifacts, the full 19-step sweep, 2026-08-31 to 09-03 (`data/phase7/`),
and `P-I1` was scored on it. No prediction is adjudicated.

## Corrections received

Corrections to this phase written elsewhere, one line each (`CLAUDE.md` Stop
step 2; `docs/phase_card.md`). Backfilled 2026-09-24.

- 2026-09-04 · the driver ran on all 19 `pythia-410m` checkpoints (`data/phase7/step*/`, v1 battery) and `P-I1` was scored; this file kept saying nothing had run · §2
- 2026-09-05 · `P-I1`'s p is not quotable: 0.14143 at K = 50, 0.89355 at K = 100 · §3.7
- 2026-09-05 · the tables' provenance: generated 2026-09-01 under `f395127` / `bbf7c0c`, 17 of 19 rewritten 2026-09-03 by a recompression pass · `archive/docs/results_provenance_audit_2026-09-05.md`
- 2026-09-17 · `P-I5`'s statistic is intersection-union, not min-rank; five overclaims withdrawn · §3.38
- 2026-09-19 · `P-I1`'s run record committed; four documents had quoted p = 0.1414 · §3.45
- 2026-09-19 · `P-I5` iterates the live battery, so since v2 it gates on 20 prompts, not the 8 it was calibrated on · `LESSONS.md`
- 2026-09-23 · `design-7.md`'s "cone collapse is universal" rests on a 1b result 1b says not to cite · `p1b_hemisphere/status-1b.md`
- 2026-09-24 · `P-I5`'s target, 70m `L3H6`, was picked as "the `L7H8` analogue" (§3.32, 2026-09-16), but Phase 8 had found on 2026-09-13 that 70m has no relay-fed matcher: no head above +1.0 has induction score over 0.024, and the only strong matcher is `L0H3`, in layer 0. `L3H6`'s induction score is 0.009 at both 16000 and 143000, `P-I5`'s own step (`wide`, `data/analysis/prev_token_profile_pythia-70m.json`); `P-I5` says "ablating an induction head". Found by the Phase 8 card review; recorded, not acted on · `p8_scale_ladder/status-8.md` "The self-repair chain at 70m"
- 2026-12-03 · the pairing arm (`core/changepoint_colocation.py`) broke ties by rounding, so its p depended on the units' listing order (valid, not reproducible): `P-I1`'s real-run p at K = 100 is 0.9545 (reciprocal 1.0), not 0.89355, and the forming axis against the measured B side is 0.9545, not 0.420; verdict and mean distance unchanged; K = 50 not re-run · `PROJECT.md` §3.99
- 2026-12-04 · `P-AB1`'s sign-flip arm counted the observation twice (identity in the pattern list and +1), so its floor was 2/(2^n+1) and six units the minimum; now `#{stats ≥ obs}/n_patterns`, floor 2^-k, five units; calibration re-run (H0 0.018 → 0.021, power at 0.15 0.503 → 0.620); the two-sided window-sensitivity diagnostic keeps 2/2^k (six units); the design stays at six prompts (power at five unmeasured); unscored, so no verdict moves · STATE Blocked 208 (a); registry `P-AB1` notes; `tests/test_pvalue_copies.py`. **Parked** (#448's `/challenge-pr`, finding 4): CLAIM-C's exhaustive branch (`p1_mstate_tracking/replication_gate.py`) and P-ST1's label-permutation diagnostic (`steering_gate.py`) pass a pattern list holding the identity to a +1 formula, the same double count / conservative only; CLAIM-C withdrawn, P-ST1's scored path unaffected / would change P-ST1's diagnostic only; `tests/test_pvalue_copies.py` counts "calls `p_from_null`" as safe and misses it
- 2026-12-04 · B-pre's ratio-to-rate table (0.71 / 0.32 / 0.03 at 1.5 / 2 / 3) does not hold on the real spectra (0 at every ratio ≤ 4), and its "a low rate costs pairs, not readability" fails where the rate is 0; the gate's α plateau (0.17–0.24 × spread, `steering_gate.py`, the registry's `null_construction`) does not hold either: on real spectra each cell reads in a window ≈ 0.01–0.03 wide set by its ER (the registry is untouched); its re-run line fails since the 2026-11-01 cleanup deleted the projectors · "`P-ST1`'s readability from the real spectra"
- 2026-12-04 · the pairing arm refuses (INSUFFICIENT, no p, record kept) when more than α of pairings tie the observation (Blocked 210 (c), placed after seeing the real run): `P-I1`'s real-run p 0.9545 / 1.0 and the forming axis's 0.9545 are now no p (1,910 of 2,001 tie); verdict, distance, floor unchanged; the calibration record, stale since `73f566c`, re-run: §3.99's "rates identical" holds for the rejection column only (8 units' reciprocal column moved by #439's fix) · `PROJECT.md` §3.100

## B-pre (2026-10-13): on 410m none of `P-ST1`, `P-AB1`, `P-I3` can be an adjudication; for the reserved rung, `P-ST1` is the one candidate cheaper than B0

`docs/ROADMAP.md` §7 asked whether the three built, calibrated, unrun rows can be scored as built
(the user's Blocked 40 (b)). Each row's pre-computed requirement (`claims/EVALUABILITY.md` "What
the pilot must produce") was read against what is on disk. **No gate statistic was computed**:
nothing was injected or ablated, and no motif rate was read. **Input:** Phase 2's OV projectors at
steps 0, 1000, 143000 (exact files in the record), the v1 sweep's activations for the 7 scored
prompts at those steps, 7d's causal induction set (`p7d_redundancy/status-7d.md` "Q1"), and
`data/analysis/behavioural_series.json` (`series_excl_repeated`). **Producer:**
`tools/run/b_pre_check.py`; record `data/phase7/b_pre_2026-10-13.json`. The registry's `P-ST1`
note that neither input "exists in this repository" is stale (both on disk since 2026-08-31;
`LESSONS.md` 1). *Corrected after `/challenge-pr` on #196, findings 1–4: the first text judged
`P-ST1` against a ≥ 5 informative-pair floor that belongs to its retired permutation null, and
read `P-I3`'s five heads as a failed requirement.*

| row | as built? | on disk (410m) | what a score needs |
|---|---|---|---|
| `P-ST1` | **yes**: code and inputs; pure linear algebra, no forward pass | the gate's precondition, `dim U_pos` (Schur-attractive projector's trace) against the centred cloud's raw effective rank: ≥ 3.5 at step 0 (median 5.3); ≥ 2.7 at 1000 (median 3.8), 13 of 168 cells ≤ 3; at 143000 median 4.0, 42 cells ≤ 3 and 5 ≤ 2 (1.72–1.92: L2 and L4, the 465–512-token prompts). `U_pos + U_neg` spans all 1,024 dimensions at every cell, so the union refusal never fires | under the adjudicated subspace null one informative pair can carry a result (`steering_gate.py` "THE FLOOR"), so a low informative rate costs pairs, not readability; the binding limit is each layer's attainable floor, which needs the injections. The ratio-to-rate table (0.71 / 0.32 / 0.03 at 1.5 / 2 / 3) was measured on small synthetic clouds (`tools/calibrate_steering_sign.py`) and is extrapolated here; the effective rank is capped by the token count, so part of the ratio is prompt length |
| `P-AB1` | **no** | no producer writes its input: per-prompt, per-ablation-point divergence curves for a real ablation and a matched random-direction ablation of equal magnitude (`core/intervention.py` has the hook, nothing calls `p_value_p_ab1`); no known-answer dry run | B0's harness, then a known-answer dry run, then the regime check (≥ 6 informative prompts, odd ablation points, `n + W ≤ L`; a magnitude and window keeping both arms power-law) |
| `P-I3` | inputs yes; **no known-answer dry run** | the requirement (≥ 2 induction heads with two controls below and two above, within their layer, under the registered key `score_and_layer`) **is met** on 7d's causal set at its +0.05 cut: 5 of 10 straddle at 16000 and at 143000 (`L8H9`, `L15H14`, `L7H1`, `L9H13`, `L10H9`), a best p of about (1/5)^5 ≈ 3e-4. The four substantial members never straddle: `L5H2`, `L8H6`, `L12H5` sit at or near the bottom of their layer's behavioural score, `L7H8` at the top (0 of 4). `L10H9`'s effect is +0.050 exactly, so `>` or `≥` decides it | a dry run; the user fixes the classification (cut, its inequality, step), the scored checkpoint and `independence_source`. What it would score is the weak members, which is a question about what counts as an induction head, not about scorability |

**The rung decides more than the numbers.** None of the rows names one; they predate the rule that
410m and 70m are exploration rungs (`CLAUDE.md` "Phases and tests"). On 410m, `P-I3` also cannot
be "fixed before any motif rate is read": `P-I1` computed and read per-head relay series on the
same 19 tables (`data/analysis/relay_null_series.json`). So **no score on disk can be an
adjudication**; each row would be scored on the rung Blocked 7 picks, where every number above is
recomputed. Cached here: 70m, 410m, 1.4b, `gpt2-large`, 410m seeds 1–9 (steps 0 and 143000 only).

**Reading.** On 410m, none of the three is an adjudication. For the reserved rung, `P-ST1` is the
one row cheaper than B0: projectors from the weights (CPU), one forward pass per prompt, linear
algebra, and it is the registered row that can genuinely lose. Its readability there is open
(Parked). `P-AB1` needs B0 itself, so it is the harness's natural second use. `P-I3` needs a dry
run and a classification decision. Track B starts from B0 as the user ordered; `P-ST1` goes to the
first-registration decision (`docs/ROADMAP.md` §10.7).

**Not checked.** `P-ST1`'s attainable floor per layer (it needs injections). Sym projectors cell
by cell (their traces sit nearer 512 at the cells printed during the check, so the ratio there is
no better). Steps other than 0, 1000 and 143000. 70m and 1.4b projectors (none on disk).

**Parked** (why / cost / the decision it could change): *both done 2026-12-04, below.*
- `P-ST1`'s informative rate on a synthetic cloud with the real clouds' spectrum, token count and
  `dim U_pos` / free, synthetic only, reads nothing a row is scored on / whether the
  extrapolated ratio-to-rate table holds, and so whether `P-ST1` is worth the reserved rung.
  **Done: it does not hold** ("`P-ST1`'s readability from the real spectra").
- `P-ST1`'s ratio on the 8 long passages (1,032–2,041 tokens; `p1e_energy_field/status-1e.md`) / free,
  the same producer on the stored long-passage activations / whether more tokens lift the rank
  cap, the same decision. **Done: they lower the ratio, and no pair becomes informative** (same section).

**How to re-run:** `python tools/run/b_pre_check.py --data <main>/data --out <json>` (~2 min).
*Fails since 2026-11-01:* its OV projector files (`data/phase12/p2_eigenspectra_*/ov_projectors_pythia-410m-step{0,1000,143000}.npz`)
were deleted in that day's cleanup; the record keeps their traces per (step, layer), which is all the readability check
below needed. A re-run recomputes them from the weights (CPU; `LESSONS.md` lesson 12, 2026-12-04).

## `P-ST1`'s readability from the real spectra (2026-12-04): the ratio does not predict it; the gate's α reads only cells with raw ER just under 69.3

Blocked 41 (a) (the user's, 2026-12-03) sends `P-ST1` to the first-registration decision after this check
(STATE 212 (6)). **Tier 1, synthetic placements:** no vector is injected into a real activation and
no gate statistic is computed on a real cloud's own directions; nothing is scored.

**What is computed.** The gate's per-pair D = sign(ΔER_neg) − sign(ΔER_pos) (`steering_gate.pair_statistic`;
α = 0.2 × spread) depends on a cloud only through its centred singular values, n, d and `dim U_pos`,
once U_pos and U_neg are placed synthetically (the statistic is invariant under one rotation of cloud and
subspaces together). Each real cell's singular values, with its `dim U_pos` / `dim U_neg` from B-pre's record,
get two placements: **aligned** (the cloud's largest directions inside U_pos, the calibration's H1 family,
the most favourable case for the predicted sign) and **random** (an H0 reference); 40 pairs per cell per
placement. The rate is computed by an exact rank-one eigen-update, checked against `pair_statistic` on explicit
clouds before every run (200 of 200 pairs agree, 50 informative; `tests/test_p_st1_readability.py`).

**Inputs.** v1: the 7 scored prompts (`b_pre_check.V1_SCORED`) at steps 0, 1000, 143000, all 24 layers
(504 cells; runs in the record); long: the 8 long passages (`HDD_1TB/mets_data/p1e_long8/2026-10-06`,
1,032–2,041 tokens), same steps and layers (576 cells). `dim U` from `data/phase7/b_pre_2026-10-13.json`
(sha256 `d94d5977bdb9`). The ratios reproduce B-pre's at all 504 v1 cells.

| set | cells | ratio ≤ 2 | aligned: informative pairs (all predicted) | random: informative pairs |
|---|---|---|---|---|
| v1 | 504 | 5 | 675 of 20,160, in 19 cells, all with ratio ≥ 5.12 and raw ER ≤ 69 | 11 of 20,160 (5 predicted, 6 inverted), 3 cells |
| long | 576 | 75 (19 ≤ 1.5, all at 143000) | 116 of 23,040, in 4 cells (ratio ≥ 7.49, ER ≤ 68, step 143000) | 0 of 23,040 |

| ratio bin (v1) | cells | aligned rate | random rate | B-pre's extrapolated table |
|---|---|---|---|---|
| (1.5, 2] | 5 | 0 | 0 | 0.71 at 1.5, 0.32 at 2 |
| (2, 3] | 50 | 0 | 0 | 0.03 at 3 |
| (3, 4] | 132 | 0 | 0 | |
| (4, 6] | 224 | 0.013 | 0.0008 | |
| (6, ∞) | 93 | 0.149 | 0.001 | |

**The mechanism** (`/challenge-pr` on #450, finding 1; `tools/math_checks/p_st1_er_threshold.py`). The gate does not
re-centre after the shift, so an arm orthogonal to the cloud adds one eigenvalue carrying a share q = f²/(1 + f²) of
the variance (α = f × spread), and ER rises iff raw ER < ER\*(f) = exp(h(q)/q), h the binary entropy: **69.3 at the
gate's f = 0.2**, 162 at 0.13, 95 at 0.17, 48.5 at 0.24. In the aligned placement with `dim U_pos` ≥ rank (most v1
cells) the repulsive arm is that orthogonal arm, so ER < ER\*(f) is necessary for a pair to read; the attractive arm
must also lower ER, so each cell reads only in a narrow window of f just above where ER\*(f) crosses its ER.

**α sweep** (diagnostic; every 7th v1 cell, 72 cells, f = 0.08–0.24 in 13 steps, 40 pairs; `data/phase7/p_st1_alpha_sweep_2026-12-04.json`):

| f | 0.10 | 0.12 | 0.14 | 0.15 | 0.16 | 0.17 | 0.18 | **0.20** | 0.22 | 0.24 |
|---|---|---|---|---|---|---|---|---|---|---|
| ER\*(f) | 273 | 190 | 140 | 122 | 108 | 95 | 85 | **69** | 58 | 49 |
| cells read (aligned rate ≥ 0.5) | 2 | 5 | 14 | 19 | 19 | 14 | 8 | **4** | 1 | 0 |

63 of 72 cells read at some f, each in 1–3 adjacent steps (32 in one, 29 in two, 2 in three, 9 in none); every read
has ER < ER\*(f) (96 of 96); the random placement never reaches 0.5 (25 nonzero cell-steps). No single f reads more
than 19 of 72.

**Reading.**
- **The ratio table does not transfer, and the direction reverses:** on the small flat clouds it was measured on, the
  rate fell as the ratio rose; on the real spectra at the gate's α it is 0 in every v1 cell with ratio ≤ 4 (0 of 187;
  long passages 0 of 455) and rises only above 5. The informative cells (23 of 1,080, raw ER 62–69, 10 (prompt, step)
  pairs, every step) are the ones under ER\*(0.2) = 69.3; per cell the rate is near 0 or 1, so cells, not pairs, are the
  unit (0 of 187, not "0 of 7,480 pairs").
- **The α plateau does not transfer either.** The gate's α (`ALPHA_SPREAD_FRACTION`, placed at the centre of a rate-1.0
  plateau at 0.17–0.24 × spread on the calibration clouds) sits on no plateau here: each real cell reads in a window
  ≈ 0.01–0.03 wide that moves with its ER, and 0.2 reads 4 of 72 sampled cells.
- **More tokens do not help.** The long passages lower the ratio (75 cells ≤ 2 against v1's 5) by raising the
  effective rank, which moves them further above ER\*(0.2): 0 of 75 cells at ratio ≤ 2 read.
- **B-pre's "a low informative rate costs pairs, not readability" does not survive** where the rate is 0: no pair
  count reaches a result in a cell above ER\*(α).
- **What the statistic is.** `P-ST1` reads ER at the injection layer itself (the registered "at that layer"); nothing
  propagates through the model. So its outcome in a cell is fixed by the cloud's ER against ER\*(α) and by where the
  cloud sits relative to U_pos / U_neg: computable from stored activations and projectors, with no steering.
- **For the first-registration decision (Blocked 7):** at the registered α, `P-ST1` reads only cells with raw ER just
  under 69.3, and there the sign follows from the geometry. Re-placing α per cell from the spectrum would make
  informativeness a consequence of the entropy identity rather than of the attractive/repulsive split, and changes a
  registered module constant after seeing data.

**Not established.** The real placement (the cloud's own directions against the real U_pos): the projectors would
have to be recomputed from the weights, and computing D on the real directions reads the row's statistic on 410m
(exploration, tier 1; parked below). Placements other than these two (e.g. the cloud's largest directions in U_neg).
α beyond the 72-cell sweep (v1 only; long passages at 0.2 only). Pair counts above 40 per cell. Whether the
reserved rung's cells sit under ER\*(0.2) (no 1.4b projectors or clouds read).

**Parked** (why / cost / the decision it could change):
- The real placement on 410m: OV projectors from the weights at 0, 1000, 143000, then D on the real clouds / about
  an hour CPU plus this sweep, and it computes the gate's statistic on an exploration rung / whether 410m's real
  geometry is aligned (readable at the compact cells) or not, the same Blocked 7 decision.

**How to re-run** (GPU, float64; v1 27.6 min, long 57.5 min, α sweep 25.5 min on the RTX 3080; producer
`tools/run/p_st1_readability.py`; the v1 record made at `61919f2`, the long one at `61919f2` + `--sets`, the sweep at
`10e7525` (its `+dirty` flag records edits made during the run, fixed since); inputs hashed in
`data/phase7/p_st1_readability_inputs_2026-12-04.json` (45 activation files, sha256 `3c00545f30f0`); conda `mets`,
numpy 2.2.6, torch 2.10.0+cu130):
`python tools/run/p_st1_readability.py --data <main>/data --long <HDD_1TB>/mets_data/p1e_long8/2026-10-06 --out <main>/data/phase7/p_st1_readability_2026-12-04.json`;
add `--sets long --rate-sets long --out .../p_st1_readability_long_2026-12-04.json` for the long record;
`--sets v1 --alpha-sweep 0.08,0.1,0.11,0.12,0.13,0.14,0.15,0.16,0.17,0.18,0.2,0.22,0.24 --every 7` for the sweep.
`--check-only` runs the fast-path check alone; `--inputs-manifest` hashes the inputs.

## E-value audit, Phase 7 (2026-09-19)

The audit's **last** unit (`PROJECT.md` §3.45), after phases 1, 1c, 2/2d and
5b/6. Nine registered rows, all `active` — the largest live phase in the
registry and the only one where gates have been pointed at real artifacts.

| row | evaluable | gate | calibrated | run on real artifacts |
|---|---|---|---|---|
| `P-I1` | e-value | `formation_gate:p_value_p_i1` | ✓ | **✓ — recorded 2026-09-19** |
| `P-ST1` | e-value | `steering_gate:p_value_p_st1` | ✓ | — |
| `P-AB1` | e-value | `patching_gate:p_value_p_ab1` | ✓ | — |
| `P-I3` | e-value | `cross_head_gate:p_value_p_i3` | ✓ | — |
| `P-I5` | **needs-null** | `p_i5_gate:intersection_union_pvalue` | ✓ | ✓ (exploratory) |
| `P-SA1`, `P-I2`, `P-I4`, `P-I7` | needs-null | — | — | — |

**1. `P-I1`'s record now exists, and writing it is this unit's one change to
the tree.** `tools/score_p_i1.py` printed its result and returned — so the only
p-value this project had ever produced against real artifacts lived in stdout
and in `PROJECT.md`'s prose, with both inputs under git-ignored `data/`. That
is precisely the gap §3.36 named. The script now writes
`claims/audits/p_i1_real_run.json` with the full result, the sweep, the seed,
the replicate count and a sha256 of each input, following
`tools/score_claim_c.py`'s record-either-way convention; `real_run_record` is
set. Re-run today it reproduces: **verdict INSUFFICIENT, 116 forming heads, 0
skipped, floor 0.00050, mean distance 2.018 log-step.**

*`check_registry` refused the entry until the record was `git add`-ed* —
"an artifact only on this machine is not evidence a later reader can check" —
which is the §3.36 rule doing exactly its job, caught live.

**2. Four documents quoted a number §3.7 says is not quotable.**
`claims/EVALUABILITY.md`, this file, `PREDICTIONS.md` and §3.36 all carried
"p = 0.1414" as *the* `P-I1` result. §3.7 measured the p at two null sizes and
found **0.14143 at K = 50 against 0.89355 at K = 100 — same verdict** —
because 36 heads share one coset of the relay axis, and concluded in terms:
"§3.6's p = 0.1414 is not a quotable number, and neither is 0.8936." The four
citations are annotated rather than deleted; what they should have carried is
the verdict, the mean distance and the floor, all of which are robust. **A
p-value that moves by 0.75 with the replicate count is a statement about K.**

**3. `P-I5` is the registry's one internal contradiction, and it is
deliberate.** It is classified `needs-null` while naming a gate *and* carrying
a `real_run_record`; `check_registry` warns that `core/adjudication.py` will
refuse it, so the gate cannot reach a claim's e-process. That is correct and
wanted — §3.31–§3.34 built the joint statistic, then found the control does not
discriminate, so the row is parked with its instrument visible rather than
quietly downgraded. Worth stating plainly because the warning will keep
appearing: **it is a flag, not a defect**, and it clears only when the parked
control problem is solved or the row is retired.

**4. The four `needs-null` rows without gates are the honest ones.** `P-SA1`,
`P-I2`, `P-I4` and `P-I7` name no gate and claim no calibration, which is the
classification agreeing with the tree — the opposite of phases 5b/6's four
dormant `e-value` rows with nothing behind them (§3.44).

**What this unit did not do.** `P-ST1`, `P-AB1` and `P-I3` were not run.
Each is built, calibrated and unrun, and each needs a sweep satisfying its own
pre-computed requirement (`EVALUABILITY.md`, "What the pilot must produce") —
running them to see what comes out is the peek every other unit of this audit
has refused.

## Verdict table

No adjudicated verdicts. The table covers the four original rows of the nine (P-I1, P-I2, P-I3, P-I4 — see `PREDICTIONS.md`); all nine
are outstanding, and by construction they were registered before any Phase 7 code was
written, matching the discipline used for Phase 1c and Phase 2d.

| Prediction | State |
|---|---|
| P-I1 (co-emergence of motif and behavior) | scored 2026-09-04, INSUFFICIENT, not adjudicated (`claims/audits/p_i1_real_run.json`) |
| P-I2 (channel asymmetry between stages) | not run |
| P-I3 (cross-head association, control arm required) | not run — gate built 2026-08-30 |
| P-I4 (event consequence) | not run |

## Build order

Each step gated on the one before it, because each is what makes the next step's output
interpretable.

1. **Artifact contract first** — DONE. A `phase7` entry in `core/artifacts.py`'s `REGISTRY`
   (`interaction_table`, `motif_counts`, `formation_curve`), written *before* the producer
   existed. This is the v2 rule that exists to kill the producer/consumer-mismatch bug class;
   Phase 5's blockers 2 and 3 are both instances of what happens without it.
   `tests/test_core_interactions.py::TestArtifactContract` is what keeps declaration and
   producer from drifting.
2. **`core/interactions.py`** — DONE. The typed-edge primitive (`InteractionTable`,
   `projection_fractions`, `classify_pair_types`). Lives in `core/` and not here for the same
   reason `ParticleTable` does: it is a project-level object, not one phase's private
   structure. 33 tests.
3. **`motif_alphabet.py`** — DONE. The seven named motifs, `find_relays` / `relay_strength`
   for the two-stage composition. 36 tests including the planted-relay oracle, six negative
   controls, and random-graph null calibration.
4. **`motif_stats.py`** — DONE. Per-head rates, N1/N2/N3 gating, P-I3's control arm, and
   the `motif_counts.json` assembly. `cross_head_association` here reports the association
   descriptively; the p-value and its refusals live in `cross_head_gate.py` (finding 8). Verdicts go through `core/nulls.py`'s `nsigma_verdict`.
   31 tests. The null *values* still have to be produced by `core/qk_offset_null.py` against
   real weights — this module adjudicates them, it does not generate them.
5. **`p7_io.py`** — DONE. Reads Phase 2's sign-channel projectors and Phase 2b's rotation
   planes into the shapes the interaction table needs; writes `motif_counts.json` and
   `formation_curve.json` against their registered contracts. 22 tests.
6. **`events.py`** — DONE. capture / hold / hold_run / escape / relay_target /
   moved_fraction as `extra__` columns on `ParticleTable`. `hold_run` is Phase 5c's
   never-built `noise_tracking.py` primitive, and it is a groupby on the particle table
   exactly as the plan predicted. 29 tests.
7. **`interaction_graph.py`** — DONE (oracle tier). The producer: typed edges from
   activations, attention and the composed OV circuit, with the projectors `p7_io` supplies.
   31 tests, including an end-to-end planted relay that goes producer → alphabet → event
   level, which is the seam a individually-correct producer can still fail at (transposed
   indices, wrong offset sign, pair types keyed the other way). When written it had not been
   run against a real forward pass; step 10's sweep has since run it ("Corrections received").
8. **`run_7.py`** — DONE (2026-08-31). The driver, and the first thing in this phase
   with a caller: it joins a Phase 1 run directory (activations on the L2 sphere plus
   their norms, and the attention tensor) to a Phase 2 decomposition (composed OV
   circuits and sign-channel projectors) and writes `interaction_table.npz` against the
   contract step 1 registered. Until it existed nothing in the repository wrote that
   file outside a test, so `motif_stats`, `formation_gate` and `cross_head_gate` — all
   built, all passing — had no input. 26 tests, every refusal checked by constructing
   the mismatch rather than asserting the message.

   Three frames are resolved rather than assumed, and two of them refuse: the raw
   residual stream is reconstructed by multiplying the stored norms back and the run
   stops when a Phase 1 artifact predates that field, and which stored state is the
   input to layer *l* is read from `geometry.json`'s extraction convention, stopping
   when it is unrecorded. The rotational channel is NOT wired — `U_S`/`U_A` are None,
   `real_frac`/`imag_frac` are NaN, and the manifest records
   `rotational_channel: "absent"` so that a table missing the channel cannot be read as
   one measured to have none (finding 2). Supplying it needs Phase 2b's
   `extract_schur_blocks` for the same checkpoint.

   **`formation_curve.py`** — DONE (2026-08-31). Turns a checkpoint series of
   interaction tables into `formation_curve.json`. Two arguments are required with no
   default because both are the author's: `relay_owner`, because `relay_strength` is
   keyed by (layer_1, head_1, layer_2, head_2) while `P_I1_UNIT` is the head, so the
   collapse onto a head axis is a definition of what the motif measures; and
   `independence_source`, which the contract already required. 21 tests.

   It does NOT emit the above-null excess the gate requires, and says so:
   `above_null_excess` is stamped into the artifact and `assert_gate_ready` refuses a
   raw series. `core/qk_offset_null.py` computes N1/N2 for the QK antisymmetry
   statistic, not for relay counts, and **a relay-count null does not exist in this
   repository** — that is now the single named blocker between the sweep and P-I1's
   p-value.

   The behavioural score is computed from the attention tensor rather than from the
   table's `weight` column on induction rows. The table is thinned by a top-k-by-force
   cutoff, so averaging over it would select on force magnitude — the quantity the
   motif side is built from — and the two arms would share a selection step the
   pairing null cannot separate.
9. **Smoke tier** — one prompt, two checkpoints, tiny GPT-NeoX, end to end.
10. **The checkpoint sweep.** Not before. **Done** 2026-09-01 to 09-03, all 19 steps (`data/phase7/`).

## Findings from implementation

1. **A `mean + k·σ` hub rule cannot detect a hub in a small population, and the failure is
   structural rather than conservative.** The candidate inflates the very statistic it is
   compared against, and for *n* values the largest achievable z-score is
   (*n*−1)/√*n* — below 2 for every *n* ≤ 4. A single dominant attractor against four
   background particles scores *exactly* at a 2σ cutoff and is missed. `hub_mask` now
   excludes the candidate from its own baseline (leave-one-out mean and standard deviation),
   with `hub_flat_multiple` as the fallback when the leave-one-out spread is exactly zero.
   Found by the planted-attractor oracle test, not reasoned out in advance — which is the
   argument for having written the oracle first.
2. **"No projector supplied" and "no component in that channel" must not collapse.**
   `projection_fractions` returns NaN for an absent projector and 0.0 for a zero-magnitude
   force, and `motif_mask` reports `unknown_channel` alongside every count so a zero from
   "we never loaded the Phase 2 projectors" is distinguishable from an honest zero
   (standing rules 3 and 4).
3. **A missing null must not read as a cleared null.** `compare_against_nulls` returns
   REFUSED, not CONFIRMED, when a gating null is absent or empty. Phase 6's P6-I2 was broken
   in exactly this way — the stated null was not a floor and nothing in the output said so.
   Relatedly, P-I3's `independence_source` is a required positional argument rather than a
   keyword with a default: a result that cannot name what makes it independent of the
   behavioural induction score has measured that score twice.
4. **The two channels arrive in two incompatible shapes, and neither is the one the
   primitive originally assumed.** Phase 2's `weights.py` stores the attractive/repulsive
   split as (d, d) *symmetric idempotent projector matrices* (`P = Z @ Z.T`), while Phase
   2b's `top_rotation_planes` returns a *list of (d, 2) orthonormal plane bases* and
   deliberately never forms the projector — its own docstring records that doing so costs
   ~7 GB at d=1024 and ~27 GB at d=2048. `projection_fractions` was written expecting
   (d, r) orthonormal columns. It happens to return the right answer for a valid projector
   (‖Pᵀf‖² = ‖Pf‖² when P is symmetric idempotent) and would have returned a plausible
   wrong answer for any square matrix that is not one — `archive/UPDATE_PLAN.md` §5.6's failure mode
   exactly. It now accepts all three forms and *validates* rather than assuming, refusing a
   square matrix that is neither basis nor projector.
5. **`schur_*` vs `sym_*` is a choice, not a default.** Phase 2 stores both splits; Phase 2b's
   finding is that the symmetric part carries 100% of violation causality while the
   antisymmetric part is dynamically neutral, so they are not interchangeable and which one
   a result used changes what it means. `p7_io.load_sign_channel`'s `sign_channel` is a
   required argument, and it is stamped into every record.
6. **`moved_fraction` is a signed projection, not a magnitude ratio.** The obvious
   ‖motif_force‖ / ‖displacement‖ scores a large force *orthogonal* to the actual motion as
   highly explanatory (50× in the pinned test case) while it moved the particle nowhere
   along its path, and cannot distinguish a force driving the motion from one opposing it.
   ⟨force, displacement⟩ / ‖displacement‖² reads ~1 for aligned, ~0 for orthogonal, and
   negative when the motif pushed against where the particle actually went — a real and
   reportable outcome rather than an error to clip.
7. **An absent edge is not a zero-force edge.** Edge tables are `n_tokens²` per head per
   layer per checkpoint and will be thinned. `InteractionTable.retention` carries the cutoff
   in the artifact itself, and `concat` refuses to merge tables thinned differently rather
   than silently picking one — two such tables cannot be counted together without a row
   meaning different things in each.

8. **P-I3's registered null cannot be used, and its own tautology risk is what says so**
   (2026-08-30, `p7_motifs/cross_head_gate.py`, `POPPER_PLAN.md` §6s). An induction head is
   one whose behavioural induction score clears a cutoff, so "permutation over the head
   classification" permutes a label that is a deterministic function of the variable the
   prediction correlates against: exactly one of its 1.09e16 draws is a classification the
   definition permits, and measured, neither reading of the statistic can tell a planted
   effect from its absence. What replaces it compares each induction head against control
   heads matched on its own score, straddled above and below, and permutes the label within
   a matched set — a null that enumerates, so the p-value is exact. The tautology finding 3
   names then falls out as arithmetic: when the classification IS the thresholded score, no
   head can be straddled and the design floor is 1.000, decidable before an edge is counted.
   `p7_motifs/patching_gate.py` (P-AB1, 2026-08-27) is the other gate built since this list
   was last written.
9. **`run_7.py` built its pairs from the live battery text and never checked them against
   the run it read (2026-09-29).** The induction, strict and same-content pairs are positions
   in `tokenizer(PROMPTS[key])`; the forces are read off the run's activations and attention.
   A text edited after extraction would move every pair onto other tokens, with all shapes
   still agreeing. The manifest's `prompt_battery_hash` was the sorted key list, which an
   edited text leaves unchanged. Latent: no v1 text has changed (#115 compared `bff93d7`
   with now), so the 19 tables on disk are unaffected. Now the live text must reproduce the
   run's `tokens.txt` token for token (a longer text is cut to the run's width, which is
   Phase 1's 512-token truncation), `tokens.txt` must match the activations' width, and the
   manifest hashes the texts used (`core.battery_structure.verified_prompt_ids`,
   `phase1_tokens`). Found by the battery-consumer audit, `docs/battery_consumers.md`.
   *After `/challenge-pr` on #116:* the admissibility gate judged the full live text while
   the pairs index only the run's prefix, so a run cut at extraction to a prefix with no
   induction pair passed and typed every edge `neither` (only `homer_iliad` is cut at 512
   today; its prefix is usable). The gate now runs on the verified ids
   (`analyze_prompt(..., ids=)`), after the token check, so a changed text is refused rather
   than skipped. The manifest also records, per prompt, the run dir, the sha256 of its
   `tokens.txt` and the Phase 1 manifest id; a Phase 1 manifest whose checkpoint disagrees
   with `--model`'s is refused (not checked when either is unrecorded). And `run_7.py`
   now screens its run dirs with `core.holdout.refuse_held_out` (`--v1-only`,
   `--allow-holdout`); it had no guard, and Stage 0 wrote Phase 1 runs for the twelve. Tests:
   `tests/test_p7_run_7.py::TestLiveTextAgainstTheRun` (11; 10 fail on the pre-#116 driver,
   the eleventh guards the truncation case), plus 5 in `tests/test_battery_structure.py`.

## Two things the producer settled

**The (n², d) force tensor is never built.** Materializing every `f_ij = A_ij · (x_j @ OV_h)`
is ~4 GB for a single head at n=512, d=2048 in float64. It is also unnecessary: because
`A_ij ≥ 0` after softmax, `‖f_ij‖ = A_ij · ‖x_j @ OV_h‖`, so every edge's magnitude follows
from one (n, d) matmul and a row-norm — O(n·d²) once, then an outer product. Selection
happens on magnitudes before any force vector exists, and only retained edges' vectors are
formed. Same reasoning `top_rotation_planes` used to stop building (d, d) projectors, applied
on the other axis. `test_matches_the_brute_force_tensor` pins the identity against the naive
computation.

**Top-k is per target, not global.** A global cutoff lets a few high-norm particles consume
the whole budget and leaves others with no incoming edges — which does not read as "this
particle was not moved much", it reads as "this particle was not moved", and every per-target
motif (`hub`, `mutual`, both relay stages) would then be counted against a denominator that
silently varies by particle.

## Known blockers

1. **No Pythia artifacts on disk in this working tree.** Every step through the oracle tier
   is runnable without them; the smoke tier needs a tiny model; the real sweep needs the
   anchor-schedule runs. This is a sequencing fact rather than a defect.
2. **Phase 2/2b projectors are required for the force decomposition** (`U_pos`/`U_neg` for
   the sign channel, `U_S`/`U_A` for the rotational channel). They exist, and Phase 2's
   Pythia rerun is the active work — so the projectors this phase consumes are being
   regenerated concurrently. Do not build against a stale projector artifact; read the
   revision out of the manifest and refuse on a mismatch, per standing rule 4.
3. **Prompt-battery coverage for induction is not yet established on the NeoX tokenizer.**
   `core/battery_structure.py` exists precisely to answer this and has not been run against
   the current battery for this purpose. If too few prompts survive the four degeneracy
   checks, the first study is underpowered before it starts — this should be checked early,
   it is cheap, and it can change what prompts the sweep needs.

## Relationship to the rest of the project

- **`PREDICTIONS.md` claim (b)** — "resistance emerges at circuit-formation events" — is
  directly served by this phase's formation curve, which measures where one such event sits
  on the checkpoint axis rather than assuming the literature's anchors are right.
- **Not blocked on Phase 1c-B**, unlike Phase 2d. This phase needs Phase 2/2b projectors and
  the checkpoint anchors, both of which exist. It can run in parallel with the 1c work rather
  than queueing behind it.
- **Phase 5c's descoped Group B** — "what does GPT-2's fixed content-independent routing
  actually compute (induction, n-gram completion, skip-trigrams)?" — was deferred as a
  candidate "Phase 7" with `induction_ov.py` / `head_classify.py` named as starting points.
  This phase is not that phase. It shares the subject but not the frame: the question here is
  whether a motif of particle interactions is what the name "induction head" picks out, not
  what the routing computes. The archived modules are readable as prior art;
  per `archive/README.md` rule 2 they are not lifted.

## Not yet done

Everything past `design-7.md` and the `PREDICTIONS.md` addendum.
