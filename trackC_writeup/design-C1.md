# C1 — what counts as a token cluster? A null-model audit (design, 2026-12-24)

**Opened 2026-12-24** on the user's pick ("C1 null-model audit", `state_log.md` "Decided 2026-12-24 17:35"); ROADMAP §8
C1. Frozen by Claude, delegated the same day ("Yes, freeze and run"), before any new output. Tier 1. Scan:
`lit-C1.md`. **Exit:** `status-C.md` "C1 on one page" with the audit table and unit 2's reading. **Budget:** 2 units +
close-out. At the budget it closes at what it knows.

## Why

The project began by reading HDBSCAN's labels as clusters. Later units tested that reading and several of its
descendants against nulls, in different phases and files. Nothing puts them side by side, so no one can say which
definition of "cluster", if any, has passed both a planted positive and a null.

## Unit 1: the audit (writing from records; no new run)

**Family (fixed now):** every definition this repo used as a reading instrument.

| D | definition |
|---|---|
| D1 | Phase 1's counts: agglomerative thresholds, KMeans silhouette, spectral eigengap |
| D2 | HDBSCAN labels as shipped (`min_cluster_size=2`; Stage 0, Phase 10) |
| D3 | level-set HDBSCAN groups, tie-free (1d's admission) |
| D4 | the per-group test against a matched Gaussian, and its position-keeping form |
| D5 | the token grading (core / halo / contested) |
| D6 | attention-graph communities |
| D7 | the scale-plateau reader (1d unit 3) |
| D8 | the working definition: stable, non-bulk groups that move (1d, Blocked 22) |
| D9 | Stage 3's strong Rényi centres (F13) |

**Columns:** the planted positive it was tested on; the nulls (noise or Gaussian; step 0 or re-init; the passage moved;
attention null); what each returned; the record's section. **Verdict words, fixed now,** from those cells only:

| word | when |
|---|---|
| passes both | recovers its planted positive **and** beats every null it was run against |
| fails a null | a null reproduces the reading |
| fails its positive | does not recover what was planted or known |
| no positive | beat its nulls, never run on a planted or known answer |
| no null | never run against a null |

A row with two of the failures is written with both. A cell with no section to cite is "not run", never inferred.
The eight items carried to C1 at Phase 10's close are **dropped unless the table quotes the reading they refine**, and
each drop is listed.

## Unit 2: is the layer-0 cluster count a repeat count on GPT-2 Large too?

Phase 10 §1.8 found it on Pythia (clusters ≈ repeated token types at the embedding layer; HDBSCAN puts 43 % of
structureless points in clusters). The user's blog 1 read a "carrying capacity near 50" on GPT-2 Large, and that exact
check was never run there.

**Inputs.** 40 passages: the first 512 tokens of 40 of C4's held-out Pile rows (decoded with Pythia's tokenizer,
re-encoded with each model's), drawn once by seed 0 before any clustering. Models: `gpt2-large` and `pythia-410m`
(step 143000). Clouds, per passage: (i) the token-embedding table alone (GPT-2's has no position added); (ii) the
model's layer-0 state; beside, the middle and last layers. The call is `clustering.cluster_count_sweep`'s HDBSCAN
(float64 cosine, `min_cluster_size=2`).

**Statistic.** Per passage, c = HDBSCAN's cluster count, r = repeated token types (ids occurring ≥ 2 times).
ρ = Spearman(c, r) over the 40 passages; m = median c / r.

| reading, per model and cloud | when |
|---|---|
| a repeat count | m in [0.7, 1.3] and ρ ≥ 0.8 |
| not a repeat count | m outside [0.5, 2] or ρ < 0.5 |
| partly | otherwise |

**Known answer (refuses):** `pythia-410m`, cloud (i), must read "a repeat count" (§1.8). **Planted positive:** clouds of
Gaussian vectors with each passage's own repeat pattern (one vector per token id) must read "a repeat count".
**Planted null fails if** the same passages with every repeated id dropped still give c that tracks the original r
(ρ ≥ 0.5): then c follows the passage and not its duplicates.

**Lean (placed by Claude, before any output).** GPT-2 Large, cloud (i): a repeat count, 0.85. Cloud (ii) (positions
added, so twins are no longer identical): not a repeat count, 0.6.

**Not established by design.** One clustering call and setting; 40 passages of one corpus; says nothing about deeper
layers' clusters being meaningful; does not test GPT-2's other sizes.

## No `tools.design_preflight` report (argued)

There is no count rule over a null band; the known answer, plant and null above are the pipeline
run end to end.
