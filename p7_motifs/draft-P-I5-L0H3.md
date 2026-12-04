# P-I5 on `L0H3`: the re-registration, drafted (Blocked 2)

**Status:** draft, 2026-12-04. The registry edit is the user's (Blocked 2,
decided 2026-12-03: "re-register P-I5 on `L0H3` with the pinned battery
`e77b5528f536`; Claude drafts the entry"). Nothing here touches
`claims/registry.json`. Three problems below are found while drafting; each
changes what a pass would mean, so they are put to you before the entry is.

## What is already seen on `L0H3` (pythia-70m)

| read | value | where |
|---|---|---|
| same-token attention ("attends to an earlier copy of my own token") | 0.906 / 0.957 | `PROJECT.md` §3.26 item 2; `data/analysis/prev_token_profile_pythia-70m.json` |
| catalogue ΔNLL, **zero-ish (`ov`) ablation**, step 16000 | −0.839 (ablating it *improves* the readout) | §3.26; `status-8.md` "The self-repair chain at 70m"; `data/analysis/redundancy_catalog_pythia-70m_step16000.json` (`585192e25337`) |
| catalogue ΔNLL, **`mean` ablation** (P-I5's mode), step 16000 | **+2.744** (ablating it *hurts*); top 5 by \|ΔNLL\| (`L2H1`, `L0H3`, `L3H1`, `L3H6`, `L3H5`) | §3.15 table; `data/analysis/redundancy_catalog_pythia-70m_step16000_mean.json` (`351875ed3577`), read 2026-12-04 for this draft |
| P-I5's own statistic (joint geometric / logit, intersection-union) | **never computed** | no record in `claims/calibration/p_i5_*.json` or `data/` names `(0, 3)` |
| this draft's checks (below) | tokenization-only pair counts; one synthetic sentence through block 0 | `/tmp` script, not kept; re-run recipe below |

§3.26's "ablating it *improves* the readout" holds under zero-ish ablation
only; under `mean`, the mode §3.15 requires at 8 heads a layer and the mode
P-I5 uses, `L0H3` is the second most load-bearing head (a correction to
Phase 8's text, recorded in `status-8.md` "Corrections received").

P-I5's real run on `L3H6` (p = 0.0312 under intersection-union, §3.38) and
its validation (§3.33–§3.34) are seen too; they read `L3H6`, `L4H6`, `L5H3`.

## The entry as drafted (fields that change; the rest as registered)

- `statement`: "Ablating **`L0H3`, pythia-70m's same-token head**, changes the
  pairwise-distance distribution among the particles it couples (the matched
  positions), not only the logit at the copied token." *(See problem 1.)*
- `instrument`: `p7_motifs/p_i5_ablation.py` with `target_head=(0, 3)`,
  `hidden_state_index=1`, `ABLATION_MODE="mean"`, `pythia-70m-step143000`,
  battery `p_i5_gate.p_i5_battery` (`e77b5528f536`). *(Pair set: problem 2.)*
- `gate`: `p7_motifs.p_i5_gate:intersection_union_pvalue`, unchanged.
- `notes`, prepended: "Re-registered 2026-12-?? on `L0H3` (Blocked 2): the
  2026-09-16 entry named `L3H6`, whose induction score is 0.009 (§3.32;
  `status-7.md` Corrections 2026-09-24). Seen before this entry: `L0H3`'s
  same-token attention and its catalogue ΔNLL at 16000 (−0.839 zero-ish,
  +2.744 mean); not
  seen: P-I5's statistic on `L0H3`. The `L3H6` entry is superseded by this one."
- The old row: `status` → `superseded`, `superseded_by` → the new id (a new
  id, e.g. `P-I5b`, keeps the `L3H6` record readable; reusing `P-I5` would
  overwrite a registered statement).

## Three problems, found while drafting

1. **`L0H3` is not an induction head.** A layer-0 head cannot compose with a
   previous-token head; it matches on the embeddings (§3.26 item 2). P-I5's
   registered statement says "an induction head". Keeping that wording on
   `L0H3` registers a statement the target does not fit, the same defect as
   `L3H6` (score 0.009) in a new form.
2. **P-I5's matched positions are not the pairs `L0H3` couples.** The
   instrument's pairs are `core.battery_structure.induction_candidates`:
   `ids[key−1] == ids[query−1]`, the induction pattern. `L0H3` attends to
   `ids[key] == ids[query]`. On the pinned battery the two sets barely meet
   (tokenization only; counts match P-I5's `L3H6` record where both exist):

   | prompt | induction pairs | of them same-token | same-token, not induction |
   |---|---|---|---|
   | short_heterogeneous | 1 | 0 | 2 |
   | wiki_paragraph | 1598 | 133 | 1479 |
   | sullivan_ballou | 2038 | 124 | 1924 |
   | paper_excerpt | 554 | 29 | 534 |
   | homer_iliad | 2518 | 97 | 2421 |
   | hdbscan_code | 426 | 76 | 365 |
   | camus_letranger | 963 | 94 | 884 |
   | latex_monograph | 2873 | 642 | 2231 |

   So on the registered pairs 78–100 % of what is read is positions `L0H3`
   does not couple by its pattern.
3. **On same-token pairs at `hidden_states[1]` the geometric arm reads
   `L0H3`'s own output, nearly by construction.** Pythia has rotary
   positions and a parallel residual (`use_parallel_residual` True, checked),
   so two positions holding the same token are identical entering block 0
   and their difference after it is attention only. Measured on one
   synthetic sentence ("The cat sat on the mat because the cat was tired
   and the mat was warm.", the two " cat"s, step 143000): input difference
   0.0; difference after block 0 2.943; minus the attention output's
   difference, 2.9e-7. Mean ablation puts one constant in `L0H3`'s slice at
   both positions, so the real arm removes exactly `L0H3`'s share of that
   difference. A geometric effect is then close to guaranteed whenever the
   head attends differently from the two positions; it says little about
   "particles it couples" beyond the attention pattern already seen.

And the problem that was open before this draft: **the control does not
discriminate** (§3.33–§3.34: uninvolved `L4H6` and `L5H3` pass the gate
`L3H6` passes; the structured control fails the same way). Nothing since has
fixed it, and `CLAUDE.md`'s calibration gate asks for a planted null before a
rule freezes.

## Options (yours)

- **(a) Register on `L0H3` after a calibration on its configuration**, with
  problem 1's wording ("same-token head") and the pair set chosen by you:
  (a1) same-token pairs (`L0H3`'s own; problem 3 applies), or (a2) induction
  pairs (as registered; problem 2 applies). Before the entry: `p_i5_validation`'s
  negative controls at the chosen configuration (other layer-0 heads, e.g.
  the lowest same-token scorers; no `L0H3` statistic computed), ≈ minutes on
  the GPU. If uninvolved heads still pass, the entry is not registered and
  (c) follows.
- **(b) Register as decided, wording and pairs unchanged**, problems 1–3 in
  `notes`. A pass would not mean what the statement says.
- **(c) Withdraw P-I5** (`status: withdrawn`, as CLAIM-C): 70m has no
  ablatable induction head, and the control's specificity is unsolved.
  410m's matcher `L7H8` is the other target, but 410m is an exploration
  rung (`CLAUDE.md` "Name the family").

**Recommended: (a) with (a1), calibration first.** It keeps your decision's
target and battery, makes the statement true of the head, and lets the
already-known control failure decide whether an entry is worth making before
anything on `L0H3` is computed. Least sure of: whether (a1) still tests the
transport reading at all (problem 3); if you judge it does not, (c).

## Re-run (the checks above)

From `../Mets-work`, with `METS_REPO=$PWD METS_DATA=<main>/data HF_HOME=<main>/data/hf
HF_HUB_OFFLINE=1`: tokenise each `p_i5_battery(core.config.PROMPTS)` text with
the 70m tokenizer; count `induction_candidates(ids, 2)` and
`same_content_candidates(ids, ind, 2)`; for the synthetic sentence, hook
`gpt_neox.layers[0].attention`'s output and compare `hidden_states[0]`,
`hidden_states[1]` and the hook's output at the two " cat" positions.
