# P-I5 on `L0H3`: the re-registration, drafted (Blocked 2)

**Status:** draft, 2026-12-04. The registry edit is the user's (Blocked 2,
decided 2026-12-03: "re-register P-I5 on `L0H3` with the pinned battery
`e77b5528f536`; Claude drafts the entry"). Nothing here touches
`claims/registry.json`. Three problems below are found while drafting; each
changes what a pass would mean, so they are put to you before the entry is.
Revised 2026-12-04 after `/challenge-pr` on #446: problem 3 holds for every
head on every pair set, so the recommendation changed from (a) to (c).

## What is already seen on `L0H3` (pythia-70m)

| read | value | where |
|---|---|---|
| same-token attention ("attends to an earlier copy of my own token") | 0.906 / 0.957 | `PROJECT.md` §3.26 item 2; `data/analysis/prev_token_profile_pythia-70m.json` |
| catalogue ΔNLL, **zero-ish (`ov`) ablation**, step 16000 | −0.839 (ablating it *improves* the readout) | §3.26; `status-8.md` "The self-repair chain at 70m"; `data/analysis/redundancy_catalog_pythia-70m_step16000.json` (`585192e25337`) |
| catalogue ΔNLL, **`mean` ablation** (P-I5's mode), step 16000 | **+2.744** (ablating it *hurts*); top 5 by \|ΔNLL\| (`L2H1`, `L0H3`, `L3H1`, `L3H6`, `L3H5`) | §3.15 table; `data/analysis/redundancy_catalog_pythia-70m_step16000_mean.json` (`351875ed3577`), read 2026-12-04 for this draft |
| P-I5's own statistic (joint geometric / logit, intersection-union) | **never computed** | no record in `claims/calibration/p_i5_*.json` or `data/` names `(0, 3)` |
| what that statistic would read | **largely predictable**: the logit half from +2.744 (a head that load-bearing moves the next-token distribution under mean ablation); the geometric half from problem 3 (the control is the smaller arm by construction) | below |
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
- `notes`: "Registered 2026-12-?? on `L0H3` (Blocked 2), beside `P-I5`, not
  replacing it: `P-I5`'s statement is about an induction head and 70m has
  none to ablate (§3.26), so a same-token head is a different claim. Seen
  before this entry: `L0H3`'s same-token attention and its catalogue ΔNLL at
  16000 (−0.839 zero-ish, +2.744 mean), which makes the logit half largely
  predictable; not seen: this statistic on `L0H3`."
- A **new id** (e.g. `P-I5b`) **beside** `P-I5`; `P-I5` stays `active` and
  parked, statement and `L3H6` record untouched (`/challenge-pr` on #446,
  finding 2: superseding it would quietly drop the project's one
  interventional induction test while looking as if the question moved).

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
3. **The geometric arm favours the real ablation for any head, on any pair
   set** (as first drafted this was said of `L0H3`'s same-token pairs only;
   `/challenge-pr` on #446, finding 1, showed it is general). In the head's
   slice, mean ablation moves a pair (q, k) relative to each other by
   `o_k − o_q` (norm `|o_q − o_k|`); the control (`clean + r·|m − o|`, one
   direction `r` for every position) moves it by `r·(|m − o_q| − |m − o_k|)`,
   whose norm is at most `|o_q − o_k|` by the reverse triangle inequality
   (`tools/math_checks/p_i5_control_differential.py`: exact, and on iid
   Gaussian draws at d_head 64 the control's is a median 0.075 of the real's,
   never above 1). A pair's distance can change by no more than its relative
   displacement, so the control is the smaller arm by construction: it is
   matched to the real arm per position, not per pair, and the readout sees
   pairs. This is consistent with §3.33 (uninvolved `L4H6`, `L5H3` pass the
   gate `L3H6` passes) but not shown to be its cause. At layer 0 it is
   sharper: with rotary positions and a parallel residual
   (`use_parallel_residual` True), two same-token positions are identical
   entering block 0 and differ after it by attention only (one synthetic
   sentence, "The cat sat on the mat because the cat was tired and the mat
   was warm.", the two " cat"s, step 143000: 0.0 in, 2.943 out, 2.9e-7 left
   after the attention output's difference), so the real arm removes
   `L0H3`'s whole share of that difference.

So the problem open since §3.33–§3.34, **the control does not discriminate**,
has a named mechanism, and no configuration choice (head, pair set, layer)
avoids it. `CLAUDE.md`'s calibration gate asks for a planted null first; on
this argument, other layer-0 heads would be expected to pass it.

## Options (yours)

- **(a) Fix the control first, then a new entry beside `P-I5`.** A design
  unit: a control matched per pair, not per position (for example an
  independent random direction at each position, so the pair's relative
  displacement is comparable to the real arm's), and/or §3.34's later-layer
  readout; calibrated on uninvolved heads (they must fail) before any
  `L0H3` number; then `P-I5b` on `L0H3` as a same-token head, pair set
  chosen in the design. About 1–2 units, GPU minutes.
- **(b) Register as decided**, problems 1–3 in `notes`. Both halves are
  largely predictable before the entry, so a pass would say little.
- **(c) No new entry now.** `P-I5` stays `active` and parked (statement and
  `L3H6` record untouched; not withdrawn); (a)'s control redesign goes to
  ROADMAP as an unscheduled item. Withdrawing `P-I5` instead (as CLAIM-C)
  is the stronger form: 70m has no ablatable induction head, and 410m's
  `L7H8` is on an exploration rung.

**Recommended: (c).** No configuration avoids problem 3, so an entry now
would register a known pass; (a) is the way to a real test, but it is
research the paper-first proposal (Blocked 214) would put after the paper.
Least sure of: whether (c) should withdraw rather than park.

## Re-run (the checks above)

From `../Mets-work`, with `METS_REPO=$PWD METS_DATA=<main>/data HF_HOME=<main>/data/hf
HF_HUB_OFFLINE=1`: tokenise each `p_i5_battery(core.config.PROMPTS)` text with
the 70m tokenizer; count `induction_candidates(ids, 2)` and
`same_content_candidates(ids, ind, 2)`; for the synthetic sentence, hook
`gpt_neox.layers[0].attention`'s output and compare `hidden_states[0]`,
`hidden_states[1]` and the hook's output at the two " cat" positions.
