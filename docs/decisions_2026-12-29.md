# The older open decisions, with a recommendation each (2026-12-29)

For the user (picked 12-29, "Old decisions memo"). **Decided 2026-12-30: all as recommended; paper §6 wording A** (`docs/state_log.md`). Full texts: `docs/state_log.md`;
the live rows: `docs/EXTENDED_STATE.md` §5. A reply like "as recommended" or "as recommended, except 7" is enough.

## Short version

Only one of these changes what could happen next (7). The rest either have nothing waiting on them or are
settled by something that has since happened.

| # | the question | recommendation | what deciding it unblocks |
|---|---|---|---|
| 7 | which held-out model carries `P-I7` or the first Phase 8 registration | register nothing there yet | nothing until a harness exists |
| 9 | how `P-S1` fixes its cluster count | from step 0 only, per layer, 1600 draws | a runnable `P-S1` |
| 5 | is `model` the right unit for `P6-R4` on Pythia | yes; append the note | `P6-R4`'s unit |
| 2 | which prompts `P-I1` is scored on | the 7 it was calibrated on | nothing yet (two other choices also block it) |
| 6 | which runs `P-T1` / `P-M1` are scored on | decide when the run is scheduled; close the row | nothing |
| 11, 19 | Phase 1d's open readings | close with 1d's pause | nothing |
| 40 | `F14`: dropped from Phase 10, or run after it | close: Phase 10 closed without it | nothing |
| 78 | does "training adds nothing" imply `P-A5`'s null | leave unshown, keep the caveat | nothing |
| 158, 163 | paper §7's post-hoc paragraph; training symmetry | keep the paragraph; leave the symmetry items in ROADMAP | nothing |

## 7 · The held-out rung

`pythia-1b` and `pythia-1.4b` are reserved until a prediction naming them is registered. 70m was explored on
09-11 before `P-I7`'s rung was called, so it is spent for `P-I7`. 1b has been measured on the induction axis by two
outside groups, so 1.4b is the cleaner rung (a rule that would call 1b spent was proposed, not adopted;
`p8_scale_ladder/status-8.md`). Both `P-I7` and any Phase 8 invariant want 1.4b; 1b is the second choice for either.

- **Recommend:** register nothing on a reserved rung until a harness and its null exist. `P-I7` has neither
  ("needs-null, nothing built", `p7_motifs/status-7.md`). A rung is spent once; spending it on the order things
  were written is the thing to avoid.
- `P-ST1` is not part of this: you dropped it from the choice on 12-10.
- **The alternative:** give 1.4b to `P-I7` now and build toward it. Choose that if you want the next phase to be
  confirmatory rather than exploratory.

## 9 · `P-S1`'s cluster count

`P-S1` asks whether trained cluster centroids are closer to a spherical design than step-0 ones. It refuses when
the two sides have different cluster counts, because the count alone moves the statistic.

- **Recommend:** per layer, take k from the **step-0** side's HDBSCAN count, re-cluster both sides at that k, and
  use 1600 null draws (the default 500 cannot reach the bar: largest E 11.2). Written as an amendment before the
  run. (`docs/PHASE_SYNTHESIS.md` §3.2 words this two ways, "the trained arm's count, chosen from step 0 only";
  this is the clean one.)
- **Risk:** where step 0 has one cluster or mostly noise, that layer has no k and drops out. Count those layers
  before the rule freezes.
- **What it cannot do:** reverse `H-RESIST`'s current decision. One failing factor halves E; it would take 7.

## 5 · `P6-R4`'s unit

The registry says `model` is the unit. `P6-R4`'s null draws one random basis per layer, of that layer's
`u_s` width, from generators seeded alike (`p6_subspace/r2_r4_null.py`, `_draw_rngs`, `random_subspace`; read
12-29). So two layers share a draw exactly where that width (and the model width) match, and are effectively
independent otherwise. (The paired two-subspace draw is `P6-R2`'s, retired.)

- **Recommend:** keep `model` (conservative: the calibration keeps it at nominal at zero correlation) and append to
  the entry's notes: "the draw is shared between layers only where their `u_s` widths match". The
  registry edit is yours.

## 2 · `P-I1`'s prompts

The scorer refuses while 12 held-out prompts have a full sweep on disk.

- **Recommend:** score on the 7 prompts it was calibrated on, as for `P-I5`'s pinned battery (its `L0H3` entry you declined on 12-10, which does not bear on this); the 12 stay held out.
- It still will not produce a p-value until two further choices are made (which heads are scored; the shape of the
  relay-count null). If you do not expect to make those, the honest alternative is to leave `P-I1` as
  "insufficient" and close this row.

## 6 · Which runs `P-T1` / `P-M1` are scored on

No such run is scheduled: Phase 2d's fresh run waits on a β producer that does not exist
(`p2d_operator_activation/status-2d.md`).

- **Recommend:** close the row. The question is already an open thread on 2d's card, and the session that
  schedules the run must answer it before the run.
- The second half (ten `data/analysis/` scripts defaulting to the main tree) is moot since 12-20: there is one
  tree.

## 11, 19 · Phase 1d

1d is paused (10-06). Its open points (the trained readings, whether L0 belongs, that 19's pass tests the plateau
rule and not (b)) matter only if it restarts.

- **Recommend:** close both rows; they stay written in `p1d_cluster_ensemble/status-1d.md`.

## 40 · `F14`

Phase 10 closed on 10-11 without running it. Whether it ever runs is part of 7 (`docs/ROADMAP.md` §10 item 3).

- **Recommend:** close 40.

## 78 · `P-A5`'s null

`H-RESIST` reads "reject" on `P-A5` alone, which tested whether a date is shared across seeds against a
uniform-location null. Nothing shows that "training adds nothing" implies that null (`claims/CLAIMS.md`).

- **Recommend:** spend no unit. Measuring it needs a model of what an untrained network's count series would do
  over training, which would be an assumption of mine. Keep the caveat attached, and do not cite `H-RESIST`'s
  decision as evidence (the paper does not).

## 158, 163

- **§7's paragraph read after the label:** keep it. It says it is post hoc, and the registered replicate pair
  that follows it in the paper reports which readings held. Copying into Overleaf is yours.
- **Training symmetry (b′), (c), (d):** leave them in ROADMAP's "Training symmetry" row, unscheduled; close the
  row here.

## Paper §6: the sentence that rests on one control draw

The sentence now (`trackC_writeup/paper/main.tex`, "Neither edit undoes the break"): *"Under (a) V is lower than its
controls at none of the five labelled steps and higher at 512 and 143 000; under (b) it is as its controls at every
step."*

What the records show at step 2000 (`data/trackC/audit1228/s2ctl.json`): unedited V = 61; symmetrised V = 29; the
40 controls fixed before the reading span 29–42 (the edit ties the lowest, so "as its controls"); 40 drawn later by
the audit span 31–42 (the edit is below all of them). Of 80, one is as low. The headline stands either way: 29 is
far from the 0 the model had before the break.

| | replacement | what it costs |
|---|---|---|
| **A (recommended)** | *"Under (a) V is higher than its controls at 512 and 143 000, and by the rule fixed in advance lower than them at none of the five labelled steps. Step 2000 is the edge of that: the edit takes V from 61 to 29, equal to the lowest of its 40 controls and below all of a second 40 drawn afterwards (31--42). Under (b) V is as its controls at every step."* | two sentences; a reader sees how close it was |
| B | *"Under (a) V is higher than its controls at 512 and 143 000. At 2000 the edit (V = 29, unedited 61) is at the bottom of random edits of its size, with 1 of 80 as low; at the other labelled steps it is inside or above them. Under (b) V is as its controls at every step."* | drops the registered wording for a pooled count nobody fixed in advance |
| C | leave the sentence, add a footnote with A's second sentence | the body still reads more firmly than the data |

Figure 3 plots the first 40 only; its caption needs no change under A or C. I have not edited the paper.
