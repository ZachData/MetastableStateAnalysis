# X19h — the IOI floor and the OV turn on one axis (design)

**Opened 2026-12-19** on the user's "continue from state for a minimum of 10hrs", from `docs/EXTENDED_STATE.md` §1
row X19h (X19g″ Parked (ii); §6 note). X19g″'s close-out first labelled the row "the user's (a new hypothesis for a
closed thread)". No Blocked item or reviewer hold reserves it, though, and a new unit with its own design and budget
is how X19′, X20 and X21 opened on "continue". So it opens here; the label is corrected in the row. **Frozen at its
first commit, before any output** except the pre-freeze control and preflight below, which read no scored cell.
Tier 1, exploratory, unregistered. **Budget: 1 unit.** Exit: the reading below, or the replication gate refuses it.
**Closed 2026-12-19 at its budget: "same window"** (both floors at 1000; `status-C.md` "X19h on one page").

## The question

Dahiya and Blondin (arXiv 2610.04119, `lit-X19p.md` X19g″ addendum) find that Pythia-410M prefers the *repeated*
name on IOI, below chance, at a floor at **step 2000**, while a set of copying heads leads. It recovers as a
suppressing head (`L12H12`) engages by 3000. Track C's OV turn (C10 U1: the heads' attractive share E2 falls to its
floor around 1000–2000 on 410m) sits in the same window. **Do the two floors fall together on the same checkpoints?**
If they do, the turn has a behavioural face that a published, independent measurement already reads. If not, the two
are separate events. Either answer is an input to X19 ("why the OV turn happens"; its H1–H3) as a possible H4: the
turn as the weight-space face of copying before suppression. This unit dates the two floors and does no more; a
mechanism needs ablations (not run).

## Cells

`pythia-410m` seed 0 at **256, 512, 1000, 2000, 3000, 4000, 5000, 7000, 8000, 9000, 11000, 13000, 15000, 16000,
32000, 143000** (all cached). float32 on the 3080, TF32 off (S2's `load`).

## Measurements (fixed now)

* **IOI**: 400 prompts from 8 templates (`x19h.TEMPLATES`), 24 single-token names, seed 19124 (set sha256
  `15dc9e8d575e`); half ABBA, half BABA; the subject S repeats, the indirect object IO is the answer. Per prompt
  ld = logit(" IO") − logit(" S") at the last position. **Accuracy** = share with ld > 0, with a 2.5/97.5 %
  bootstrap over prompts (2000 draws).
* **E2**: C10 U1's per-head attractive share (`c10_u1.head_e2`, weights only, CPU) at every cell. The turn's
  curve is the **median E2 over all 384 heads**.

## The rule (fixed now)

| step | condition | output |
|---|---|---|
| 1 | t_IOI = the cell of lowest accuracy (earliest on a tie) | |
| 2 | **replication gate**: t_IOI ∈ [1000, 3000] and the upper 97.5 % bound of its accuracy < 0.5 | else **"not replicated"**, no co-location read |
| 3 | t_OV = the cell of lowest median E2 (earliest on a tie) | |
| 4 | \|log₂(t_IOI / t_OV)\| ≤ 1 | **"same window"**, else **"apart"** |

**The reading** is step 4's output, or "not replicated". **Beside, no label moves:** both curves at every cell;
Spearman ρ between accuracy and median E2 over the cells; ABBA against BABA accuracy; the mean ld; `L12H12`'s E2 per
cell; the copying set's A (below) per cell.

**Beside, a head-set comparison (description only).** At each cell, A = P(E2 of one of Dahiya and Blondin's 17
copying heads < E2 of another head), ranked against 2000 random 17-head sets (p each side, at 0.025). This was
meant as a second rule. `tools.design_preflight` refuses it: report `preflight_report.json` sha256 `cae675dfc3e6`,
values from steps 0 and 32000, neither of them scored. A planted shift of 0.2 toward repulsive on a random set is
detected in 70 % of draws, below the tool's 80 %. E2 is bimodal across heads (sd 0.40), so 17 heads cannot resolve
less. The median statistic first tried did worse: report `c14b43c68f58`, refused on power at 57 % and on a step-0
band that 96 % of trained heads leave (step 0 is a moved mark, not this design's null). So A's label is description,
and a "no difference" there is not evidence of no difference.

## The gate and known answers (before the read)

* **Positive control (read before the freeze, record written 14:52:20):** IOI accuracy at 143000 must be ≥ 0.8. It is **1.0**
  [1.0, 1.0], mean ld 3.11 (`control_143000.json`). This is the instrument's control, not a scored cell.
* **Replication** is step 2 of the rule: the published floor at 2000 has to show on this set before the dates are
  compared.
* **Known answer:** E2 at the cells C10 U1 recorded (256, 512, 1000, 2000, 4000, 8000, 16000, 32000, 143000) must
  equal its records (max |Δ| ≤ 1e-9), else the read refuses.

## No `tools.design_preflight` report for the frozen rule (argued before the freeze)

The frozen rule compares two dates on a grid; it has no null band or doses for the tool to read. What stands in their
place: (i) **a floor the rule can reach**: the replication gate is the published below-chance floor, so the rule
can fail at step 2; (ii) **a control at its ceiling** is not used to detect anything (143000's 1.0 only shows the
instrument reads IOI); (iii) **the comparison's resolution is the grid**: neighbouring cells differ by a factor of
1.07–2 from 1000 up, so "same window" (a factor of 2) can also hold for floors one or two cells apart. That is the
rule's coarseness, stated here, and not a test of mechanism. The head-set comparison's report is cited above.

## Lean (before any output)

IOI floor below chance in [1000, 3000]: 65 % (most at 2000); floor at 512 or earlier, or not below chance: 35 %.
Given replication, "same window": 80 %.

## Not established by design

One seed; one IOI set, not Dahiya and Blondin's (their templates are not copied); the dates only, with no
ablation; a factor-2 window on a coarse grid; no causal link between the copying heads and the turn (the head-set
comparison is underpowered, by the preflight).

## Code and records

`trackC_writeup/x19h.py` (`e2` CPU, `ioi` GPU, `gate`, `read` CPU), tests `tests/test_x19h.py`; records
`data/trackC/x19h/2026-12-19/` (main tree, untracked).

## Addendum, post hoc beside: the order split (the user's 15:46 pick; fixed before its output)

Description only; no label, no rule, and X19h's reading does not move. *(#489 round 4: the 2000 split itself was already on record (`reading.json`, the Parked line) when this was fixed; the per-step split was not.)* On the stored per-prompt ld at every one of the
16 cells (`ioi/step<s>.json`), split the 400 prompts by order (ABBA: IO first in the pair, 200; BABA, 200): accuracy and
mean ld per order, and the difference ABBA − BABA in accuracy with a 95 % bootstrap CI (2000 resamples within each order,
seed 19126). Beside it, the same split per template (8 × 2 cells of 25) at the floor (1000, 2000) only. Code
`trackC_writeup/x19h_order.py`; record `data/trackC/x19h/2026-12-19/beside_order.json`.
