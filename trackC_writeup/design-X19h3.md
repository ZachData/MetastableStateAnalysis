# X19h‴ — the OV-sign edit at IOI's floor on a second seed, heads picked by one-head replacement (design, 2026-12-24)

**Opened 2026-12-24** on the user's pick ("X19 leftovers", `state_log.md` "Decided 2026-12-24 17:35"); frozen by Claude,
delegated the same day, before any output. Tier 1, unregistered. Scan: none new; Dahiya and Blondin (arXiv
2610.04119), its selection section read 2026-12-24 by a fetch agent. Budget: 1 unit.

## Why

X19h″'s Parked (and `design-X19h2.md` "Not established"): one seed, and the floor set was picked on direct writes,
not the paper's criterion. **Correction to that reading:** the paper's 17 copying heads were themselves picked by
replacing one head at a time, so X19h″'s "paper" set already is that criterion, on their prompts and their seed. What
is left: (1) does the criterion, run on our prompts, find their heads; (2) on **seed 1**, where no head list exists,
does the OV-sign edit at the floor reach IOI. The turn-sized edit (the third parked variant) is **not run**: which
half of the negative eigenvalues to reflect is an arbitrary choice with no known answer.

## Head selection, per seed, at step 2000

| step | rule |
|---|---|
| replacement | one head's output **at the last position only** is replaced by its mean over 200 control prompts (the eight templates with a third name as subject, seed 19127). The paper uses a control mean at evaluation and does not say what its screen uses |
| screen | on the first 200 of the seed-19125 IOI prompts: keep a head if replacing it raises **both** mean ld = logit(IO) − logit(S) and mean log p(IO). The paper's margin also takes a third name; our prompts have none |
| rank | survivors by the gain in mean ld on the other 200 |
| set | the top 17 (all survivors if fewer) |

## The edit test (X19h″'s, unchanged)

Read set X19h's 400 prompts (seed 19124, `15dc9e8d575e`); steps 1000 and 2000; edits **t** (eigen-flip) and **z**
(half flip); nulls N1 (40 same-size random edits on the set's heads) and N2 (40 size-matched flips of other heads in
the same layers); a cell is "raises" / "lowers" if Δ_edit is above / below all 80 nulls, else "inside"; per edit over
the two steps: the shared label, else "partial". Headline: "reaches IOI" / "single cells" / "not shown".
**A step counts only if the base accuracy there is below 0.5** (there is a floor to speak of); with no such step the
seed reads "no floor".

## Known answers and gates (each refuses)

1. The heads' writes plus the dense bias rebuild the attention output (`x19g2.known_answers`).
2. For one head of the last layer, replacing its output by zero at the last position equals zeroing its columns of the
   output map (ld within 10⁻⁴ per prompt).
3. **The screen is the paper's criterion:** seed 0's set shares ≥ 6 of the paper's 17 (chance ≈ 0.75). If it does
   not, seed 1 is not read.
4. X19h″'s: hooked base reproduces the unhooked pass; the arm and z known answers; hook read-back; on seed 0 the
   unhooked ld equals X19h's records.

**Planted effect and null:** X19h″'s rule is reused as it stands; its nulls are its planted-free comparison, and
X19h′'s own records show the instrument moving ld (7 of 8 cells beyond the other-head null).

**Lean (Claude, before any output).** Gate 3 passes 0.85. Seed 0 (our heads): "not shown" 0.75. Seed 1: "not
shown" 0.7.

## Not established by design

Two seeds of one width; our templates; the screen's replacement type is a choice; nothing about why the turn happens.

## No `tools.design_preflight` report (argued)

The rule is X19h″'s rank rule against 80 nulls, unchanged.

## Code and records

`trackC_writeup/x19h3.py` (`select`, `run`, `gate`, `read`); records `data/trackC/x19h3/2026-12-24/`.
