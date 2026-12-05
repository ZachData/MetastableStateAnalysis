<!-- trackB_circuit/design-B7pc.md -->
# Track B — design: B7′ (c), which tokens the kept partners are

Opened 2026-12-05 on Blocked 219 (a), taken on the user's "keep working" (theirs to overrule).
Row: `docs/ROADMAP.md` §7 B7′, carried item (c) (set at B7′'s close, `status-B.md` "B7′ on one
page"). Scan: `trackB_circuit/lit-B.md` "B7′ (c)". Math: `tools/math_checks/b7pc_mh_contrast.py` (5 checks pass).
Tier 1 throughout: exploratory, unregistered, description; 410m is an exploration rung. **Revised after
`/challenge-pr` on #458 (accept with changes, findings 1–5 taken), then frozen by Claude on the
user's delegation (overrulable; whether 219 (a) hands the freeze over is Blocked 220);** everything below is fixed before any kept partner is typed on real attention, and what the code
leaves open is fixed in `b7pc_types.py`'s docstring before any output.

## What it asks

B7′ found that, with each prompt's second sinks dropped, a token's top partner at mid-depth stays
the same from layer l to l + 1 beyond position and beyond distant layers (57 of B7's 84 mid L cells
stay L or F; over the steps read, the persistent mid cells are 62 cell-steps, the set this reads). Its page could only say the kept partners are "non-sink": R2 drops whatever a quarter
of a head points at, and N0 takes out offsets. **(c) asks what the kept partners are, in the
classes the literature names, and whether a class is kept more often than it is switched**, within
the same head, prompt and cell. Done-when: per step and class, the kept partners' share and the
stratified kept-against-switched contrast with its interval, after a gate passes.

## Objects, fixed here

| object | definition |
|---|---|
| input | unit 2's records `data/b7p/2026-12-05-unit2/step<S>.json` (`b7p_sink.py` `bd83612f33fe`), their 252 input files (each sha256 equal to the record's, else refuse), the tokenizer `EleutherAI/pythia-410m` on `core.config.PROMPTS` (each prompt's length equal to the record's `n`) |
| rows | per prompt and step, `b7p_sink.sink_stage` on the stored attention (the same code, so the same drop); S_q must equal the record's keys, else refuse. Partners `part` (L, H, R) after the drop |
| cells | the mid cells (7 → 8 … 19 → 20) that unit 2 described L or F (the "persistent" class; F and L are not told apart, B7′'s page), steps 1000–143000 (none at 512) |
| pairs | per cell, each entering head h (the record's `heads.enter`), each prompt q, with h* = the record's `heads.hstar[q][h]` (the fold that leaves q out): the rows i jointly condensed in (l, h) and (l + 1, h*). **Kept**: `part[l, h, i] == part[l + 1, h*, i]`; **switched**: otherwise |
| reproduction | per cell, Σ kept / Σ joint over entering heads and prompts must equal the record's P (row 0) to 1e-12 and its `joint_rows` exactly, else refuse |
| class of a partner key k of query i | the first that applies, on token ids t and their decoded strings (keys are 1..i, so k = i, the token itself, is a partner; Pythia adds no start token, so t[0] is real text): **self** k = i; **prev** k = i − 1; **dup** k < i and t[k] = t[i]; **ind** t[k − 1] = t[i] (k ≥ 1); **word** no token of k + 1 … i starts with whitespace and none is a delimiter (i continues the word k is in); **delim** k's string, stripped, holds no letter or digit (punctuation, brackets, whitespace, newline); **other** |
| a pair's class | the class of its partner at l (k = `part[l, h, i]`) |

The classes follow the head types named in the scan (previous-token, duplicate-token, induction,
subword-joiner, delimiter), with **self** first (#458, finding 1: without it a token that is its
own partner would read "dup"); "other" is everything else, the content partner proper.

## The statistics, fixed here

Stratum s = (cell, entering head, prompt). In s: n₁ kept, n₀ switched, N = n₁ + n₀; for class T,
a = kept of class T, b = switched of class T.

- **Composition (the plain answer, with the contrast the headline):** the share of each class
  among kept pairs, Σ a / Σ n₁, per step over the persistent mid cells, with the same bootstrap
  interval (#458, finding 4).
- **Contrast D_T (the family):** the Mantel–Haenszel risk difference
  D_T = Σ_s (a·n₀ − b·n₁)/N ÷ Σ_s n₁·n₀/N, i.e. the class's share among kept minus among switched,
  within strata. A pooled difference is not used: when heads differ both in P and in their class
  mix, a pooled share separates kept from switched even when no head prefers a class (Simpson; the
  math check builds a two-stratum example).
- **Interval:** B7's prompt bootstrap, 2000 draws, seeds `seed_for("B7", "read", step)` (unit 2's),
  multiplicities M over the 7 prompts applied to each stratum's sums; h* and the entering set held
  at the record's (as unit 2's `P_eq`). Percentile 2.5–97.5 %.
- **Reading per (step, class):** "kept more" when the interval's lower edge > 0, "switched more"
  when its upper edge < 0, else "no difference shown"; "too few" when Σ (a + b) < 50 (placed, B7's
  MIN_JOINT) or Σ n₁·n₀/N = 0.

**The family:** 8 steps (1000, 2000, 4000, 8000, 16000, 32000, 54000, 143000) × 7 classes = 56
readings, at a 95 % interval each. **The 7 contrasts at a step sum to 0 exactly** (Σ_T a = n₁,
Σ_T b = n₀; math check 5, #458 finding 2): they are one split of the kept-minus-switched
difference across classes, not 7 questions, so a class read "kept more" forces the rest down in
sum, and the summaries are read together. **A class's summary** is "kept more at ≥ 6 of the 8
steps", "switched more at ≥ 6", or "mixed / none"; any other pattern is a lean. **A summary also
holds with the cell carrying the most rows at each step left out** (#458, finding 4: 7 → 8 holds
about a quarter of the rows); if not, it is printed "carried by one cell".

**Beside, not in the family:** each class's keep rate Σ a / Σ (a + b) with its interval; per
prompt the composition; kept and switched partners' offsets (0, 1, 2–4, 5–16, 17–64, > 64), each
bin's keep rate; the 10 most frequent kept partner tokens per step; the same table on the 13–15 band
and on the mid R cells (B7′'s page, finding 1 of #457).

## The gate, fixed here (before any real kept label is read)

The gate runs on the real design points: the real joint rows, their real classes and each stratum's
real N. It replaces the kept labels by planted ones and never reads the real labels.

| arm | plant | pass |
|---|---|---|
| GN (null) | in each stratum, n₁ of its N rows chosen kept at random (the real n₁, type-blind; the hypergeometric null of the math check); **200 seeds** (CPU; #458, finding 3: 20 seeds left the bar's own failure rate at 12–19 %) | **per class**, its false rate over the 200 seeds × 8 steps where it is not "too few" ("kept more" or "switched more") ≤ 0.05 + 2·√(0.05·0.95 / n) on its n eligible readings; every class with n ≥ 200 must pass; the per-class rates and their spread over seeds are recorded |
| GE (effect), per class with ≥ 200 rows at a step | in each stratum, a row of class T is kept with log-odds + Δ over the rest, Δ ∈ {0.5, 1, 2}, the stratum's n₁ preserved (a Wallenius draw, as `numpy`'s `multivariate_hypergeometric` cannot weight; fixed in code); 10 seeds | at Δ = 2, "kept more" for T in ≥ 80 % of (seed, step) with T eligible; Δ = 0.5, 1 recorded (the dose curve) |
| GR (reproduction) | the reproduction check above at every cell | every cell equal |

A failed GN or GE stops the read: the reserve unit revises the interval (a stratum bootstrap within
prompts beside, or prompts as the only unit with a t interval), re-gates, and the user hears of it.

## Exit condition and budget

- **Exit:** the 8 × 7 table of composition and D_T with intervals and the named input, the beside
  columns, after GN, GE and GR pass; or a recorded refusal after the reserve.
- **Budget: 2 units + reserve + close-out.** Unit 0 is this design, the scan and the math check.
  Unit 1 builds `trackB_circuit/b7pc_types.py`, writes the row tables (GPU, stored arrays, about
  the time of unit 2's loads), runs the gate on them (CPU) and, if it passes, the read. Unit 1b is
  a reserve, spent only if the gate fails. Then the close-out page.
- **Compute:** stored arrays only, no forward pass; the 252 files loaded once into per-step row
  tables (`data/b7pc/<date>/rows<S>.npz`, main tree), which the gate and the read both use.

## Fences

- Classes are token relations, not meaning: "dup" can be a function word repeated; "other" holds
  syntax and semantics alike. A class kept more says which relation survives depth, not why.
- 410m is untied: a kept partner can be two layers' weights agreeing (B7's fence).
- The 7 prompts, rows after the drop only (6–19 % of B7's), F and L pooled.
- h* is held at the sample's in the draws, so the interval omits the matching's variation (unit 2
  showed it moves descriptions near a boundary; its `P_eq` beside).

## Unit 1b, the reserve (fixed 2026-12-05 after unit 1's gate, before the re-gate's output)

**Why:** unit 1's gate (`data/b7pc/2026-12-05-gate/gate.json`, main tree) passes GR (every cell's P
and joint rows reproduce unit 2's, at all 8 steps) and GE (every eligible class "kept more" in 100 %
of draws at Δ = 2), but **fails GN**: under type-blind planted labels the prompt bootstrap's
percentile interval reads a difference in 0.11–0.14 of eligible readings per class, against bars of
0.061–0.063. With 7 prompts the percentile bootstrap is too narrow (a known small-cluster bias:
its variance carries the factor (Q − 1)/Q and its percentiles no t correction). The read did not
run; no real kept label was read.

**The revision (the design's own second option, "prompts as the only unit with a t interval"):**
every interval (D_T, composition, keep rate) becomes the delete-one-prompt jackknife over the 7
prompts, SE² = (Q − 1)/Q · Σ_q (θ₍₋q₎ − θ̄)², with θ₍₋q₎ the same statistic on the other 6 prompts'
strata, and interval θ ± t₀.₉₇₅,₆ · SE (t = 2.447). Readings, "too few", the summaries, the
leave-one-cell-out and every gate arm and bar are unchanged; GN and GE are re-run on the same row
tables. If GN fails again, the reserve is spent: the unit closes with a recorded refusal and the
interval question goes to the user.
