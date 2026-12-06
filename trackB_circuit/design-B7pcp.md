<!-- trackB_circuit/design-B7pcp.md -->
# Track B — design: B7′ (c′), a per-class position null for the kept partners

Opened 2026-12-05 on Blocked 221 (a), taken on the user's "keep working" (theirs to overrule).
Row: `docs/ROADMAP.md` §7 B7′, carried item (c′) (set at B7′ (c)'s close, `status-B.md` "B7′ (c) on
one page"). Scan: `trackB_circuit/lit-B.md` "B7′ (c′)". Math: `tools/math_checks/b7pcp_class_null.py` (3 checks pass).
Tier 1, description. **Proposed; frozen by Claude on the delegation once its `/challenge-pr` is
answered (as Blocked 220).** Everything below is fixed before any class's excess over position is
computed on real rows.

## What it asks

B7′ (c) typed the partners kept at mid-depth: induction partners mostly at 1000–4000, and from
16000 mostly offset 0 or 1 (self, previous token; 0.54–0.70 of kept). The cells persist beyond N0 as
a whole, but N0 is cell-wide. So the read could not say **whether a class's own pairs persist beyond
what the next head's offset profile gives by chance**: a previous-token pair at l kept at l + 1 is
expected whenever the head matched at l + 1 is itself a previous-token head. (c′) asks, per class
and step, for the kept share minus that chance. Done-when: per step and class, the excess with its
interval, after a gate passes.

## Objects and the statistic, fixed here

Input: B7′ (c)'s row tables `data/b7pc/2026-12-05-rows/` (sha256 in their manifest; GR passed);
the same persistent mid cells (unit 2's L or F, 7 → 8 … 19 → 20, steps 1000–143000). Each pair r
has query i, partner k at l (offset o = i − k), partner k′ at l + 1 (offset o′ = i − k′), class T of
k (B7′ (c)'s classes), kept iff o′ = o.

**Positional chance of a pair** (B7's N0, per row and within a stratum): in its stratum
s = (cell, head h, prompt q) and its 32-position bin of i (B7's `BIN`, from 16),
E_r = #{j ≠ r in the bin : o′_j = o_r} / #{j ≠ r in the bin : o′_j ≤ i_r}
(the share of the *other* rows' l + 1 offsets that equal r's l offset, among those valid at i_r,
i.e. 0 ≤ o′_j ≤ i_r; the row itself is left out, math check 2);
a row whose bin has no other valid row is left out of E and of the counts, and counted.

**Excess of class T:** X_T = Σ_r∈T (kept_r − E_r) / n_T over the class's included pairs in the
persistent cells at a step; **beside**, the kept share K_T = Σ kept / n_T and the chance C_T = Σ E / n_T.

**Interval:** the delete-one-prompt jackknife with t₆ (B7′ (c)'s, which passed its null arm; the
percentile bootstrap did not).

**Reading per (step, class):** "beyond position" when the interval's lower edge > 0, "below
position" when its upper edge < 0, else "not beyond position"; "too few" under 50 pairs.

**The family:** 8 steps × 5 classes (self, prev, ind, delim, other; dup and word have no positive
control in (c)) = 40 readings. **The question's own cells:** self and prev from 16000 (4 steps × 2).
A class's summary: "beyond position at ≥ 6 of 8", "not beyond position at ≥ 6 of 8", else mixed.

Unlike (c)'s contrast, the X_T do not sum to a constant across classes, so they are separate
questions.

## The gate, fixed here (before any real X_T)

On the real rows, with planted l + 1 offsets (the real l offsets, classes, bins and strata kept):

| arm | plant | pass |
|---|---|---|
| GP-N (null) | within each (stratum, bin), the real o′ multiset permuted across rows (pairing destroyed, profile kept); 200 seeds | per class, the rate of "beyond position" or "below position" over its eligible (seed, step) ≤ 0.05 + 2·√(0.05·0.95/n), every class with n ≥ 200 |
| GP-E (effect) | GP-N's plant, then a share f of class T's pairs set kept (o′ := o), f ∈ {0.05, 0.1, 0.2}; 10 seeds, classes with ≥ 200 pairs at a step | at f = 0.2, "beyond position" in ≥ 80 % of (seed, step); f = 0.05, 0.1 recorded |
| GP-R | E_r against a brute-force count on 3 strata per step | equal |

The gate never reads the real o′–o pairing (only each bin's o′ multiset). A failed arm stops the
read; a reserve unit may revise once (the user hears of it).

## Exit condition and budget

- **Exit:** the 8 × 5 table of X_T, K_T, C_T with intervals and the named input, after the gate
  passes; or a recorded refusal after the reserve.
- **Budget: 1 unit + reserve + close-out.** Unit 0 is this design, the scan and the math check;
  unit 1 adds `b7pcp` to `b7pc_types.py`'s row tables (CPU), runs the gate and, if it passes, the
  read. 1b is the reserve. Then the close-out.

## Fences

- E is within a prompt's bin of one head pair, so in sparse bins it is noisy (unbiased under an
  exchangeable null; the math check), not smoothed.
- A pair beyond position can still be two layers' weights agreeing (410m untied).
- Classes as (c): token relations, not meaning. 7 prompts.
