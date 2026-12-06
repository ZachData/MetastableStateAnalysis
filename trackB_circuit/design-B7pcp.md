<!-- trackB_circuit/design-B7pcp.md -->
# Track B — design: B7′ (c′), a per-class position null for the kept partners

Opened 2026-12-05 on Blocked 221 (a), taken on the user's "keep working" (theirs to overrule).
Row: `docs/ROADMAP.md` §7 B7′, carried item (c′) (set at B7′ (c)'s close, `status-B.md` "B7′ (c) on
one page"). Scan: `trackB_circuit/lit-B.md` "B7′ (c′)". Math: `tools/math_checks/b7pcp_class_null.py` (4 checks pass).
Tier 1, description. **Revised after `/challenge-pr` on #461 (findings 1–4 taken), then frozen by
Claude on the delegation (as Blocked 220; overrulable).** Everything below is fixed before any class's excess over position is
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

**Positional chance of a pair** (revised after `/challenge-pr` on #461, findings 1–3; see "Revision
before freeze" below): in its stratum s = (cell, head h, prompt q), over the stratum's rows with
i ≥ 16 (B7's N0 start),
E_r = #{j ≠ r in s : o′_j = o_r} / (N_s − 1)
(the share of the *other* rows' l + 1 offsets that equal r's l offset; the row itself is left
out, math check 2; no validity restriction, so the gate's within-stratum permutation is exactly
the null E_r is unbiased under, math check 1). **No position bin:** B7's 32-position bins hold a
median of 2 rows here, so E_r was undefined or 0 by construction for about half of the
self/prev rows (counts in "Revision before freeze"). Beside: E_r restricted to offsets valid at
i_r (0 ≤ o′_j ≤ i_r), as a sensitivity.

**Not separable:** a stratum whose rows all have the same l offset (≥ 2 rows) has Σ(kept − E) = 0
whatever is kept (math check 4); its rows are set aside from X, counted per class and step, and
reported as "not separable" (B7's term). Singletons (N_s = 1) likewise, counted.

**Excess of class T:** X_T = Σ_r∈T (kept_r − E_r) / n_T over the class's included pairs in the
persistent cells at a step; **beside**, the kept share K_T, the chance C_T = Σ E / n_T, the
normalised excess (K_T − C_T)/(1 − C_T) (X's ceiling is 1 − C_T), and the not-separable share.

**Interval:** the delete-one-prompt jackknife with t₆ (B7′ (c)'s, which passed its null arm; the
percentile bootstrap did not). E is within a prompt, so a deleted prompt takes its E with it.

**Reading per (step, class):** "beyond position" when the interval's lower edge > 0, "below
position" when its upper edge < 0, else "not beyond position"; "too few" under 50 included pairs;
"not separable" when C_T ≥ 0.5 (B7's rule: chance alone keeps most of them, X's room is under 0.5).

**The family (revised, #461 finding 3):** **self and prev × 8 steps = 16 readings**, the question
(c) left open. A class's summary: "beyond position at ≥ 6 of 8", "not beyond position at ≥ 6 of
8", else mixed; the late half (16000–143000) is also summarised (≥ 3 of 4). **Beside, marked
"seen in (c)":** ind, delim, other, whose chance is near 0 so X ≈ their keep rate, which (c)
already read (ind 0.83–0.86); not re-gated as a family.

## The gate, fixed here (before any real X_T)

On the real rows, with planted l + 1 offsets (the real l offsets, classes and strata kept):

| arm | plant | pass |
|---|---|---|
| GP-N (null) | within each stratum, the real o′ multiset permuted across its rows (pairing destroyed, profile kept); 200 seeds | for self and prev, the rate of "beyond position" or "below position" over eligible (seed, step) ≤ 0.05 + 2·√(0.05·0.95/n); the beside classes' rates recorded |
| GP-E (effect) | GP-N's plant, then a share f of class T's separable pairs set kept (o′ := o; this also moves the stratum's o′ multiset, so the other rows' E, a conservative direction), f ∈ {0.05, 0.1, 0.2}; 10 seeds | **per question cell** (self and prev at each step from 16000 with ≥ 200 separable pairs, #461 finding 2): at f = 0.2, "beyond position" in ≥ 80 % of seeds; a cell that fails is reported "no power", not read; f = 0.05, 0.1 recorded |
| GP-R | E_r against a brute-force count on 3 strata per step; the not-separable sets against a direct check | equal |

The gate never reads the real o′–o pairing (only each stratum's o′ multiset). A failed arm stops the
read; a reserve unit may revise once (the user hears of it).

## Exit condition and budget

- **Exit:** the 8 × 2 family table (and the beside rows) of X_T, K_T, C_T with intervals and the named input, after the gate
  passes; or a recorded refusal after the reserve.
- **Budget: 1 unit + reserve + close-out.** Unit 0 is this design, the scan and the math check;
  unit 1 adds `b7pcp` to `b7pc_types.py`'s row tables (CPU), runs the gate and, if it passes, the
  read. 1b is the reserve. Then the close-out.

## Fences

- E is within one (cell, head, prompt), median 16 rows: noisy, unbiased under the within-stratum
  permutation (math check 1), not smoothed. Without a position bin, a head whose offset profile
  changes along the sequence is not controlled; and with no validity restriction, a row at small
  i is compared with offsets it could not take, which lowers E for it (toward "beyond position");
  the valid-only E beside bounds both.
- **"Beyond position" for self and prev means the two layers choose offset 0 (or 1) for the same
  queries more than their profiles predict** (#461 finding 4). Two heads that both attend to the
  previous token on the same kinds of tokens read "beyond position" here, though the mechanism is
  still positional; (c′) separates query-specific agreement from profile-level agreement, not
  position from content.
- A pair beyond position can still be two layers' weights agreeing (410m untied).
- Classes as (c): token relations, not meaning. 7 prompts.

## Revision before freeze (2026-12-05, after `/challenge-pr` on #461; no kept label read)

Counts on the row tables with `labels=False` (the l offsets only; the reviewer's question):

| step | rows per 32-bin, median | self / prev rows in singleton bins | in single-offset bins (≥ 2 rows) | per stratum, median rows | self / prev rows in single-offset strata |
|---|---|---|---|---|---|
| 1000 | 3 | 0.08 / 0.10 | 0.02 / 0.05 | 24 | 0.00 / 0.00 |
| 2000–8000 | 2 | 0.12–0.19 | 0.07–0.27 | 14–15 | 0.06–0.12 / 0.01–0.03 |
| 16000–143000 | 2 | 0.16–0.19 / 0.06–0.07 | 0.27–0.38 / 0.20–0.25 | 16 | 0.19–0.27 / 0.00–0.01 |

So the binned E was undefined or 0 by construction for about half of the late self/prev rows
(finding 2's mechanism), and the bin is dropped. What remains structurally 0 is self in strata
where every row self-attends at l (19–27 % from 16000): those are "not separable", reported, not
read. Taken from the review: findings 1 (E and the null now match, without the validity
restriction), 2 (not separable; the normalised excess beside; GP-E per question cell), 3 (family
self and prev only), 4 (fence). Re-run: the snippet in #461's answer.
