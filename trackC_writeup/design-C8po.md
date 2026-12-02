# Track C — design: C8′ (o), timing against age (the read at shared steps)

**Opened 2026-12-02** by STATE Blocked 197 (b), the user's ("C8′ (o), the age read at shared
steps (fix the rule first, then read)"). Tier 1, **post hoc whatever the rule** (every record it
reads was made and read by (m) U1c and (n1) U1). Rules: `c8po_rules.py`; reader: `c8po.py`; tests:
`tests/test_trackC_c8po.py`. All pushed before the shared-step S is computed.

## What it is for

(m) and (n1) read early against late at **matched offsets** from each arm's overshoot: early
(BKM, BKX, BKM_R, BKX_R; overshoot 257–272) at 280–352, late (BKL, BKL_R; overshoot 289–304) at
312–384. So at every read state the late arm is **32 updates older**, and "early above late" is
timing or age: an older model may simply leave fewer violations. Every arm's six states include
**320, 336 and 352**; there the two arms are the same age, and the late arm is *nearer* its
overshoot (16–48 updates after it ends, against the early arm's 48–80).

**The assumption the reading rests on, stated first (A-fade):** whatever an overshoot adds to the
count does not grow between 16 and 80 updates after it ends. Under A-fade the shared-step read is
tilted *toward late*, so early still above late there is not what age alone gives, and the paper
keeps "timing" (§3.91–§3.92). Any other outcome leaves timing and age unseparated, which is where
the paper is without (o): "timing or age". A-fade is not tested here: within an arm, time since the
overshoot and age move together (the per-state means are printed beside, described only).

## The read (on `val`'s first 256, never `test`)

**Statistic** S3_a,τ(p): (k)'s `outside_count` (violated transitions outside {T1, T2} at τ) summed
over the three shared states 320, 336, 352, per item; the six-state S of (m)/(n1) is the same sum
over each arm's own six states. **Pairs** (A − B): M3 = BKM − BKL, X3 = BKX − BKL (B_K↑'s order),
M3_R = BKM_R − BKL_R, X3_R = BKX_R − BKL_R (BKR's order). τ ∈ (m)'s gated three.

**Cell, sign only** (`sign_cell`; no bar: R is defined on six states and is not re-derived for
three before reading): sign-flip p (`rm.sign_flip_mc`, 100 000 draws) ≤ 0.05 and mean d > 0 →
"A above"; < 0 → "B above"; else "not separated". Over τ: one cell at every τ → it, else "mixed".
The bootstrap CI is printed, not used.

**R_o** (checked in this order):

| condition | R_o | the paper's word |
|---|---|---|
| a check failed | "descriptive: a check failed, nothing is worded" | timing or age |
| any of the four pairs "B above" over τ | "late above early at shared steps in at least one pair" | timing or age |
| all four "A above" over τ | "early above late at shared steps on both data orders" | **timing** (under A-fade) |
| M3, X3 "A above", not both of BKR's | "early above late at shared steps on B_K↑'s order only" | timing or age |
| M3_R, X3_R "A above", not both of B_K↑'s | "early above late at shared steps on BKR's order only" | timing or age |
| otherwise | "early above late not shown at shared steps" | timing or age |

"Both orders, both pairs" is (n1)'s standard for "early above late" (R_n `BOTH`), kept so the
word rests on the same bar at both reads.

**Checks** (a failure makes the read descriptive; the calibration gate on these design points):

| check | passes iff |
|---|---|
| known answer (refuses, not a label) | each arm's six-state S re-derived from the records equals the stored S item for item at every τ (U1c `calibration.json` `e4211e9981d3` for B_K↑, BKR, BKD, BKL; (n1) `reading.json` `39873f8ac5c4` for the five others), and each record's arm, step, source, item and producing code match |
| positive control | B_K↑ − BKL at the shared steps "A above" over τ (the full overshoot at early timing; it is also the effect-size reference) |
| planted null | B_K↑ and BKL swapped per item at random (200 swaps, seed 2): the share `sign_cell` separates ≤ 0.10 at every τ |

**Beside, described only, no label:** R3 per τ (the two data-order pairs' 95 % CI far end, as (m)'s
R, over the three shared states), so the sizes have a scale; the same pairs at **matched offsets
over three states** (offsets 64–96 for both, early 320–352 against late 352–384; and offsets
32–64, early 288–320 against late 320–352), so the shared-step contrast is set against an
age-confounded one with as many states; per arm, the mean outside count at each of its six
states; BKR − BKL_R at the shared steps (the positive control on BKR's order); occupancy.

## Lean (before the shared-step S)

"early above late at shared steps on both data orders" ≈ 45 %; one order only ≈ 25 %; not shown
≈ 25 %; late above in a pair ≈ 5 %. The late arm sits near the floor (six-state occupancy
0.14 / 0.21), so a "B above" has little room, as in (n1).

## Exit condition and budget

**Exit:** R_o read (or a check fails: descriptive). **Budget:** 1 unit, its close-out included
(this design and code, pushed; the read, CPU seconds; the one page). Nothing new is recorded.

## Decisions (Claude's, each the user's to overrule)

- **D1 Sign only.** A three-state R could be built the same way as (m)'s, but it would be fixed
  here on a quantity not yet seen at three states; the row asks only whether the sign survives
  matching age, and R3 is printed beside.
- **D2 Both orders, both pairs** for "timing" (as R_n). One order only stays "timing or age".
- **D3 A-fade is assumed, not read.** The per-state means beside cannot test it (offset and age
  move together within an arm).
- **D4 No literature scan.** No new method; (m)'s addendum (`lit-C8p.md`) covers the statistic.

## Worth challenging (for the PR)

1. **A-fade carries the word.** If an overshoot's added count *grows* after it ends, the shared
   steps tilt toward early and "early above late" there is not evidence against age.
2. **Three states have less room than six** (the late arm near the floor), so "not shown" is
   weak evidence of anything; it maps to the default wording, not to "age".
3. **Post hoc on read records.** The six-state S of every arm here has been read; the per-state
   counts have not been printed anywhere, but the rule could have been shaped by the six-state
   contrasts it knows.

## After the read (added 2026-12-02, `/challenge-pr` on #428; the rule above is unchanged)

The read also needs **additive age** (age adds the same amount to every arm at a step), which this
design did not state; without it the shared steps do not cancel age. D3 was too strong. Within an
arm A-fade is untestable, but across arms A-fade ∧ additive age bounds the difference of rises
from 320 to 352. `c8po_bound.py` finds that bound broken on B_K↑'s order (`status-C.md` "C8′ (o)
on one page"). The label stands as read; the recommended wording does not follow it.
