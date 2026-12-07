<!-- trackB_circuit/design-B7pcpp.md -->
# Track B — design: B7′ (c″), (c′)'s position null split by position in the sequence

Opened 2026-12-06 on the user's "Continue working on state for 5hrs": ROADMAP §7 B7′ (c″), carried at
(c′)'s close (`status-B.md` "B7′ (c′) on one page", open threads; #463 finding 2). Claude's pick on
that delegation, CPU only, run while C8′ (n2) trains; **the user's to overrule**. Tier 1, description.
Code `b7pcpp_split.py`, tests `tests/test_b7pcpp_split.py`. Everything below is fixed and pushed
before any split output.

## What it asks

(c′) read self pairs kept ≈ 0.2 above the next head's offset profile at all 8 steps ("beyond
position", 8 of 8). Its E_r is computed within (cell, head, prompt) with **no position bin**, so a
head whose offset profile changes along the sequence is not controlled (its own fence): if early
queries self-attend more at both layers, (c′) would count that agreement as beyond position. (c″)
splits each stratum at its prompt's median query position and asks whether self's excess survives.

## Objects and the statistic

(c′)'s, unchanged (`design-B7pcp.md`), except the stratum: (l, h, q, half), half = [i ≥ m_q,step],
m_q,step the median i of prompt q's persistent rows with i ≥ 16 at that step, every class (a function
of i only; never of o or o′). Strata hold about half of (c′)'s 14–16 rows, so more are "not
separable" (one l offset); those rows are set aside and counted, as in (c′).

## The gate

(c′)'s GP-N (200 seeds), GP-E (f ∈ {0.05, 0.1, 0.2}, 10 seeds, every family cell with ≥ 200 separable
rows) and GP-R, on the split strata, with (c′)'s bars. A failed GP-N or GP-R stops the read (no reserve
unit: the budget is 1 unit + close-out); a GP-E cell that fails is "no power", not read.

## The rule (fixed before any split output)

Self's 8-step summary under the split ((c′)'s summary rule: ≥ 6 of 8):

| condition | R_c″ |
|---|---|
| the gate failed | refused by its gate |
| self "beyond position" | self's excess survives a split by position in the sequence |
| self "not beyond position" | self's excess is accounted for by position within the sequence |
| otherwise | self's excess under the split is mixed |

Prev is read and summarised beside, as in (c′) (late prev was "not separable" there).

**Beside:** per step and class, (c′)'s and the split's X, interval, K, C and separable rows side by
side (`compare.json`).

## Lean (before the gate)

Survives ≈ 70 % (the valid-only E beside (c′) sat within 0.04 of X, so position's validity part was
small); mixed ≈ 15 % (halved strata lose separable rows, so some steps may read "too few" or "no
power"); positional ≈ 10 %; refused ≈ 5 %.

## Exit and budget

**Exit:** R_c″ read, or the gate refuses. **Budget:** 1 unit + close-out, CPU minutes.

## Fences

- Halves, not quarters: quarters would leave ≈ 4 rows a stratum (median), mostly not separable.
- A split at the median controls a profile that changes between the halves, not within one.
- "Survives" keeps (c′)'s meaning: query-specific agreement beyond each half's profile, not content
  over position (#461 finding 4's fence stands).

## Worth challenging (for the PR)

1. **The split point** (per prompt and step, median i over all classes' rows): a per-stratum median
   would balance every stratum but makes the cut differ by head.
2. **Running (c′)'s code by patching its module's `rows_for` and `code_sha`** for one command, rather
   than copying 150 lines; the records carry a hash of both files.
