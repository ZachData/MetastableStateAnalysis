# Track C — design: C8′ (m), (k)'s question on more prompts

**Proposed 2026-11-30** (U0: writing and code only; nothing computed on any record, none made).
Opened by Claude on the user's "just keep working … let the PRs add up", taking STATE Blocked 192
(ii) (a), the recommendation, **the user's to overrule**. ROADMAP §8 C8′ (m), carried at (k)'s close
(`status-C.md` "C8′ (k) on one page", Parked 1; `/challenge-pr` on #405, findings 1, 3, 4). Scan:
`lit-C8p.md` "Addendum: C8′ (m)". Rules: `c8pm_rules.py` (its docstring is the full rule). I/O:
`c8pm.py`. Tests: `tests/test_trackC_c8pm.py` (synthetic).

## What it is for

(k) read "not separated at BKL's size, on 7 prompts": the early arms' excess over BKL (Σd 11–16 on
4–5 prompts, about half the positive control's) was unresolvable because 2–3 prompts tie. Every read
arm's six post-overshoot checkpoints are kept, so more prompts cost forward passes, not training.
(m) asks (k)'s question on library items, and words a difference only against the replicate pair's.

## Why not (k)'s rule at a larger n (#405, finding 1)

(k)'s null is conditional on each arm's one run. With hundreds of items any two runs separate, B_K↑
and its replicate BKD too, and a separated read pair would not show it exceeds run-to-run spread. So:

- **R**, per τ: the largest |mean d| the replicate pair's 95 % bootstrap interval allows.
- A read pair is "beyond replicate" only if its interval's lower end clears R; "within replicate"
  if it separates but does not; "not separated, within replicate" if its interval sits inside
  [−R, R] (TOST-like); else "undecided".
- The test scales: Monte Carlo sign-flip, 10⁵ draws, seeded, floor 1/(B + 1) (`c8pk_rules._p_of`'s
  2ⁿ enumeration would hang near n ≈ 30).

R is one replicate's difference, which is the weakest part of the design. It is a scale, not a
variance estimate: with one replicate pair, recipe-level inference stays out of reach, as in (k).

## Units and order

| unit | split | arms | reads | blocked on |
|---|---|---|---|---|
| U1 calibration | `val`, first 256 items | B_K↑, BKD, BKL **only** | known answer; R; positive control B_K↑ − BKL must be "A above, beyond replicate" at every gated τ; occupancy | nothing (GPU ≈ 0.3 s × 256 × 18 ≈ 25 min) |
| U2 read | `test`, first 256 | all five | the control again; M, X, MX → R_m; SZ, TS → R_ts | the user's registration of R_m on `test` (a registry entry, before any `test` record) |

The read pairs are never computed on `val`: `c8pm.records` refuses BKM and BKX there. So U1 sees the
instrument and the controls, not the answer, and U2 can be registered after it (CLAUDE.md "the
registry … before looking at the data it will be scored on"). The library is used, not V1: items are
511–512 tokens against the 7's 242–512 and other kinds of text (#405, finding 4), so whether the
violation counts are populated there is U1's occupancy check, and the control must pass again.

**Known answer** (`c8pm ka`, before any record): the library path's forward pass and record, fed V1's
texts, reproduce (k)'s saved records for BKL at 312 and B_K↑ at 280 (ids equal, e1c to 1e-5).

## The labels

R_m and R_ts are in `c8pm_rules.py`'s docstring. Changes from (k):

- (k)'s hole (CodeRabbit on #404) is closed: MX "B above" in the "BKM only" rows reads "mixed", and a
  test runs every MX cell through those rows.
- New: "early and late alike at BKL's size, within run-to-run spread" (equivalence), and "early
  above late only within run-to-run spread".
- **The size contrast** (#405, finding 3): SZ = B_K↑ − BKM (same timing, ≈ 6 % in step) and TS =
  d_M − d_SZ per item, "timing above size" / "size above timing" / "not separated", beside R_m.

## Lean

From (k) (7 prompts, described, not read): the early arms sit above BKL on every prompt that moves.
The library's counts are unknown; if most items are 0 on every arm (as camus was), U1 will show it
and the control may fail. No lean on R vs the read effect.

## Exit condition and budget

**(m) closes when** U1's control and occupancy are read (or refused, cause named) and, if the user
registers it, U2's R_m and R_ts are read. **Budget: 2 units + close-out** (U1 ≈ 25 min GPU; U2 ≈ 40
min GPU). If the user does not register, (m) closes after U1 with "the read not run". Tier: U1 1;
U2 registered or not run.

## Decisions (Claude's, each the user's to overrule)

- **D1 the items.** (a) Library `val` for U1, `test` for U2, k = 256 each (**taken**). (b) V1 plus
  library items in one set (rejected: two populations in one unit). (c) k = 1024 (≈ 1.6 h GPU per
  unit; more power than R can use).
- **D2 the bar.** (a) R = the replicate's bootstrap bound (**taken**). (b) No bar, (k)'s test at
  large n (rejected: #405, finding 1). (c) A bar in units of the positive control (e.g. 10 % of its
  mean; rejected: no basis for the fraction).
- **D3 the test.** (a) Monte Carlo sign-flip + percentile bootstrap (**taken**). (b) A t-test on
  mean d (rejected: counts are discrete and often 0).
- **D4 registration.** (a) U2 registered on `test` before any `test` record (**proposed; the user's**).
  (b) U2 tier 1 on `val`'s next items (rejected: a fourth exploratory look at a question three
  have not decided).

## Worth challenging (for the PR)

1. **R from one replicate.** One pair's interval sets the scale for every read pair. A replicate
   that happens to agree closely makes R small and every read "beyond".
2. **TS uses the same R** although it is a difference of two differences (its noise is larger).
3. **The gated τ** come from C4's gate on V1; whether that gate transfers to library items is not
   checked (the known answer checks the path, not the τ).
4. **k = 256** is a guess; there is no power analysis, since the library's counts are unknown.
5. **U1 can fail on occupancy:** if most library items have no outside violation on any arm, (m)
   cannot help, and it should close at U1.
