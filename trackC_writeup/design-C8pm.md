# Track C — design: C8′ (m), (k)'s question on more prompts

**Proposed 2026-11-30** (U0: writing and code only; nothing computed on any record, none made;
revised after `/challenge-pr` on #406, findings 1–5 taken, still before any record).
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
- A read pair is "beyond re-run spread" only if its interval's lower end clears R; "within re-run
  spread" if it separates but does not; "not separated, within re-run spread" if its interval sits inside
  [−R, R] (TOST-like); else "undecided".
- The test scales: Monte Carlo sign-flip, 10⁵ draws, seeded, floor 1/(B + 1) (`c8pk_rules._p_of`'s
  2ⁿ enumeration would hang near n ≈ 30).

**What R measures** (#406, finding 1; the first push called it "run-to-run spread"). BKD is B_K↑
re-run from the same branch on the same data order (`design-C8ph.md`), so R is **re-run spread on one
data order**: GPU nondeterminism and how it grows over 128 updates. It is not seed or data-order
spread. On (k)'s 7 prompts it was ≤ 1 violation on ≤ 2 prompts against ≈ 2 per prompt in the read
pairs, so "beyond re-run spread" may rule out little. The labels say "re-run spread". A replicate on
another data order is D5, the user's. R is a scale, not a variance estimate, and recipe-level
inference stays out of reach, as in (k).

## Units and order

| unit | split | arms | reads | blocked on |
|---|---|---|---|---|
| U1 calibration | `val`, first 256 items | B_K↑, BKD, BKL **only**; BKR added in U1 by the user's D5 (b), as R's other run (`REP_PAIR`, `7ec3066`) | known answer; then three checks, all must pass: the positive control B_K↑ − BKL "A above, beyond re-run spread" at every gated τ; a **planted null** on the real items (200 seeded per-item swaps of B_K↑ and BKL, separated in ≤ 10 %; #406, finding 2); **R > 0** (an identical re-run makes "beyond" mean only "nonzero"); occupancy reported | nothing (GPU ≈ 0.3 s × 256 × 18 ≈ 25 min) |
| U2 read | `test`, first 256 | all five | U1's checks again; M, X, MX → R_m; SZ, TS → R_ts | the user's registration of R_m on `test` (a registry entry, before any `test` record) |

A failed U1 closes (m) at U1 with the cause named. Records are re-checked on resume and at
calibration: code, arm, step, checkpoint and item hash (#406, finding 5).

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
- New: "early and late alike at BKL's size, within re-run spread" (equivalence), and "early above
  late only within re-run spread".
- Named rows for one scale beyond and the other within, and for BKX-only outcomes, symmetric to
  BKM's (#406, finding 4). Every row is tested on every MX cell for both arms. The over-τ rule stays
  strict: a pair's cell must agree at all three τ, or it reads "mixed".
- **The size contrast** (#405, finding 3): SZ = B_K↑ − BKM (same timing, ≈ 6 % in step) and TS =
  d_M − d_SZ = 2·S_BKM − S_BKL − S_BKup per item. TS's bar is √3·R, three runs' noise against the
  replicate's two (#406, finding 3). R_ts words only "beyond" outcomes, as "timing contrast above
  size contrast (32 updates vs ≈ 6 % step)" or the reverse. It compares these two contrasts only,
  not timing and size in general.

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
- **D4 registration.** (a) U2 registered on `test` before any `test` record (**decided 2026-11-30, the
  user's: registered after U1 passes, before any `test` record**).
  (b) U2 tier 1 on `val`'s next items (rejected: a fourth exploratory look at a question three
  have not decided).
- **D5 the replicate** (#406, finding 1; **the user's**). (a) BKD as it is: re-run spread on one data
  order, labelled so (**default**). (b) Before U1, re-run B_K↑ from 256 on another data order (≈ 1
  GPU-h), and use that pair for R: data-order spread, nearer what "run-to-run" means. It needs a
  data-order hook in the trainer, checked before any arm runs. **Decided (b), 2026-11-30, the user's.**
  U1 therefore starts by adding arm BKR (B_K↑'s recipe from A0's 256 on another data order, saved
  at its six post-overshoot states) and switching `REP_PAIR` to (B_K↑, BKR). Both are pushed before
  any record. BKD stays beside, as the same-order re-run.
  **Implemented (U1, 2026-11-30, before any BKR checkpoint):** `c8pm_train.py`. BKR reads B_K↑'s own
  post-branch rows (iterations 256–383), permuted (seed 1), 1024 a block, to 352, the last read state;
  saves 272 and the six read states. The hook lives in `c8pm_train.py`, not `c4_train` as written above:
  editing `c4_train.py` moves its `code_sha`, which eight modules record or check on existing runs.
  Its check (`check_hook`, written to `hook.json` before any update) on the real rows: a bijection of
  the window, the identity order equals `c4_train.batch_of` at all 128 iterations, overlap with B_K↑'s
  batch 8.1 rows mean (8 expected), 18 max. So R is re-run spread **across data order** (order and batch
  composition of the same rows); the init and everything before 256 stay shared, so it is still not
  seed spread. `REP_PAIR` = (B_K↑, BKR); `SAME_ORDER_PAIR` = (B_K↑, BKD) is reported beside, not a check.
  **Changed (U1b, 2026-12-01, before any `test` record; STATE Blocked 193 (a), taken by Claude on
  the user's "continue here", the user's to overrule; `/challenge-pr` on #408, finding 1):** BKD −
  BKR is an equally valid data-order pair, so `REP_PAIRS` = ((B_K↑, BKR), (BKD, BKR)) and R at each τ
  is the larger of the two; BKD is required in U1 and U2. U1's records and calibration are re-made
  under the edited code (`code_sha` covers the rules), in `2026-12-01-m-u1b`. In the same edit, before
  the entry: `R_ts` is unworded when a check fails, a selective `records` run keeps completed arms
  (CodeRabbit on #408), and U2's `test` records and `read` are written, opened only by a committed
  active registry entry whose `instrument` names both hashes (`c8pm.registration`).

## Worth challenging (for the PR)

1. **R from one same-order re-run** (#406, finding 1). It measures GPU nondeterminism, so "beyond
   re-run spread" may rule out little. D5 (b) is the fix, and it is the user's.
2. **TS's √3·R** assumes the three runs' noise is independent and equal; it is a placed scale.
3. **The gated τ** come from C4's gate on V1; whether that gate transfers to library items is not
   checked (the known answer checks the path, not the τ).
4. **k = 256** is a guess; there is no power analysis, since the library's counts are unknown.
5. **U1 can fail on occupancy:** if most library items have no outside violation on any arm, (m)
   cannot help, and it should close at U1.
