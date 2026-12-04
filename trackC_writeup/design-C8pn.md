# Track C — design: C8′ (n1), early vs late on another data order

**Opened 2026-12-02** by STATE Blocked 195 (b), the user's ("C8′ (n1), BKR order"). Tier 1; P-SCH12
stays scored as it is. Rules: `c8pn_rules.py`; trainer: `c8pn_train.py`; records and read: `c8pn.py`;
tests: `tests/test_trackC_c8pn.py`. All pushed before any (n1) checkpoint or record.

## What it is for

(m) found early above late at BKL's size on `test` by 0.8–1.3 violations per item (both scales,
p ≤ 1e-5), under the data-order bar R ≈ 2, so P-SCH12 was falsified. Its item test is conditional
on each arm's one run: it shows these runs differ, not that the recipes do (`status-C.md` "C8′ (m)
on one page", "For the row's question"). (n1) asks the cheapest cross-run question left: **re-train
the three read arms on another data order; does the sign come back?**

## Arms and data

| arm | twin | recipe | trained to | GPU (BKR's 27 s/update) |
|---|---|---|---|---|
| BKM_R | BKM | 1.4227 × peak over 257–272 | 352 | ≈ 45 min |
| BKX_R | BKX | 1.3962 × peak over 257–272 | 352 | ≈ 45 min |
| BKL_R | BKL | 1.5054 × peak over 289–304 | 384 | ≈ 60 min |

Each from A0's 256 with B_K's rebuilt moments (`c8_causal._init_state("BKup")`), on **BKR's
permutation** of B_K↑'s post-branch rows (`c8pm_train.order()`, seed 1, `perm_sha256` in each
`hook.json`). So the two orders are B_K↑'s (B_K↑, BKD, BKM, BKX, BKL) and BKR's (BKR, BKM_R, BKX_R,
BKL_R). Checkpoints in `Mets_hdd_storage/c8p/n1/<arm>/` (≈ 3 GB each; the store is at 147 GB of 250).

## The read (on `val`, never `test`)

Library `val`, first 256 items: the items (m) U1 calibrated on. B_K↑, BKR, BKD and BKL's S are
**reused** from U1c's `calibration.json` (`e4211e9981d3`), checked by a known answer (BKL's records
re-made on the first 8 items: e1c to 1e-5, ids exact, and S equal). BKM and BKX were never recorded
on `val` ((m) refused them there), so M and X on `val` are a first look, not a second look at `test`.

Statistic, cells, R and U1's three checks: (m)'s, unchanged (`c8pm_rules`). R is the larger of the
two data-order pairs' R on `val` (2.09–2.32, U1c). Label **R_n**: the table in `c8pn_rules.py`.
In short: both pairs of an order "A above" (either kind) over τ → that order shows early above
late; R_n says whether BKR's order does too, on one scale only, not at all, or the other way.
Beside, described only: the order-pooled contrast and the order interaction per τ.

**Calibration gate** (CLAUDE.md): the planted null (seeded B_K↑/BKL swaps) and the positive control
(B_K↑ − BKL) are re-run on these records by `rm._checks`; U1c passed them on the same items. The
positive control is the effect-size reference: early-vs-late is quoted against B_K↑ − BKL's ≈ 4.

## Lean (before any record)

"early above late on both data orders" (≈ 60 %): on `test` the excess was 3–5× the same-order
re-run's difference and present on 96–133 of 256 items; if it were the order's, BKR's twin pairs
would read "not separated". Next most likely: "B_K↑'s order only" (≈ 25 %).

## Exit condition and budget

**Exit:** R_n read (or the checks fail, and (n1) closes descriptive). **Budget:** 2 units + close-out:
U0 this design and code; U1 train, record, read; the close-out. (n2) (a third permutation for R
alone) is not part of (n1) and opens only on a later decision.

## Decisions (Claude's, each the user's to overrule)

- **D1 Reuse U1c's S** rather than re-record four arms (saves ≈ 25 GPU-min); the known answer
  guards it.
- **D2 Read on `val`, not `test`.** `test`'s 256 items are spent by P-SCH12; `val` has never
  seen M or X. Cost: `val`'s result for B_K↑'s order is a new reading that can disagree with
  `test`'s; R_n names that case (`VAL_NOT`) rather than reading BKR's order against it.
- **D3 "Survives" means the sign, not the bar.** Both pairs "A above" of either kind: P-SCH12
  already settled that the size is within R; (n1) asks whether the direction is the order's.
- **D4 No new literature scan.** No new method; (m)'s addendum (`lit-C8p.md`) covers the
  statistic, and the arms are (h)/(j)/(a)'s recipes.
- **D5 `core/train_guard`**: the trainer is its first user, with the loss window kept in
  `resume.pt` (#418 finding 3).

## Worth challenging (for the PR)

1. **One permutation is one draw.** If BKR's order is atypical (BKR sits above both same-order
   runs), "survives" or "does not" says that order, not orders. (n2) would add a third.
2. **The reused arms' S come from another code** (c8pm's records). The known answer checks BKL
   only, on 8 items; B_K↑, BKR, BKD are trusted from U1c's checks.
3. **D3 lets a within-R wobble count as "survives".** An alternative: require the order-pooled
   contrast's CI to clear 0 *and* the interaction's CI to contain 0. That is in `beside`, not the
   label, because the interaction's noise is two replicate differences, not one.
