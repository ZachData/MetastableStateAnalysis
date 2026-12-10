# Track C — design: C8′ (s1′i), the 1.58 switch on the third order

**Opened 2026-12-09** (11:50) on the user's "continue from state, work for a minimum of 5 hours".
Claude's pick under Blocked 226 (e), the user's to overrule: 228 (patch w6b?) is reserved for the user,
224 is unfrozen, and (s1′h) and (s2⁸) both list "another order" under "Not established". Tier 1,
descriptive with one fixed label. Scan: `lit-C8s.md` (no new search: this replicates (s1′h) and (s2⁸)
on an order already trained). Trainer `c8ps1i_train.py` (a copy of `c8ps1h_train.py`, which is
untouched, carrying `c8_trainlog.py`'s two guards for #476's parked trainer defects); tests
`tests/test_trackC_c8ps1i_train.py`. **Pushed before any arm's first update.** The reader
`c8ps1i.py` and its tests are pushed before any arm's records. Budget: 1 unit + close-out; at most
four arms (≈ 3 GPU-h with records); no patching.

## What it is for

On order R at 1.58, S (the summed excess over the twin) is 0.18 / 0.32 / 1.63 / 2.41 / 5.61 after
windows of 4 / 5 / 6 / 8 / 16 updates: ×5.1 from the 5th update to the 6th, ×1.2–1.8 per update on
either side (`status-C.md` "C8′ (s1′h) on one page"; a same-recipe re-run of 6 gives 1.45). (s2⁸)'s 2×2
on 261 and 262 found the switch needs the high rate at both (interaction +0.71). One order, one run
per cell. Every 1.58 arm on order 3 shows the same second loss spike at 261 as on order R
(BKd158_3: 9.43, twin 6.91; `status-C.md` (s1′h), post hoc), so if the switch is tied to the
oscillation, order 3 switches at the same update.

**What was seen before this design:** order 3's S at 1.4227 / 1.4640 / 1.5054 / 1.58 × 16 updates
(0.53 / 0.99 / 2.33 / 5.00; (p)), and BKd158_3's training log. No short-window arm on order 3.

## The arms (fixed here)

All BKM_3's recipe on the third order (seed 2, `perm_sha256` `f35f66d80f48`), A0's 256 with B_K's
moments, trained to 352, saves 272, 280–352, `Mets_hdd_storage/c8p/s1i/<arm>`, ≈ 43 GPU-min each.

| arm | 1.58 at updates | runs |
|---|---|---|
| **BKd158w6_3** | 257–262 | first |
| **BKd158w5_3** | 257–261 | second |
| BKd158q_3 | 257–260 | by R_sw (below) |
| BKd158sk_3 | 257–260, 262 (261 at the peak) | by R_sw |
| BKd158w8_3 | 257–264 | by R_sw |

Each arm: the twin check against BKM_3 (recipe fields equal but the factor and high-rate set, the
logs cover 257–352, lr = 1.58 × peak at exactly its high-rate updates and the peak elsewhere, loss at
257 equal, 256 shared, 288 different), records at 280–352 by (n2)'s producer unchanged
(`c8pn2._record`, `val`'s first 256, `data/trackC/c8p/2026-12-09-s1i/arm`), S against BK_3 by
`c8ps1`'s count at 288, 304, 320, 352 (τ 9.61e-05 the bar; 1e-4 and 3e-4 beside), with the self-check
that the same count reproduces (p)'s pinned S for BKd158_3 (`39d72f9dc72f`).

## The read (fixed here, before any arm's first update)

S_k: the mean over items of arm k's S at τ 9.61e-05. S16 = 5.00 (BKd158_3, (p)). Bootstraps: 5000
draws over items, seed 0, paired across arms (same items).

**R_sw, on w5 and w6 (first match wins):**

| label | condition |
|---|---|
| "on by 5" | S5 > 0.15 × S16 (0.75) |
| "switch at 5→6" | S6 / S5 ≥ 2.5 and the paired 95 % CI of S6 − S5 above 0 (S5 ≤ 0 with S6 > 0 counts as ratio ∞) |
| "not on by 6" | S6 < 0.10 × S16 (0.50) |
| "graded at 5→6" | otherwise |

Calibration (in the tests, from order R's curve): R's (5, 6) pair reads "switch at 5→6" (S5 0.32 ≤
0.84, ratio 5.1; with the re-run 4.5); R's (6, 8) and (8, 16) pairs, put in the 5 and 6 slots, read
"on by 5" (1.63, 2.41 > 0.84: past the switch); R's (4, 5) pair reads "not on by 6" (S 0.32 < 0.56);
a planted pair at R's scale with ratio 1.8 and S5 0.5 reads "graded". The
2.5 sits between R's neighbouring per-update ratios (≤ 1.8) and the switch (≥ 4.5); the re-run moved S
by 11 % at the switch, far inside it. The thresholds scale with each order's S16 (order 3's 5.00
against R's 5.61).

**Which arms run next (fixed):**

| R_sw | next | why |
|---|---|---|
| "switch at 5→6" | BKd158q_3, then BKd158sk_3 | the 2×2 on 261 × 262, (s2⁸)'s test on another order |
| "on by 5" | BKd158q_3 | S at 4: where below 5 |
| "not on by 6" | BKd158w8_3 | S at 8: where above 6 |
| "graded at 5→6" | BKd158q_3, then BKd158w8_3 | the curve's shape on 4–8 |

**R_2x2, only if q and sk run** (cells as (s2⁸): q both at the peak, sk 262 only, w5 261 only, w6
both): the interaction I = S_w6 − S_sk − S_w5 + S_q with its paired 95 % CI: "superadditive" if
the CI is above 0, "subadditive" if below, "additive" otherwise. Beside: the two main effects from the
corner (261: S_w5 − S_q; 262: S_sk − S_q) with paired CIs and their difference; the same on ln S;
order R's 2×2 (0.18, 0.78, 0.32, 1.63; I +0.71).

**Beside, every arm:** S per item with its CI, per state, the share of items above 0, τ 1e-4 and 3e-4;
each arm's logged loss and ‖g‖ at 258–264 against the twin's (the post hoc signature (s1′h) read);
S_k / S16 against order R's.

**Lean** (before any first update): "switch at 5→6" ≈ 50 %, "on by 5" ≈ 15 %, "not on by 6" ≈ 20 %,
"graded" ≈ 15 %. Given q and sk: "superadditive" ≈ 60 %, "additive" ≈ 35 %.

**Not established by design:** one run per arm (run noise measured on order R only, at 6: −0.18); two
orders, one factor, early timing only; why the switch sits where it does.

**No `tools.design_preflight` report**, stated before the read this time (it was retrospective for
(s1′h), CodeRabbit on #476): its populations (nulls, a trained population at an unscored step, a
planted control at three doses) do not map onto a label on two arms' S. The planted calibration above,
in `tests/test_trackC_c8ps1i.py`, is the evidence of what R_sw can tell apart; it has no null
population (a pair of arms with no excess reads "not on by 6", as it should).

## Worth challenging

1. **Thresholds from order R's curve.** 2.5, 0.15 and 0.10 are set knowing R's curve (not order 3's);
   they are scaled by order 3's S16. An order whose curve is R's shifted by one update reads "on by 5"
   or "not on by 6", which is the point; one with a gentler switch (×2–2.5) reads "graded".
2. **Two arms first, not one.** Bisection (as (s1′h)) would spend one arm when the switch has moved;
   both are needed for the ratio, and both are the cells of the 2×2 anyway.

## Proposed 2026-12-09 (15:15), after the four arms' read: a re-run of w6_3 — **stopped, not run**

**2026-12-10: extended by the user** (Blocked 229, "yes"): BKd158w6b_3 is in `c8ps1i_train`'s table as w6's
recipe and re-trained from scratch after (s3v)'s GPU runs (the stopped partial moved aside as
`s1i/BKd158w6b_3.stopped-20261209`, never read). The read is as proposed below, descriptive, no label.
The table edit moves `c8ps1i_train.code_sha()` (and `c8ps1i.code_sha()`); the four arms' records are
`c8pn2`'s producer's and their S readings are pinned by file hash, so neither is touched.

**Stopped at update 260 and its code reverted** (`/challenge-pr` on #477, finding 3): a fifth arm is
past this unit's four-arm budget, and only the user extends a budget (`CLAUDE.md` "Phases and
tests"); the table edit also moved `c8ps1i_train.code_sha()` off the hash the four arms' records name.
The partial run (`c8p/s1i/BKd158w6b_3`, `STOPPED.txt`) is never read; if the user extends the budget
(STATE Blocked 229) it is re-trained from scratch under its own table entry. The text below is what
was proposed.

#477's "Worth challenging" 3: run noise on order 3 is unmeasured, and the cross-order contrast (w6 − sk
0.85 on R, 0.00 here) leans on R's re-run (−0.18 at w6). **BKd158w6b_3**, a same-recipe re-run of
BKd158w6_3 (`c8ps1i_train`, its table; same order, init and code path, so it differs by GPU
nondeterminism only, as (s1′h)'s w6b), then the same check, records and S (out `2026-12-09-s1i`).
**Read (descriptive, no label; R_sw and R_2x2 as read, unchanged):** S_w6b with its CI, the paired
w6b − w6 and w6b − sk with CIs (5000 draws, seed 0), the item correlation and share equal, against
R's −0.18 [−0.25, −0.10]. ≈ 43 GPU-min + 6 min records.
