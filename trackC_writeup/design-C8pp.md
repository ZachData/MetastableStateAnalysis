# Track C — design: C8′ (p), a dose curve in the overshoot's size at early timing

**Opened 2026-12-06** on the user's "continue from state, work for 3hrs": ROADMAP §8 C8′ (p), added at
C8′'s close (Blocked 197 (c)); §10 item 44 (c). Claude's pick on that delegation, **the user's to
overrule**: 226's (a) needs a registration and (b) the 224 freeze, both the user's. The paper's word
stays theirs (Blocked 225). Tier 1. Trainer `c8pp_train.py`, rules `c8pp_rules.py`, reader `c8pp.py`,
tests `tests/test_trackC_c8pp*.py`. This design and the trainer are pushed before any (p) checkpoint;
the rules and reader before any (p) record.

## What it is for

C8 says a large early movement sets off the transient; C8′ never asked how large. On the third order
the excess over the twin, summed over +32, +48, +64, +96 (S below), is 0.53 per item at 1.4227 × peak
(BKM_3) and 2.33 at 1.5054 (BKup_3) (`status-C.md` "C8′ (n2) on one page", τ 9.61e-5): a 6 % larger
step, four times the excess. (p) asks where in that range the rise sits, and whether it continues
above 1.5054. The answer bears on the paper's "large enough" (C8, P-SCH10) and on whether the M arm,
which every early-versus-late pair since (h) uses, sits below an onset.

## The runs (the third order, seed 2; `c8pn2_train.order3()`)

Each copies BKM_3's recipe (checked against its `meta.json`: A0's 256, B_K's moments, the third order,
window 257–272, saves, end 352, `n_micro`, compile) and changes only the factor. ≈ 27 s an update.

| arm | factor over 257–272 | updates | ≈ GPU-min |
|---|---|---|---|
| BKd146_3 | 1.4640 (midway between BKM_3's 1.4227 and BKup_3's 1.5054) | 257–352 | 43 |
| BKd158_3 | 1.58 (the top of §8's range) | 257–352 | 43 |

Records: (n2)'s producer unchanged (`c8pn2._record`, so the records carry `c8pn2`'s code hash and are
checked against (n2)'s `ka.json`), `val`'s first 256, the six read states 280–352, ≈ 8 GPU-min an arm.

## The read

**Statistic.** For an early arm on the third order, per item, S_arm = Σ_o E_arm(256 + o), o ∈ {32, 48,
64, 96}, E_arm(s) = count_arm(s) − count_BK_3(s) (`c8pop_rules.excess`; the early half of (o′)'s D).
The dose ladder is c₀ = 1 (BK_3, S ≡ 0), 1.4227 (BKM_3), 1.4640, 1.5054 (BKup_3), 1.58.

**A step** between adjacent doses a < b is the per-item difference S_b − S_a, classified at each τ by
`c8po_rules.sign_cell` and over τ by `over_tau`, then against the **run-noise bar 0.19 per item**: the
upper end of one same-order, same-recipe re-run's difference on this scale (B_K↑ − BKD, 0.13 [0.06,
0.19], τ 9.61e-5; `status-C.md` "C8′ (n2) on one page", finding 2). The bar applies at τ 9.61e-5:
**up** = cell "A above" and mean > 0.19; **down** = "B above" and mean < −0.19; else **flat**.

**R_p**, two parts, fixed here:

| R_onset: the steps 1.4227 → 1.4640 (b) and 1.4640 → 1.5054 (c) | label |
|---|---|
| a check failed | descriptive: a check failed, nothing is worded |
| either down | not monotone inside 1.4227–1.5054 |
| b up, c up | graded through 1.4227–1.5054 |
| b up, c flat | the rise sits in 1.4227–1.4640 |
| b flat, c up | the rise sits in 1.4640–1.5054 |
| b flat, c flat | no single step carries the rise (each under the bar) |

| R_top: the step 1.5054 → 1.58 (d) | label |
|---|---|
| up | still rising at 1.58 |
| flat | no further rise from 1.5054 to 1.58 |
| down | lower at 1.58 than at 1.5054 |

**Checks** (a failure makes the read descriptive): (n2)'s pinned `reading.json` (`e9296bdfe37b`)
re-derived from its records with the same numbers; the positive control, BKd158_3's excess at +32 "A
above" at every τ; **the twin check** for each new arm (refusing): its loss at 257 equals BK_3's, its lr
is factor × peak over 257–272 and the peak elsewhere, and its `perm_sha256` equals BK_3's.

**Beside, described only:** the ladder's mean S and per-offset E per arm and τ; S against c on the log
scale; the excess at +32 alone (the transient's first size) and at +64 + +96 (the re-rise (o) saw) per
arm; the logged loss minus BK_3's over (o′)'s spans per arm ((q) extended).

**Seen before this design.** BKM_3's and BKup_3's S (above); the rule's labels were written knowing the
1.79 gap between them. The new information is S at 1.4640 and 1.58. The bar is set from B_K↑'s order.

## Lean (before any (p) checkpoint)

R_onset: graded ≈ 45 %; the rise in 1.4640–1.5054 ≈ 25 %; in 1.4227–1.4640 ≈ 10 %; no single step ≈
10 %; a check failure or not monotone ≈ 10 %. R_top: still rising ≈ 55 %; no further rise ≈ 40 %.

## Exit condition and budget

**Exit:** R_p read (or a check fails: descriptive). **Budget:** 2 units with the close-out (U0 this
design, trainer, rules, reader, tests; U1 training ≈ 1.5 GPU-h, records ≈ 16 GPU-min, the read in CPU
seconds, the one page). Closes at budget whatever it reads.

## Decisions (Claude's, each the user's to overrule)

- **D1 The third order**, not B_K↑'s: its twin and both bracketing arms were trained by one trainer
  under one guard set, and it is the order the hypothesis did not come from. One order only.
- **D2 Two doses, 1.4640 and 1.58**, not §8's "1.30–1.58" spread: the existing ladder already shows S
  small at 1.4227, so 1.30 would likely read ≈ 0 and say little; the midpoint splits the one step that
  holds the rise. Saves ≈ 43 GPU-min an omitted dose.
- **D3 The run-noise bar** from B_K↑'s order's one re-run (no replicate on the third order), its upper
  CI end, so a step must clear one run's noise on one sample.
- **D4 No literature scan.** No new method; the dose arms reuse (n2)'s trainer and producer.

## Worth challenging (for the PR)

1. **One run per dose.** Each step compares two runs; the bar is one sample of run noise from another
   order, so a step near 0.19 is not settled.
2. **The ladder is not evenly spaced** (D2): "graded" across three points is weak shape evidence.
3. **S is the early half of D**, not a statistic built for a dose curve; a threshold in the transient's
   first size could hide in the sum (the +32 column is beside for that).
