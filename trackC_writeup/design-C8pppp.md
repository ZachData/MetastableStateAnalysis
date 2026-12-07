# Track C — design: C8′ (p″), a dose curve at late timing

**Opened 2026-12-07** on the user's "continue on state for 5hrs": ROADMAP §8 C8′ (p″), carried at
(p)'s close (`status-C.md` "C8′ (p) on one page", Parked 2). Claude's pick on that delegation, **the
user's to overrule**: Blocked 226 (a), (b), (d) stay the user's (a registration, the 224 freeze, B7′),
and (p″) is taken before (p′) for the reason in D1. The paper's word stays theirs (Blocked 225). Tier
1. Trainer `c8pppp_train.py`, rules `c8pppp_rules.py`, reader `c8pppp.py`, tests
`tests/test_trackC_c8pppp*.py`. This design and the trainer are pushed before any (p″) checkpoint; the
rules and reader before any (p″) record.

## What it is for

Since (a), "early" has meant: an overshoot at 257–272 sets off the transient and the same overshoot
32 updates later (289–304) does not. Every late arm read so far ran at 1.5054 (BKL, BKL_R, BKL_3). On
the third order that late arm's summed excess over the twin is about 0.13 per item (S_M 0.53 − D3
0.40; `status-C.md` "C8′ (n2) on one page"), while the early arm at the same factor reads 2.33, and
the early arm at 1.58 reads 5.00 ((p)). So the contrast so far is one late size. (p″) asks whether
late stays flat at larger overshoots or switches on later. If late is flat at 1.58 and 1.70, "early"
is a statement about timing over every size read, where early's excess is large. If late switches on,
early is a lower threshold, not a gate. Either answer bears on Blocked 225's "timing or age" and on
P-SCH10's wording.

## The runs (the third order, seed 2; `c8pn2_train.order3()`)

Each copies BKL_3's recipe (checked against its `meta.json`: A0's 256, B_K's moments, the third
order, window 289–304, saves 288, 304, 312–384, end 384, `n_micro`, compile) and changes only the
factor. ≈ 27 s an update.

| arm | factor over 289–304 | updates | ≈ GPU-min |
|---|---|---|---|
| BKLd158_3 | 1.58 (early's top dose in (p): BKd158_3, S 5.00) | 257–384 | 57 |
| BKLd170_3 | 1.70 (beyond any dose read on either side) | 257–384 | 57 |

Records: (n2)'s producer unchanged (`c8pn2._record`, checked against (n2)'s `ka.json`), `val`'s first
256, the six late read states 312–384, ≈ 10 GPU-min an arm. A divergence under 1.70 is refused by
the guard (`core/train_guard`) and read as such, not re-run.

## The read

**Statistic.** For a late arm on the third order, per item, S_L = Σ_o E(288 + o), o ∈ {32, 48, 64,
96}, E(s) = count_arm(s) − count_BK_3(s) (`c8pop_rules.excess`, the late half of (o′)'s D). The late
ladder: BK_3 (1.0, S ≡ 0), BKL_3 (1.5054, ≈ 0.13 seen), BKLd158_3 (1.58), BKLd170_3 (1.70).

**Presence at one dose**, per new arm: `c8po_rules.sign_cell` of S_L per τ, `over_tau` across τ, then
the **run-noise bar 0.19 per item** at τ 9.61e-5 ((p)'s bar, the upper end of one same-order re-run's
difference on S: B_K↑ − BKD, 0.13 [0.06, 0.19]): **present** = "A above" and mean > 0.19; **below** =
"B above" and mean < −0.19; else **absent** (under one run's noise). A refused (diverged) arm is
**refused**.

**R_pp**, fixed here (in order):

| condition | R_pp |
|---|---|
| a check failed | descriptive: a check failed, nothing is worded |
| 1.58 present | late rises with the overshoot's size: present from 1.58 |
| 1.58 refused | late at 1.58 diverged: not read (R_match the same) |
| 1.58 not present, 1.70 present | late switches on between 1.58 and 1.70 |
| 1.58 absent, 1.70 absent | late flat through 1.70 (no excess above one run's noise) |
| 1.58 absent, 1.70 refused | late flat at 1.58; 1.70 diverged |
| otherwise (a "below" without a "present") | late below its twin at a dose read |

**R_match** (at the same factor, 1.58): per item, S_E(BKd158_3) − S_L(BKLd158_3), `sign_cell` per τ,
`over_tau`: "A above" → early above late at the same factor 1.58; "B above" → late above early; else
not separated.

**Checks** (a failure makes the read descriptive):
- **(n2)'s pinned reading** (`e9296bdfe37b`) re-derived from its records with the same numbers, and
  **(p)'s pinned reading** (`39d72f9dc72f`) gives the same S for BKd158_3 as this reader computes.
- **The dose landed (manipulation check):** each new arm's logged loss minus BK_3's, averaged over
  289–304, exceeds BKL_3's (a larger overshoot moves the loss more).
- **Known answers on the presence function:** BKL_3 reads "absent" and BKd158_3 (early, 1.58) reads
  "present" through the same code (both seen; they test the code path, not the science).
- **The twin check** (refusing): each new arm's loss at 257 equals BK_3's, its lr is factor × peak
  over 289–304 and the peak elsewhere, and its `perm_sha256` equals BK_3's.

**Beside, described only:** S_L per arm and τ with bootstrap CIs; per-offset E; the +32 column (the
transient's first size) and +64 + +96 (the re-rise); the ratio S_E / S_L at 1.5054 and 1.58; the
logged loss minus BK_3's over +1–16 and +65–96 from each overshoot's onset, early and late ((q)); the
late arms' count at 288 + 24 (= 312, inside no other ladder).

**Seen before this design.** BKL_3's S_L ≈ 0.13 (from (n2)'s D3 and (p)'s S_M); the early curve. The
bar is (p)'s. The new information is S_L at 1.58 and 1.70. **Before the rules were pushed** (U0, no
(p″) record or new loss read), the reader's checked path on the seen arms: (n2) and (p) re-derived
exactly; BKL_3 0.133 per item, "A above" (inside the run) but under the bar, so "absent"; BKd158_3
5.00, "present"; BKL_3's loss over BK_3's at 289–304 0.097. So "absent" can hold a within-run excess
smaller than one re-run's noise, as BKL_3's does.

## Lean (before any (p″) checkpoint)

If late's excess scaled with the factor as early's does (×2.1 from 1.5054 to 1.58), BKL_3's 0.13
would become ≈ 0.28 at 1.58. R_pp: present from 1.58 ≈ 35 %; switches on between 1.58 and 1.70 ≈ 25 %;
flat through 1.70 ≈ 25 %; 1.70 diverged ≈ 5 %; a check failure ≈ 10 %. R_match: "A above" ≈ 95 %.

## Exit condition and budget

**Exit:** R_pp and R_match read (or a check fails: descriptive). **Budget:** 2 units with the
close-out (U0 this design, trainer, rules, reader, tests; U1 training ≈ 1.9 GPU-h, records ≈ 20
GPU-min, the read in CPU seconds, the one page). Closes at budget whatever it reads.

## Decisions (Claude's, each the user's to overrule)

- **D1 (p″) before (p′).** Below 1.4227 the early curve predicts S under the bar (a power law in
  c − 1 gives ≈ 0.17 at 1.36 and ≈ 0.08 at 1.32; a log-linear fit ≈ 0.11 at 1.32), so (p′)'s single
  runs could not tell a switch-on from a smooth fall at the noise floor. (p″) asks a question one run
  per dose can answer (present at a dose where early reads 5.00, or not), and it bears on 225.
- **D2 Doses 1.58 and 1.70**, not (p)'s 1.4640 and 1.58: late at 1.5054 already reads ≈ 0.13, so a
  smaller late dose says little; 1.58 is the matched-factor point; 1.70 reaches past every dose read.
  Risk: 1.70 may diverge (no arm has run above 1.58); that outcome has its own row.
- **D3 The factor is the dose**, not the movement: late's state at 288 is 32 updates more trained, so
  the same factor may move the weights by a different amount than early's. The loss excess over
  289–304 is beside and a check; matching on movement is the scale question (p) left open.
- **D4 The third order only, one run per dose, (p)'s bar.** As (p)'s D1, D3.
- **D5 No literature scan.** No new method; the arms reuse (n2)'s trainer loop and producer.
- **D6 No `tools.design_preflight` report** (added after the read, retrospective; CodeRabbit on
  #470). `CLAUDE.md` asks a design to cite one before it freezes; this design did not, nor did (p)
  or (n2). The tool asks whether a per-unit statistic can reject against a null population (step
  0, random weights) with planted doses; this rule decides by an item sign-flip test plus a fixed
  run-noise bar, with no null population on this order to feed it. The calibration it stands for
  was the known-answer pair run through the reader before the rules were pushed (BKL_3 "absent",
  BKd158_3 "present"; "Seen before"). What that does not give is the tool's floor and power
  check; the missing late-step null is (p‴) (`status-C.md` "C8′ (p″) on one page").

## Worth challenging (for the PR)

1. **The bar is set from another order's one re-run**, and S_L at 1.58 may sit near it (the lean's
   0.28), so "present" or "absent" near 0.19 is not settled.
2. **The factor, not the movement, is matched** (D3): a "late flat" could be a late overshoot that
   moves the weights less.
3. **Skipping (p′)** (D1): the switch-on question at early timing stays open.
