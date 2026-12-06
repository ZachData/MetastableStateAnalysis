# Track C — design: C8′ (o″), the no-overshoot twin on BKR's data order

**Opened 2026-12-06** on the user's "work on state for the next 5 hrs": Blocked 225 (c), Claude's
pick on that delegation, **the user's to overrule**. The paper's word stays theirs: 199 (a) stands,
and 225 asks whether to move it. Tier 1. Trainer `c8popp_train.py`, rules `c8popp_rules.py`, reader
`c8popp.py`, tests `tests/test_trackC_c8popp.py`. This design and the trainer are pushed before any
BK_R checkpoint, and the rules and reader before any BK_R record.

## What it is for

(o′) (`status-C.md` "C8′ (o′) and (q) on one page") read early's excess over B_K above late's at
matched offsets, on B_K↑'s order only, because BKR's order had no twin. (n1) and (o) asked for
**both orders** before "timing". (o″) trains that twin, **BK_R**: B_K's recipe (A0's 256, B_K's
moments, the peak rate flat, no window) on BKR's permutation (`c8pm_train.order()`, seed 1). These
are the rows BKR, BKM_R, BKX_R and BKL_R trained on. It then reads (o′)'s statistic on that order.

## The run

BK_R: updates 257–384, saves at 280, 288, 304, 312, 320, 336, 352, 368, 384 (every state either the
early or the late arms hold), ≈ 1 GPU-h. The guards are (n1)'s (`core/train_guard`). **Twin check,
refusing** (as `c8pop_twin`): each BKR-order arm's loss at 257 equals BK_R's (identical weights and
rows before any update), and the arm's lr is the peak outside one constant window.

## The read (`val`'s first 256, never `test`)

**Unchanged from (o′):** offsets {32, 48, 64, 96}, E_arm(s) = count_arm(s) − count_twin(s),
D = Σ_o [E_A(256 + o) − E_B(288 + o)], `c8po_rules.sign_cell`, over τ. BK_R also holds 312 and 368,
but the rule keeps (o′)'s four offsets, so both orders are read alike. The six-offset version is
printed beside.

**Pairs:** B_K↑'s order, twin B_K: M_e = BKM − BKL, X_e = BKX − BKL ((o′)'s D, re-derived from
(o′)'s records). BKR's order, twin BK_R: M_eR = BKM_R − BKL_R, X_eR = BKX_R − BKL_R.

**R_o″** (in order):

| condition | R_o″ |
|---|---|
| a check failed | descriptive: a check failed, nothing is worded |
| any of the four pairs "B above" | late's excess above early's in at least one pair |
| all four "A above" | **early's excess over its twin above late's at matched offsets on both data orders** |
| BKR's order's two "A above", not B_K↑'s | on BKR's order only |
| B_K↑'s order's two "A above", not BKR's | on B_K↑'s order only (as (o′)) |
| otherwise | not shown on both orders |

**R_age_R**, as (o′)'s R_age, on BK_R (G_R = Σ_o [BK_R(288 + o) − BK_R(256 + o)]).

**Checks** (a failure makes the read descriptive): the positive control, BKR's excess over BK_R at
+32 "A above" at every τ (BKR is B_K↑'s recipe on this order); the planted null, 200 random per-item
sign swaps of BKR − BKL_R's D, share separated ≤ 0.10; the identity raw = D − G_R on BKR's order;
and (o′)'s checks re-passing on B_K↑'s order. **Known answers, refusing:** this forward path
reproduces U1c's BKL records (as (o′)'s `ka`); every arm's six-state S re-derived equals the stored S
(through `c8po`); (o′)'s B_K records are accepted under (o′)'s code and producers; the twin check.

**Beside, described only:** per arm, the mean excess at each offset on BKR's order; the six-offset D
on BKR's order (24–96); the order-pooled D per pair, (D_M + D_MR) / 2; G against G_R (is the age
term the same on both orders?); BK_R's per-state mean; (q)'s loss spans on BKR's order, now over
BK_R.

## Lean (before any BK_R checkpoint)

R_o″ "both orders" ≈ 55 %; "B_K↑'s order only" ≈ 30 % (BKL_R's per-state counts sit higher than
BKL's at 312, so its excess may be positive); "late above" ≈ 5 %; check failure ≈ 10 % (a twin
that does not match its arms' start).

## Exit condition and budget

**Exit:** R_o″ read (or a check fails: descriptive). **Budget:** 2 units with the close-out (U0 this
design, the trainer, rules, reader, tests; U1 training ≈ 1 GPU-h, `ka` and BK_R's 9 × 256 records
≈ 10 GPU-min, the read in CPU seconds, the one page). Closes at budget whatever it reads.

## Decisions (Claude's, each the user's to overrule)

- **D1 One twin run, not a re-run of B_K too.** B_K's own re-run spread is not measured; the
  same-recipe pair B_K↑ − BKD (0.13) stays the scale.
- **D2 (o′)'s four offsets on both orders**, so the label reads the same statistic twice.
- **D3 "Both orders, all four pairs"** for the top label, the standard of (n1) and (o).
- **D4 No literature scan.** No new method (D4 of (o′)).

## Worth challenging (for the PR)

1. **Additive age stays assumed** on both orders (the age-period-cohort identity; (o′)'s bound on
   what a no-timing story needs carries over).
2. **Two orders is still two runs per arm.** "Both orders" is (n1)'s bar, not a test across runs.
3. **Post hoc on read arms.** BKR's-order arms' per-state means are known from (o).
