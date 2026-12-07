# Track C — design: C8′ (n2), a third data order with its own twin

**Opened 2026-12-06** on the user's "Continue working on state for 5hrs": ROADMAP §8 C8′ (n2), carried
at (o″)'s close (`status-C.md` "C8′ (o″) on one page", Parked 1). Claude's pick on that delegation,
**the user's to overrule**. The paper's word stays theirs (Blocked 225). Tier 1. Trainer
`c8pn2_train.py`, rules `c8pn2_rules.py`, reader `c8pn2.py`, tests `tests/test_trackC_c8pn2*.py`.
This design and the trainer are pushed before any (n2) checkpoint; the rules and reader before any
(n2) record.

## What it is for

(o″) read early's excess over its twin above late's at matched offsets on **two** data orders, with
the size moving with the order (0.35–1.10 per item; finding 3). Two orders are two runs per arm, so
neither the sign's stability nor the spread of D across orders is measured. (n2) re-trains the read
arms on a **third** order, unseen, and reads (o″)'s statistic there. It is the first C8′ read of this
contrast whose arms did not exist when the rule was written.

## The runs (a third order, seed 2; `c8pm_train.order(2)`)

Each copies its BKR-order counterpart's recipe (checked against that arm's `meta.json`) and changes
only the permutation of the same 128 × 1024 rows. ≈ 27 s an update on the 3080.

| arm | recipe of | updates | ≈ GPU-min |
|---|---|---|---|
| BK_3 (the twin) | BK_R: the peak, flat | 257–384 | 57 |
| BKM_3 (early) | BKM_R: 1.4227 over 257–272 | 257–352 | 43 |
| BKL_3 (late) | BKL_R: 1.5054 over 289–304 | 257–384 | 57 |
| BKup_3 (control) | BKR (B_K↑'s): 1.5054 over 257–272 | 257–352 | 43 |

Guards as (n1)'s (`core/train_guard`). Records: (o″)'s forward path on `val`'s first 256 (never
`test`), every saved read state, ≈ 40 GPU-min with the known answer.

## The read

**Statistic, unchanged from (o′)/(o″)** (`c8pop_rules`): offsets {32, 48, 64, 96},
E_arm(s) = count_arm(s) − count_twin(s), D = Σ_o [E_A(256 + o) − E_B(288 + o)], `c8po_rules.sign_cell`
per τ, `over_tau` strict. On the third order: **M_e3 = BKM_3 − BKL_3**, twin BK_3.

**R_n2** (in order):

| condition | R_n2 |
|---|---|
| a check failed | descriptive: a check failed, nothing is worded |
| M_e3 "B above" | late's excess above early's on the third order: the sign moves with the order |
| M_e3 "A above" | early's excess over its twin above late's at matched offsets on a third data order |
| otherwise | early's excess above late's not shown on the third order |

With (o″)'s "both orders" (M_e and M_eR "A above", re-read from its pinned `reading.json`), the third
row is worded "on three data orders" in the close-out; the rule's label is the third order's alone.

**R_age_3**, as (o′)'s R_age, on BK_3 (G_3 = Σ_o [BK_3(288 + o) − BK_3(256 + o)]).

**Checks** (a failure makes the read descriptive): the positive control, BKup_3's excess over BK_3 at
+32 "A above" at every τ; the planted null, 200 random per-item sign swaps of BKup_3 − BKL_3's D, share
separated ≤ 0.10; the identity raw = D − G_3. **Known answers, refusing:** the forward path reproduces
(m) U1c's BKL records (as (o″)'s `ka`); (o″)'s `reading.json` is the pinned file and passed its checks;
**the twin check, with #468's two gaps closed**: each arm's loss at 257 equals BK_3's, its lr is the
peak outside one constant window, **BK_3's own lr is the peak at every update**, and **all four arms'
`perm_sha256` are equal and differ from BKR's**.

**Beside, described only:** D_M per τ on each of the three orders (B_K↑'s, BKR's, the third) with
their range and standard deviation (the spread finding 3 asked for); per item, the order differences
D_M − D_M3 and D_MR − D_M3 with bootstrap CIs; G, G_R, G_3 (the age term on three twins); the
B_K↑-recipe spread, per item, of the six-state S over B_K↑, BKR and BKup_3 (the original (n2): "a third
permutation for R"), against (m)'s R on `val`; BK_3's per-state mean; the logged losses minus BK_3's
over (o′)'s spans ((q) on the third order).

## Lean (before any (n2) checkpoint)

R_n2 "A above" ≈ 65 %; not shown ≈ 22 % (D's size moved 3× between two orders, and a third could sit
low); "B above" ≈ 3 %; a check failure ≈ 10 %.

## Exit condition and budget

**Exit:** R_n2 read (or a check fails: descriptive). **Budget:** 2 units with the close-out (U0 this
design, trainer, rules, reader, tests; U1 training ≈ 3.3 GPU-h, records ≈ 40 GPU-min, the read in CPU
seconds, the one page). Closes at budget whatever it reads.

## Decisions (Claude's, each the user's to overrule)

- **D1 One early arm (M), not X too.** X is M's step on the ratio scale, 1.8 % smaller; on both earlier
  orders M and X read alike in sign ("A above"), not in size on BKR's order (D 1.10 against 0.55 per
  item at τ 9.61e-5; (o″)'s `reading.json`). Saves ≈ 43 GPU-min; the rule reads one pair, not two, and
  the spread beside compares M with M.
- **D2 Seed 2** for the order, placed (the next after BKR's 1); any seed ≠ 1 and ≠ the identity would do.
- **D3 B_K↑'s recipe re-run (BKup_3)** as the positive control, as on the other orders, and for the
  B_K↑-recipe spread beside (what (n2) first meant).
- **D4 No literature scan.** No new method.

## Worth challenging (for the PR)

1. **Three orders are still three runs per arm.** A third sign is a replication, not a test across
   runs; the spread of three D values is a range, not an interval.
2. **One pair on the third order** (D1) where (o″) asked for two; the label says so.
3. **Additive age stays assumed**, as in (o′) and (o″).
