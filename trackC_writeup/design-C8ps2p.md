# Track C — design: C8′ (s2′), a rule on calming, read on every stored arm

**Opened 2026-12-07** on the user's "continue on state for 5hrs" (STATE Blocked 226, recommended
(e) (s2′)). Claude's pick, the user's to overrule. Tier 1. Scan: `lit-C8s.md` covers it (the
statistic is the logged gradient norm; no new id). Code `c8ps2p.py` (rules in it, tested in
`tests/test_trackC_c8ps2p.py`). **This design and its code are pushed before any arm's gradient
norm is read.**

## What it is for

(s2) read, post hoc, that **the early 1.58 overshoot calms the run while still at 1.58×** (from its
sixth window update: pre-clip ‖g‖ median 1.1 against the twin's 2.3 over 262–272, c_g up, B_simple
up) and **the late one only after its window** (‖g‖ 1.07 against 0.61 over 290–304). One order,
one factor, one run each, and a description, not a rule. §10 45 (s2′) asked for a rule fixed
before a run on another order or factor, with a re-run for its spread (≈ 1.5 GPU-h).

**Change from that wording (no GPU):** every stored C8 arm already logs the pre-clip ‖g‖ per update
(`grad_norm` in each `train_log.jsonl`, written by `c4_train.step_once`). Ten early arms and five
late arms over three data orders and five factors, and eight same-recipe re-run pairs, are on disk.
So the rule is fixed here and read on all of them on the CPU. c_g and B_simple exist only for (s2)'s
three runs and are not read; a run that logs them on another order is carried (below).

## The statistic

For arm X with twin Tw on the same data order, g the logged pre-clip ‖g‖ at update t:

**κ(X; W) = mean over t ∈ W of ln(g_X(t) / g_Tw(t)).**

- **W_in**: the window's last 11 updates, 262–272 (early arms), 294–304 (late arms). The first five
  window updates are skipped: (s2) saw the restart spike there, larger in E (that is where the
  window placement comes from; (s2)'s runs are therefore the rule's source, not its test).
- **W_after** (beside): the 16 updates after the window, 273–288 / 305–320.
- **W_spike** (beside): the window's first five updates, 257–261 / 289–293.

## The noise bar and the positive control (computed first, U0)

**Null pairs** (same recipe, same order, run twice; never scored):

| pair | recipe | order |
|---|---|---|
| `c4pdf/BK` – `c8/u2/BK2` | twin | 1 (B_K's) |
| `c8p/n2/BK_3` – `c8p/pnull/BK_3` | twin | 3 |
| `c8p/n2/BK_3` – `c8p/s2/T` | twin | 3 |
| `c8/u3/BKup_c1.5054` – `c8p/h/BKD_c1.5054` | early 1.5054 | 1 |
| `c8p/n2/BKM_3` – `c8p/pearly/BKM_3` | early 1.4227 | 3 |
| `c8p/p/BKd158_3` – `c8p/s2/E` | early 1.58 | 3 |
| `c8p/u1f/BKL` – `c8p/u1/BKL` | late 1.5054 | 1 |
| `c8p/pp/BKLd170_3` – `c8p/parm/BKLd170_3` | late 1.70 | 3 |

For each pair ν = mean ln(g_A / g_A′) over both W_in windows (262–272 and 294–304, each separately).
**b = the largest |ν|** over the 8 pairs × 2 windows. **τ = max(ln 1.25, 2b)**, fixed by this formula
before any arm is read.

**Positive control:** κ(`s2/E`; 262–272) against `s2/T` must be below −τ (from (s2)'s medians it is
≈ −0.7; this is the rule's source run, so it checks the pipeline, not the claim).

## The read (fixed here)

Per arm: **"calm"** if κ(X; W_in) < −τ; **"louder"** if > +τ; else **"level"**.

**The family** (fixed now; the first run of each recipe; re-runs are null pairs only; (s2)'s runs
and the placement trials `c8/u3/BKup_c1.4658` excluded):

| | order 1 (twin `c4pdf/BK`) | order R (twin `c8p/opp/BK_R`) | order 3 (twin `c8p/n2/BK_3`) |
|---|---|---|---|
| early, 257–272 | B_K↑ 1.5054 (`c8/u3`), BKM 1.4227 (`c8p/h`), BKX 1.3962 (`c8p/j`) | BKR 1.5054 (`c8p/m`), BKM_R 1.4227, BKX_R 1.3962 (`c8p/n1`) | BKM_3 1.4227, BKup_3 1.5054 (`c8p/n2`), BKd146_3 1.4640, BKd158_3 1.58 (`c8p/p`) |
| late, 289–304 | BKL 1.5054 (`c8p/u1f`) | BKL_R 1.5054 (`c8p/n1`) | BKL_3 1.5054 (`c8p/n2`), BKLd158_3 1.58, BKLd170_3 1.70 (`c8p/pp`) |

n_E = calm early arms of 10, n_L = calm late arms of 5.

**R_calm**, in order: a check failed → descriptive; n_E = 10 and n_L = 0 → **"replicates on every
arm: early calms in its window, late does not"**; n_E ≥ 8 and n_L ≤ 1 → **"replicates on most
arms"**; n_E ≥ 8 and n_L ≥ 2 → **"both calm"**; else **"not replicated"**.

**R_dose** (order 3's four early arms, whose transient S rises with the factor, 0.53, 0.99, 2.33, 5.00
per item, (p)): **"calm grows with the dose"** if κ_in strictly decreases from 1.4227 to 1.4640 to
1.5054 to 1.58 and κ_in(1.58) − κ_in(1.4227) < −2b; else **"not shown"**. Under exchangeable doses a
strict order has probability 1/24; four points, one order.

**Checks** (a failure makes both reads descriptive):
1. **Each log is its recipe:** every family arm's, twin's and null pair's `lr` equals factor × 1e-3
   inside its window and 1e-3 elsewhere, over 257–320 (1e-9 relative); every log covers 257–320.
2. **Same start, same gradient:** on each order, g at 257 of every arm equals its twin's (all branch
   from A0's 256 with B_K's moments; |ln ratio| ≤ 1e-3); for the late arms, also mean |ln ratio| to
   the twin over 257–288 ≤ b (the same recipe until 288).
3. **b is small enough to read:** b < ln 1.25 / 2 = 0.112 (else τ grows past the placed floor: the
   read goes ahead with τ = 2b, and this is reported, not a failure).
4. **The positive control** above.

**Beside (described, no label):** κ over W_spike and W_after per arm; per-arm per-update ln ratios;
order 1's and R's three early doses' order; the loss ratio over the same windows (whether the calm
in ‖g‖ is the loss's); κ against S on order 3's seven arms ((p), (p‴)'s S), Spearman.
*(Where each is, after the read, CodeRabbit on #473: κ over W_spike, W_after and the per-update ln
ratios, `reading.json` `arms`; the loss ratio over W_in, W_spike, W_after, `arms` (`loss_lnratio_*`,
the last two added at the third making); each order's dose order, `dose_by_order`; the Spearman,
`status-C.md` "C8′ (s2′) on one page" (iv) only, from the record's κ and the status's S.)*

**Seen before.** (s2)'s T, E, L per-span medians (the rule's source); BK_3's g at 257–259 (1.04,
11.1, 9.0, printed while locating the logs for this design; outside every W_in); the arms' losses
((q), (p″)) and S values. Not seen: any family arm's g over any W_in or W_after.

**Lean:** R_calm "every arm" ≈ 40 %, "most arms" ≈ 25 %, "not replicated" ≈ 25 % (the smaller
factors, 1.3962 and 1.4227, may not calm by 25 %), "both calm" ≈ 10 %. R_dose "grows with the dose"
≈ 55 %.

**Exit and budget:** R_calm and R_dose read; 1 unit with the close-out; CPU minutes, no GPU.

**Not established by design:** that calming causes the transient (a co-occurring signature, read on
the same runs); c_g, f and B_simple on other orders (only ‖g‖ is logged); one twin per order, so
κ's order-to-order spread is not separated from the arm's.

**Carried, not run here:** a re-run on order 1 or R that logs c_g and B_simple (twin and early 1.5054,
≈ 1 GPU-h): whether the other calm signatures go with ‖g‖'s off order 3.

## Worth challenging

1. **No GPU run**, against §10 45's wording: the logged ‖g‖ is the statistic (s2)'s rule names, and
   the stored arms give more orders, factors and re-runs than one new run would.
2. **W_in skips five updates**, placed on (s2)'s E; a window from 257 would mix the restart spike
   (larger in the arms) into the calm.
3. **τ's floor ln 1.25** is placed; the bar 2b is the re-run pairs' largest, not a quantile.
4. **The family excludes (s2)'s runs** (the rule's source) and BKup_c1.4658 (a placement trial
   without records). *(After the read, `/challenge-pr` on #473: the operative reason is that its log
   stops at 272, so it has no W_after, though its W_in is covered.)*
5. **No `tools.design_preflight` report**: the null here is the re-run pairs and the planted effect is
   (s2)'s own pair, both computed and gated in U0; there is no dose series of a planted effect.
