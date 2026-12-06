# Track C — design: C8′ (o′) and (q), the arms' no-overshoot twin and their logged losses

**Opened 2026-12-06** on the user's "work on state for the next 5 hrs" (Claude's pick of two
unscheduled ROADMAP §8 C8′ candidates: (o′), corrected below, and (q)). Tier 1, descriptive beside a
sign rule. **Blocked 199 was decided (a) on 2026-12-03, the user's: the paper says "timing or age".**
This read does not reopen it. Whether a result here changes the paper's sentence is the user's call.
*(Framing corrected after U0's push, before any B_K record: the first draft called 199 open.)* Rules: `c8pop_rules.py`; reader: `c8pop.py`; tests: `tests/test_trackC_c8pop.py`. All
pushed before any B_K record on `val`.

## The correction this starts from

Blocked 199 (c) and `status-C.md` "C8′ (o) on one page", Parked 1, say A0 at 320 and 384 is "the
late arms' own schedule with no overshoot" and that B_K "runs flat at the peak rate, not on A0's
schedule". **The logs say the reverse.** Every C8′ arm (BKL's `meta.json`: "rate: peak; 1.5054 ×
peak for 289–304") runs at the peak rate (1e-3) from 256 outside its 16-update window, as B_K does
("peak flat"). A0 is on its warmup schedule (lr 1.8e-4 at 257, 2.7e-4 at 384). BKL's logged loss
equals B_K's to 1e-3 through 288, the update before its window (5.717 against 5.716). So **B_K is
the arms' no-overshoot twin** on B_K↑'s order: the same init (A0's 256, B_K's moments), rate and rows,
without the window. A0's slope would have measured a run at a fifth of the rate.

## What it is for

(o) read early above late at the shared steps under two assumptions, A-fade (an overshoot's added
count does not grow 16–80 updates after it) and additive age (age adds the same to every arm). A
post hoc bound contradicts the two jointly on B_K↑'s order (§3.97). With the twin, the step is
differenced out per item: E_arm(s) = count_arm(s) − count_BK(s) is the overshoot's excess, and
comparing excesses **at matched offsets** needs additive age only. A-fade drops out.

## The read (`val`'s first 256, never `test`)

**Offsets** o ∈ {32, 48, 64, 96} from each window's start (early 256, late 288): the offsets at
which the early arm (280–352), the late arm (312–384) and B_K (280, 288, 304, 320, 336, 352, 384:
no 312, no 368) all hold a state. Early at 288, 304, 320, 352; late at 320, 336, 352, 384.

**Statistic** per item and τ: D = Σ_o [E_A(256 + o) − E_B(288 + o)], (k)'s `outside_count` as in
(m)–(o). **Pairs:** M_e = BKM − BKL, X_e = BKX − BKL (B_K↑'s order; BKR's has no twin). **Cell,
sign only** (`c8po_rules.sign_cell`, unchanged: sign-flip p ≤ 0.05, 100 000 draws). Over τ, one cell
everywhere → it, else "mixed".

**R_op** (in order): a check failed → descriptive; either pair "B above" → late's excess above
early's; both "A above" → **early's excess over B_K above late's at matched offsets in both pairs**;
one → in one pair only; else not shown.

**R_age**, the age term itself: G = Σ_o [count_BK(288 + o) − count_BK(256 + o)]. "B above" → B_K's
count falls with step (age alone would put early above late); "A above" → it rises (age works
against early above late); else flat. Identity: the raw matched-offset contrast over the same
offsets equals D − G, item for item (a check).

**What each R_op would mean for the paper's sentence** (stated now; 199 (a) stands unless the user reopens it):

| R_op | meaning |
|---|---|
| BOTH | on B_K↑'s order, early's overshoot leaves more excess than late's at equal time since each, under additive age alone (A-fade not needed). It is the order where the bound broke the conjunction. One order only: (n1)/(o) asked for both, and BKR's order has no twin |
| ONE / NOT_SHOWN | the matched-offset contrast is not shown to survive removing the step; "timing or age" |
| LATE | late's excess is larger in a pair: the early-above-late reads were the step's |

**Checks** (a failure makes the read descriptive): positive control, B_K↑'s excess at offset 32
(288, 16 updates after its full overshoot) "A above" at every τ; planted null, 200 random per-item
sign swaps of B_K↑ − BKL's D, share separated ≤ 0.10 at every τ; the identity. **Known answers,
refusing:** (1) `ka`: this file's forward path reproduces (m) U1c's BKL records at its six states,
first 8 items, e1c to 1e-5, ids exactly; (2) each arm's six-state S re-derived from its records equals
the stored S (through `c8po`); (3) B_K's provenance (`bk_ok`: rate "peak flat", init A0's 256, lr at
peak on every logged update 257–384, every state saved).

**Beside, described only:** per arm, the mean excess at each offset (A-fade, within each arm, under
additive age: now readable); the raw matched-offset contrast over the same four offsets; the
same-recipe re-run's D (B_K↑ − BKD) as a scale; B_K's per-state mean.

**(q), described only, no label:** each arm's logged loss (`train_log.jsonl`) averaged over spans
after its window's start (+1–16, the window; +17–32; +33–64; +65–96; +97–128), the peak in the first
32, and on B_K↑'s order the same minus B_K's at the same updates. BKR's order: raw only.

## Lean (before any B_K record)

R_op BOTH ≈ 45 %, ONE ≈ 20 %, NOT_SHOWN ≈ 30 %, LATE ≈ 5 %. R_age: flat ≈ 50 %, rises ≈ 30 % (BKL
and BKL_R rise 320 → 384, and BKL ≈ B_K before its window), falls ≈ 20 %.

## Exit condition and budget

**Exit:** R_op and R_age read (or a check fails: descriptive), (q)'s table printed. **Budget:** 2 units
with the close-out (U0 this design, code, tests; U1 `ka` ≈ 1 GPU-min, B_K's 7 × 256 records ≈ 20
GPU-min on the 3080, the read in CPU seconds, the one page).

## Decisions (Claude's, each the user's to overrule)

- **D1 B_K, not A0** (the correction above). A0 is kept out: its schedule is not the arms'.
- **D2 Four offsets, not six.** B_K has no 312 or 368; re-training B_K with them (≈ 45 GPU-min) would
  be a new run whose match to the saved B_K is itself a question. Rejected.
- **D3 Sign only, B_K↑'s order only**, as (o) (no R for D; the re-run's D printed beside as a scale).
- **D4 No literature scan.** A difference-in-differences against a twin; no new method. (m)'s
  addendum (`lit-C8p.md`) covers the statistic.

## Worth challenging (for the PR)

1. **Additive age is still assumed.** A twin removes the step only if the step adds the same to both.
   One twin cannot test that; an age × overshoot interaction reads as timing.
2. **One order.** (n1)/(o) asked for both orders before "timing"; BKR's order has no twin. BOTH here
   is a statement about B_K↑'s order, the one where (o)'s bound broke.
3. **Post hoc on read arms.** Every arm's counts have been read; only B_K's are new. The rule could
   have been shaped by the arms' per-state means (`c8po` beside), which are known.
