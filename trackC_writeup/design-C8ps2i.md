# Track C — design: C8′ (s2⁹), does (s2′)'s calm go with the switch?

**Opened 2026-12-09** (15:45) on the user's "continue from state, work for a minimum of 5 hours",
after (s1′i)'s close. Claude's pick under Blocked 226 (e) ((s3′)'s groundwork: whether the calm is a
cause first needs whether it goes with the excess at all), the user's to overrule. Tier 1, CPU only,
stored training logs; no new run. Code `c8ps2i.py`, tests `tests/test_trackC_c8ps2i.py`. **Pushed
before κ over its primary window is computed for any arm.** Budget: 1 unit + close-out, CPU minutes.

## What it is for

(s2′) found every early 16-update arm's ‖g‖ below its twin's in its window ("a raised rate during
the restart's bounce cuts it short"). (s1′h), (s2⁸) and (s1′i) found that at 1.58 the excess
switches on with the high rate at 262: arms with 262 high carry S ≈ 0.8–1.6, arms without it ≈
0.1–0.3. If the calm is part of how the overshoot makes the excess, the switch-on arms should be the
calmer ones after the windows end; if the calm is a by-product of any raised rate, it should not
separate them.

## What was seen before this design

S for every arm below (pinned readings). ‖g‖ and loss at 258–264 for order 3's four arms and BK_3
(`c8ps1i read.json` beside), and at 261–263 on order R ((s1′h)'s post hoc log reading: the arms with
1.58 at 262 have ‖g‖ ≈ 4.1 at 263, the others 2.3–2.5). **Not seen:** ‖g‖ at 265–272 for any of the
short-window arms.

## The arms (fixed)

| order | arm | 1.58 at | S | twin |
|---|---|---|---|---|
| R | BKd158q_R | 257–260 | 0.18 | BK_R |
| R | BKd158w5_R | 257–261 | 0.32 | BK_R |
| R | BKd158sk_R | 257–260, 262 | 0.78 | BK_R |
| R | BKd158w6_R | 257–262 | 1.63 | BK_R |
| R | BKd158w6b_R | 257–262 (re-run) | 1.45 | BK_R |
| R | BKd158h_R | 257–264 | 2.41 | BK_R |
| 3 | BKd158q_3 | 257–260 | 0.14 | BK_3 |
| 3 | BKd158w5_3 | 257–261 | 0.24 | BK_3 |
| 3 | BKd158sk_3 | 257–260, 262 | 1.03 | BK_3 |
| 3 | BKd158w6_3 | 257–262 | 1.03 | BK_3 |

Beside only (still at 1.58 through 272): BKd158_R (5.61), BKd158_3 (5.00).

**Checks:** each log covers 257–272 with lr = 1.58 × peak at exactly the arm's high-rate updates and
the peak elsewhere (its trainer's ``rate``); ‖g‖ at 257 equal to its twin's (same start, same batch;
|ln ratio| ≤ 1e-5).

## The read (fixed here)

κ_post(X) = mean over t ∈ 265–272 of ln(‖g‖_X,t / ‖g‖_twin,t) (the pre-clip ‖g‖ each log records;
(s2′)'s κ on a window every short arm spends at the peak). S: each arm's pinned per-item mean at τ
9.61e-05.

**R_cs**, Spearman's ρ between κ_post and S over the ten arms (ties averaged):

| label | condition |
|---|---|
| "calm goes with the excess" | ρ ≤ −0.6 |
| "louder goes with the excess" | ρ ≥ +0.6 |
| "not related" | otherwise |

**Beside:** ρ within each order (6 and 4 arms); the switch contrast Δ = mean κ_post over the arms
with 1.58 at 262 (sk, w6, w6b, h on R; sk, w6 on 3) minus over those without (q, w5 on both),
against the one re-run pair's |κ_post(w6_R) − κ_post(w6b_R)|; κ over 262–264 (seen in part) and over
257–261; the 16-update arms' κ over 265–272 (in their window); the logged loss ratio over 265–272.

**Lean** (before κ_post): "louder goes with the excess" ≈ 35 %, "not related" ≈ 40 %, "calm goes
with the excess" ≈ 25 %.

**Calibration:** planted κ/S sets in the tests (a monotone decreasing set reads "calm …", increasing
"louder …", a shuffled one "not related"). No null population; ten arms give ρ a wide spread, so the
0.6 bar is a description's, not a test's (the exact two-sided p for |ρ| ≥ 0.6 at n = 10 is ≈ 0.07).

**Not established by design:** cause (this is co-variation across arms on two orders); one run per
arm but one pair; whether κ, a contrast with a twin still in its restart bounce, means the same at
265–272 as in (s2′)'s windows.
