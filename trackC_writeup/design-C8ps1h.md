# Track C — design: C8′ (s1′h), the window curve at 1.58 between 4 and 8 updates

**Opened 2026-12-09** (06:10) on the user's "continue from state for at least 5hrs", at (s1′g)'s close
("not size-matched": S 0.18 at 4 updates, where (s1′f)'s arm gave 2.41 at 8). Claude's pick, the
user's to overrule. Tier 1, descriptive first; a conditional patching read second. Scan: `lit-C8s.md`.
Trainer `c8ps1h_train.py` (a copy of `c8ps1g_train.py` with a table of three arms; the earlier
trainers untouched), tests `tests/test_trackC_c8ps1h_train.py`. Wrapper `c8ps1f.py`, extended to these
arms (`gate`, `r_size` unchanged). **Pushed before any of its arms' first update.** Budget: 1 unit +
close-out; at most two arms (≈ 85 GPU-min) and one patching (≈ 2.3 GPU-h).

## What it is for

1. **The window curve** (descriptive): at 1.58 on order R the excess S over the twin BK_R is 0.18,
   2.41, 5.61 after windows of 4, 8, 16 updates: it switches on between 4 and 8. Where, and how
   sharply, bears on "early" as a mechanism (an overshoot needs a minimum duration, as (p) found a
   dose curve with no switch-on above 1.4227). One more and at most two more points.
2. **(s1′f)'s question, if an arm lands in the gate:** dose against excess size in the homes, read
   by R_size verbatim (`design-C8ps1f.md` "The read").

## What was seen before this design

S only, for spans 4, 8, 16 at 1.58 and for BKM_R (1.4227 × 16, S 1.06). No home of any 1.58
short-window arm.

## The arms, and the bisection (fixed here)

| arm | factor × window | when |
|---|---|---|
| **BKd158w6_R** | 1.58 × 257–262 (6) | first |
| BKd158w5_R | 1.58 × 257–261 (5) | only if S(6) > 1.594 |
| BKd158w7_R | 1.58 × 257–263 (7) | only if S(6) < 0.797 |

Gate: S ∈ [0.75, 1.5] × S_BKM_R = [0.797, 1.594], τ 9.61e-05 (as (s1′f)). If S(6) is in it, BKd158w6_R
is patched and no second arm runs. Else the one second arm named above runs; if it is in the gate it
is patched; else the unit closes at "not size-matched" with the curve. Never more than one patched arm.

Each arm: BKM_R's recipe on order R (`c8ps1h_train train --arm <A>`, ≈ 36 GPU-min), (s1′f)'s check,
records at 280–352 (`data/trackC/c8p/2026-12-09-s1h/arm`), U1 S with the three self-checks. The
matched arm's S reading pinned in `c8ps1f_pins.py` before any hybrid; (s1′e)'s patching through
`c8ps1f` with its cache guard; `c8ps1f size --arm <A>`.

## The read

**The curve** (descriptive, no label): S per item with a bootstrap 95 % CI, per state, the share of
items above zero, at every span run (4, 5 or 7, 6, 8, 16).

**R_size** on a matched arm: `c8ps1f.r_size` and its calibration tests unchanged. The window confound
(`design-C8ps1g.md`) holds with 6 (or 5, 7) updates against 16.

**Lean** (before any first update): S(6) in the gate ≈ 40 %, above ≈ 35 %, below ≈ 25 %; a matched arm
by the end ≈ 60 %. On R_size if run: "not separated" ≈ 50 %, either label ≈ 25 %.

**Not established by design:** one run per span (near a switch, run noise may move S by more than the
gate's width; unmeasured); one order; one factor.

## Worth challenging

1. **A third attempt at size-matching.** Each attempt chose its span after the previous S. The homes
   are unseen throughout, but three tries at a gate is a forking path in the knob; the read is R_size's
   fixed rule on whichever arm lands, named as such.
2. **Bisection over a grid.** Spans 5, 6, 7 together (≈ 1.8 GPU-h) would give the full curve; the
   bisection spends at most two arms and keeps a patching inside the session.

## Added 2026-12-09 (08:48), before its first update: a re-run of BKd158w6_R

`/challenge-pr` on #476 (round 2, finding 2): one run per span, at a switch. **BKd158w6b_R**, a
same-recipe re-run of BKd158w6_R (`c8ps1h_train`, its table; the same order, init and code path, so it
differs by GPU nondeterminism only, as (s1′c), (s1′d)'s re-runs did), then (s1′f)'s check, records and S
(out `2026-12-09-s1h`). **Read (descriptive, no label):** S_w6b with its bootstrap CI, and the paired
per-item difference w6b − w6 with its bootstrap CI (5000 draws, seed 0). If S_w6b falls in the gate
[0.797, 1.594] it is a size-matched arm under (s1′f)'s gate as written; whether to patch it, or w6, stays
Blocked 228 (the user's). ≈ 43 GPU-min + 6 min records; no patching here.


## Added after the read: no `tools.design_preflight` report (CodeRabbit on #476)

`CLAUDE.md` asks a design to cite its preflight report's sha256 before it freezes; this one does not.
The tool's populations (nulls, a trained population at an unscored step, a planted control at three
doses) do not map onto a gate on S or a placement rule on ν; the planted calibration tests in
`tests/test_trackC_c8ps1f.py` / `test_trackC_c8ps2h.py` are the only evidence of what the rule can
tell apart, and they are partial (no null population). Retrospective, as #472's (`design-C8ps3.md`).
