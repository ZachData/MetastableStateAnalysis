# Track C — design: C8′ (s2⁸), is the window's switch the count or update 262?

**Opened 2026-12-09** (08:05) on the user's "continue from state for at least 5hrs", at (s1′h)'s close
(S 0.32 at a 5-update window of 1.58, 1.63 at 6; `status-C.md` "C8′ (s1′h) on one page"). Claude's pick,
the user's to overrule; it follows a **post hoc** reading of the training logs. Tier 1. Scan: `lit-C8s.md`
(the edge-of-stability and catapult lead, ROADMAP §10 45). Trainer `c8ps2h_train.py` (a copy of
`c8ps1h_train.py` with one skipped update; the others untouched), tests `tests/test_trackC_c8ps2h_train.py`;
the arm's check, records and S through `c8ps1f.py` (tables only); the read `c8ps2h.py` (pure `r_skip`,
tested). **Pushed before the arm's first update.** Budget: 1 unit, ≈ 50 GPU-min (no patching).

## What it is for

At 1.58 on order R, a 5-update window (257–261) gives S 0.32 and a 6-update one (257–262) 1.63. The
logged loss at update s is evaluated before update s's step (it is equal across all 1.58 arms up to the
first update where their rates differ). Every 1.58 arm's loss spikes at 261 (9.53; twin 6.97), set by
updates ≤ 260; w5 takes the step at the spike (261) at 1.58 and the next (262) at 1.0; w6 takes both at
1.58, and only w6's loss stays up at 263. Two readings fit: the switch needs **six** high-rate updates
(a count), or it needs the high rate **at update 262**, the step after the one at the spike.

## The arm

**BKd158sk_R**: BKM_R's recipe on order R, factor 1.58 at updates 257–260 and **262**, the peak at 261
and from 263 (five high-rate updates, as w5; high at 262, as w6). `c8ps2h_train train --arm BKd158sk_R`
(≈ 43 GPU-min), root `Mets_hdd_storage/c8p/s2h`. Check, records, S: `c8ps1f` (its check reads the rate
from the trainer, so the skip is checked update by update), out `data/trackC/c8p/2026-12-09-s2h`.

## The read (fixed here, before the arm's first update)

S_sk, S_5 = 0.3164, S_6 = 1.6289 per item (τ 9.61e-05; w5's and w6's pinned S readings, `ada91c38dd48`,
`8e50be9309ea`). CI: S_sk's percentile bootstrap over the 256 items, 5000 draws, seed 0. Midpoint
m = (S_5 + S_6) / 2 = 0.973.

| condition | R_skip |
|---|---|
| a check failed | descriptive (a check failed) |
| CI's low end > S_5 and S_sk ≥ m | **"update 262"** (the high rate at the step after the spike's step switches it on) |
| CI's high end < S_6 and S_sk < m | **"the count"** (five high-rate updates are not enough, wherever the fifth falls) |
| else | **"not separated"** |

Beside (no label): the loss and ‖g‖ at 261–266 against w5's and w6's; S per state; the share of items
above zero.

**Calibration** (a test before any record): planted per-item S equal to w5's items reads "the count",
w6's "update 262"; a planted mix (half each) reads by its mean (0.97 sits on m, so either label or "not
separated", recorded as the rule's boundary case, not asserted).

**Lean** (before the first update): "update 262" ≈ 40 %, "the count" ≈ 35 %, "not separated" ≈ 25 %.
The state at 262 differs between the arms (the skip arm reaches it with a peak-rate step at the spike,
as BKd158q_R did: loss 8.13 against 8.06), so either outcome confounds the step at 262 with the state it
meets.

**Exit and budget:** R_skip; one arm; ≈ 50 GPU-min; CPU read.

**Not established by design:** one run (its run noise unmeasured, near a switch); one order; one
factor; "update 262" names a position relative to this order's spike, not a mechanism.

## Worth challenging

1. **Built on a post hoc log reading.** The log shows where the arms part; the test picks one
   alternative to it. The alternative was to park it for the user.
2. **The midpoint rule.** S is not linear in anything here; m is a convention between two points. The
   mean picks m's side; the CI must exclude only the opposite reference point, so a CI containing m
   can still get a label (as it did: CodeRabbit on #476; corrected text, added after the read).


## Added after the read: no `tools.design_preflight` report (CodeRabbit on #476)

`CLAUDE.md` asks a design to cite its preflight report's sha256 before it freezes; this one does not.
The tool's populations (nulls, a trained population at an unscored step, a planted control at three
doses) do not map onto a gate on S or a placement rule on ν; the planted calibration tests in
`tests/test_trackC_c8ps1f.py` / `test_trackC_c8ps2h.py` are the only evidence of what the rule can
tell apart, and they are partial (no null population). Retrospective, as #472's (`design-C8ps3.md`).
