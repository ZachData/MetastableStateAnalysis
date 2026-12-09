# Track C — design: C8′ (s1′g), dose against excess size, a knob that reaches the gate

**Opened 2026-12-09** (05:15) on the user's "continue from state for at least 5hrs", at (s1′f)'s close
("not size-matched": its one arm BKd158h_R missed the gate and its rule allowed no second arm;
`status-C.md` "C8′ (s1′f) on one page"). Claude's pick, the user's to overrule: it re-asks (s1′f)'s
question with a new span after seeing S, which the frozen (s1′f) design did not allow. Tier 1. Scan:
`lit-C8s.md` (as (s1)). Trainer `c8ps1g_train.py` (a copy of `c8ps1f_train.py` with this arm's window;
`c8ps1f_train.py` untouched), tests `tests/test_trackC_c8ps1g_train.py`. The wrapper is `c8ps1f.py`,
extended to this arm (its rules `gate` and `r_size` unchanged). **This design is pushed before the
arm's first update.** Budget: 1 unit + close-out, ≈ 3.2 GPU-h.

## What it is for

(s1′f)'s question, unchanged: on order R, do the homes of an early 1.58 arm whose excess matches BKM_R's
(S 1.06) sit where BKd158_R's do (S 5.61, "the dose's") or where BKM_R's do, interpolated in ln S ("the
size's or the window's")?

## What was seen before this design

S only, never a home, for the new arm or for X: S(1.58 × 8) = 2.41 and S(1.58 × 16) = 5.61 on order R
(S(1.4227 × 16) = 1.06). No hybrid of any (s1′f)/(s1′g) arm exists.

## The span: 4 (257–260)

Three models of S in the span through the two points at 1.58, each aimed at 1.0625:

| model | span aimed | S at span 3 / 4 / 5 |
|---|---|---|
| S linear in span | 4.63 | 0.41 / **0.81** / 1.21 |
| S ∝ span^a (through the origin; a = 1.22) | 4.08 | 0.73 / **1.04** / 1.36 |
| ln S linear in span ((s1′f)'s rule) | 0.24 | 1.42 / **1.58** / 1.76 |

Span 4 sits inside the gate [0.797, 1.594] under all three (at its two ends under the first and third);
5 only under two; 3 only under two. **Arm BKd158q_R: BKM_R's recipe on order R, factor 1.58 over
257–260, then the peak, trained to 352, saves 256, 272, 280–352.** `c8ps1g_train.py`, root
`Mets_hdd_storage/c8p/s1g`.

## What runs

| step | what | cost |
|---|---|---|
| train | BKd158q_R (`c8ps1g_train train --arm BKd158q_R`), detached | ≈ 45 GPU-min |
| check | `c8ps1f check --arm BKd158q_R`: (s1′f)'s check with this arm's window | CPU |
| records, S, gate | (s1′f)'s `arm-records` and `s`, out `data/trackC/c8p/2026-12-09-s1g`; the same three self-checks; the gate [0.75, 1.5] × S_BKM_R. **No further arm:** if this one misses, the unit closes at "not size-matched" | ≈ 5 GPU-min |
| pin | X′'s S reading's sha in `c8ps1f_pins.py` before any hybrid | — |
| patch | (s1′e)'s patching (P_M, P, P_L; B = BK_R) through `c8ps1f`, with its cache guard | ≈ 2.3 GPU-h |
| read | `c8ps1f size --arm BKd158q_R`: R_size, (s1′f)'s rule verbatim | CPU |

## The read

**R_size** as in `design-C8ps1f.md` "The read", the function `c8ps1f.r_size` unchanged, its calibration
tests unchanged (planted X at ν_D reads "the dose's", at ν_S "the size's or the window's", at S_X 0.8,
1.06, 1.59 on the real shares). w = ln(S_X′ / 1.0625) / ln(5.605 / 1.0625). The beside of (s1′f)'s
design, and X′'s R_loc and per-transition excess against BKM_R's and BKd158_R's.

**The cost of this knob**, stated up front: the window is now 4 updates against BKd158_R's 16 and
BKM_R's 16, so "the size's" reads "the size's or the window's" more strongly than in (s1′f), and X′'s
total extra step (0.58 × 4 = 2.3) is a third of BKM_R's (6.8).

**Lean** (written before the first update): "not separated" ≈ 50 %, "the size's or the window's" ≈ 25 %,
"the dose's" ≈ 25 %. (s1′f)'s lean, the size/dose split moved by X's S: at 1.58 the factor set S beyond
the total extra step, a hint that 1.58 does something the smaller factor does not; it says nothing
directly about where.

**Exit and budget:** R_size, or "not size-matched"; one arm; ≈ 3.2 GPU-h. If the session ends before the
read, the arm and its S stay and the rest is carried.

**Not established by design:** as (s1′f) (one run per arm, one order, the window confounded with size,
homes at the save states only).

## Worth challenging

1. **Re-asking after a gate miss.** (s1′f)'s design closed at "not size-matched"; this unit's span is
   chosen from S values seen at (s1′f)'s close. The homes, the scored quantity, are unseen; S is the
   knob's response. The alternative was to stop and write "dose or the excess it makes" in the paper.
2. **Span 4 over 5.** 4 is inside the gate under every model above, 5 is nearer the linear model's aim.
   Under the power model (the one through S(0) = 0) 4 is the aim.
3. **The window's confound grows** (4 against 16). An arm at the smaller factor over a longer window
   would push past 272, where "early" ends ((s1′f)'s design).


## Added after the read: no `tools.design_preflight` report (CodeRabbit on #476)

`CLAUDE.md` asks a design to cite its preflight report's sha256 before it freezes; this one does not.
The tool's populations (nulls, a trained population at an unscored step, a planted control at three
doses) do not map onto a gate on S or a placement rule on ν; the planted calibration tests in
`tests/test_trackC_c8ps1f.py` / `test_trackC_c8ps2h.py` are the only evidence of what the rule can
tell apart, and they are partial (no null population). Retrospective, as #472's (`design-C8ps3.md`).
