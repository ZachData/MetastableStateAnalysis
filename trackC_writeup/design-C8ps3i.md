# Track C — design: C8′ (s3i), a fifth foreign-but-matched Adam state (Blocked 251 (c); (s3h) Parked (ii))

**Opened 2026-12-20 05:07** on the user's in-session pick ("Blocked 251 (b) or (c)"; read as both, (c) after (b): the
user to confirm, `state_log.md` "Decided 2026-12-20 05:07"). **Frozen on that opening, the user to confirm**, before
any update. Tier 1, causal, one order for the arms, one factor; nothing registered. Scan: none new (`lit-C8s.md`).
Budget: **1 unit + close-out: one rebuild and two arms (≈ 1.9 + 1.4 GPU-h, ≈ 10 min records and gate); no re-runs.**
Exit: R_i read and the four-state statement written, or a check refuses.

## The question

Three matched foreign states of A0's age, rebuilt on orders 3, 4, 5, keep S_F 0.97, S_G 2.93, S_H 3.17 of E's 5.00
(0.19, 0.59, 0.63); neither closeness measure tried (carried-direction cosine, √v correlation) orders them, and no
noise floor exists for "the state" (`status-C.md` "C8′ (s3h)", Parked (ii)). **Does a fourth rebuilt state keep most
of E's excess, as G and H do, or a fifth, as F does?** Could change whether "a matched foreign state keeps most of the
overshoot" is the typical case with F the outlier, or the states split.

## Runs ((s3h)'s, state I, order seed 6; code `c8pforeign_train.py` through `c8ps3i_train.py`)

`c8pforeign_train` is not edited (its hash is in (s3h)'s `meta.json`s): `c8ps3i_train.py` adds `"I": 6` to its
``STATES`` at call time (refusing a clash) and runs its ``main`` with ``--state I``; its own sha256 is written beside
each run (`wrapper.json`). Order seed 6 is new (A0 identity, BKR 1, BK_3 2, F 3, G 4, H 5). Each run's `meta.json` keeps
the trainer's own `"design"` field (`design-C8ps3h.md`); `wrapper.json` names this file.

| run | weights at start | Adam's state at start | rate | updates | ≈ GPU-min |
|---|---|---|---|---|---|
| **I256** (the rebuild) | Pythia-70m step 0 | fresh | A0's `lr_pythia(s − 1)` | 0 → 256, iterations 0–255 permuted by seed 6 | 115 |
| **XI_3** | A0's 256 | I256's at 256 | 1.58 at 257–272, then 1 | 256 → 352, order 3 | 43 |
| **XI0_3** | A0's 256 | I256's at 256 | 1 | 256 → 352, order 3 | 43 |

**Gate before any arm** ((s3h)'s, unchanged): Σ√v ratio in [0.85, 1.15]; MLP and attention median √v ratios in
[0.8, 1.25]; step 256; finite; loss over 245–256 within 0.15 of A0's; write-once; the state's digest bound into the
gate and both arms. If it refuses, no arm runs and the unit closes at "the fourth rebuild is not a matched state".

## The read (fixed here, before any update)

**(i) R_i**, (s3g)'s rule and bars on S_I = mean over items of S(XI − XI0) (records by (n2)'s producer, `c8ps1`'s count
at τ 9.61e-05 over 288, 304, 320, 352; 5000 bootstrap draws over items, seed 0): "keeps" ≥ 2.50, "damps" ≤ 0.50,
"graded" otherwise; "robust" if both CI ends give it. (`c8ps3h.r_h`, unchanged.)

**(ii) The four-state statement** (fixed now; F "graded", G "keeps", H "keeps" are the frozen labels already read):
over the four rebuilt states, **"most keep"** if ≥ 3 of 4 read "keeps" (so: R_i "keeps"); **"split"** if 2 (R_i
"graded" or "damps"). F's position is stated beside: S_F's distance below the others' smallest S, against the spread
of G, H and I.

**Before either arm trains** (`predict`, write-once, as (s3h)): c_I (the carried-direction cosine, (s3h)'s `c_of`) and
the √v correlation of I256's state against A0's own, per group and mean, are written to `predict.json` — **as
description; no rank rule** ((s3h)'s cosine rule broke on four points, and the √v correlations of F, G, H lie within
0.02 of each other, so a √v rank rule would be all ties).

Beside (description): S_I − S_G and S_I − S_H paired over items; S(XI0 − BK_3); per-state counts; window loss and
pre-clip ‖g‖ against XF's, XG's, XH's and E's; the five states' (A, F, G, H, I) S against both closeness measures,
with Spearman's ρ over the four rebuilt states.

**Calibration (as (s3h)):** the reader reproduces (p)'s pinned S (5.00) and (p″)'s (0.086), else refuses.

**Lean** (before any update): R_i "keeps" 50 %, "graded" 40 %, "damps" 10 %; so "most keep" 50 %, "split" 50 %.

## Not established, by design

Four rebuilt states of one recipe and age, one order each: a count of four, not a distribution; m and v together;
one order and one factor for the arms; run noise on these arms unmeasured beyond (s3t)'s one re-run gap (0.094); what
orders S, if anything measured on the state.

**Preflight** (`design_preflight`, argued; no `tools.design_preflight` report): the instrument is (s3h)'s (trainer, gate,
reader, calibration) with its outputs known (S_H reproduced by its own records); the new parts are the state's row
added at call time (tests: the row, the clash refusal, the wrapper digest) and the four-state statement (pure tests).

## Worth challenging

1. **A fifth state rather than a re-run of one** (the Parked item offered both): a re-run (≈ 1.4 GPU-h) would bound
   run noise on one state; a fifth state says whether F is the outlier. The user's pick named the state.
2. **The four-state statement is a deterministic function of R_i** given F, G, H's labels: it adds wording, not a test.
3. **No rank rule**: dropping it after one broke is a choice made after seeing four points; the closeness measures are
   still written before the arms, so a reader can check them.
