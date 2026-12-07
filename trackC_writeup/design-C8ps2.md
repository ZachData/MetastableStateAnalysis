# Track C — design: C8′ (s2), the optimizer's view: gradient statistics, λ_P and curvature at the onsets

**Opened 2026-12-07** on the user's "continue from state for five hours", after (s1) (same session):
ROADMAP §10 45 (s2) with the user's follow-up folded in ("statistics of the gradients … maxima
compared to saddle points or minima … the sign of the gradients"). Claude's pick, the user's to
overrule. Tier 1. Scan `lit-C8s.md` (the gradient and Hessian statistics' ids are titles from
memory, none read; this design uses only their definitions, stated below). Code `c8ps2.py` (rules
in it, tested in `tests/test_trackC_c8ps2.py`). **This design is pushed before any re-run update.**

## What it is for

(r) and (r″) found the state at 256 sharper than at 288 (raw λ 100 against 13) and costlier to
displace; (p″) found the same factor moves the loss ≈ 7× less late. Neither looked at the
*dynamics* inside the window. The edge-of-stability and catapult papers name a signature: along
the sharp directions the run bounces, so successive gradients turn against each other (cosine
< 0), while a run inside its stable region has successive gradients that agree. Adam is close to
sign descent, so the fraction of coordinates whose gradient sign flips is the same signature on
Adam's own scale. This unit logs both, per update, in a re-run of the twin and of the early and
late 1.58 arms, and reads whether the early overshoot bounces where the late one does not.

## The re-runs

`c8ps2.py train`, a fork of `c8pn2_train`'s loop (the third order, A0's 256 with B_K's moments,
bf16 autocast, the same `n_micro`, clip and AdamW); the update is `c4_train.step_once`'s, with
statistics taken from the gradients it already computes (no extra forward or backward pass).

| run | recipe | updates | saves (weights and v) | ≈ GPU-min |
|---|---|---|---|---|
| T (twin) | BK_3's: the peak, flat | 257–320 | 256 (v only), 272, 288, 304, 320; a full state at 288 | 29 |
| E (early) | BKd158_3's: 1.58 × peak over 257–272 | 257–320 | 272, 288, 304, 320 | 29 |
| L (late) | BKLd158_3's: 1.58 × peak over 289–304, **branched from T's full state at 288** | 289–320 | 304, 320 | 15 |

L branches from T rather than re-training 257–288 at the peak (the same recipe; saves 15 min; T is
itself a re-run of BK_3, so L's start differs from BKLd158_3's by one re-run's noise, as every arm's).

**Per update t, logged (all over every parameter, float64 sums):** loss; ‖g_t‖ before the clip, total
and per group (B0 … B5, E as (s1)); **c_g(t) = cos(g_t, g_{t−1})**; c_u(t) = cos(u_t, u_{t−1}), u
the realised update θ_t − θ_{t−1}; **f(t)** = the fraction of coordinates with g_t and g_{t−1} both
nonzero whose signs differ; the simple noise scale B_simple from the two half-batch gradients
(McCandlish et al.'s two-size estimator: b = B/2 and B, |G|²_est = (B|G_B|² − b|G_b|²)/(B − b),
tr Σ_est = (|G_b|² − |G_B|²)/(1/b − 1/B), B_simple = tr Σ_est / |G|²_est, in rows).

**At the saved states (U2's instrument, `c8_sharp`, on U2's fixed batch `2617595f4539`):** raw λ
(top) and λ_P (top of P^{-1/2} H P^{-1/2}, P from the saved v), each with the bottom Ritz value
`power` returns; T at 256, 288; E at 272, 288; L at 304. The critical factor of Adam's threshold,
c* = 38 / (η λ_P), η = 1e-3, beside.

## The read (fixed here)

Windows: early W_E = 258–272 (the pairs inside E's window), late W_L = 290–304.

- **Δ_E = mean c_g over W_E in E − mean c_g over W_E in T**; **Δ_L = mean c_g over W_L in L − the
  same in T**.
- **R_bounce**, in order: a check failed → descriptive; Δ_E < −0.1 and Δ_L ≥ −0.1 → **"the early
  overshoot bounces, the late does not"**; both < −0.1 → **"both bounce"** (|Δ_E| against |Δ_L|
  beside); Δ_L < −0.1 only → **"only the late bounces"**; else **"neither bounces"**.
- **R_flip**, the same on f with +0.05 for "more flips" (sign descent's view): "early flips more,
  late not" / "both" / "late only" / "neither".
- 0.1 and 0.05 are placed, not calibrated; the twin's own update-to-update spread of c_g and f over
  W_E and W_L (sd) is beside, so a reader sees whether 0.1 is many twin sds or few.

**Checks** (a failure makes the read descriptive):
1. **The re-run is the recipe:** T's loss at 257 equals BK_3's to `c8pop_twin.LOSS0_TOL`; T's
   mean |loss − BK_3's| over 257–288 is within 3× BK_3b's (the twin's re-run, (p‴)) over the same
   span; E's against BKd158_3's likewise over 257–288 (bar: the same 3× BK_3b's); lr as each recipe
   at every update (1e-9 relative).
2. **The statistics are the step's:** on a planted pair of updates (a unit test on a tiny model) c_g,
   f, B_simple equal their closed forms; in the run, ‖g_t‖ logged equals `step_once`'s `grad_norm`
   (pre-clip, 1e-5 relative).
3. **λ at 256** equals (r)'s raw λ 100.4 to 1 % (U2's instrument, the same state and batch).

**Beside (described, no label):** c_g, c_u, f, ‖g‖ per group and B_simple per update for all three
runs; the twin's per-update sd; λ, λ_P, both bottom Ritz values and c* at each state; the per-group
gradient share in E's window against (s1)'s localisation.

**Seen before.** U2 on B_K↑'s order: λ_P 2.9e5 at 256 (7.6 × 38/η) and 9.5e4 at 288 (2.5×), so c*
0.13 and 0.40, below the factors read (P-SCH9 failed); (r)'s raw λ at 256 (100.4) and 288 (12.7);
the arms' logged losses and grad norms (BKd158_3's loss 0.85 above the twin's over +1–16, the late
arm's 0.12). Not seen: any cosine, sign-flip or noise-scale statistic of any C8 run.

**Lean:** R_bounce "early bounces, late not" ≈ 45 %, "neither" ≈ 30 % (Adam's momentum averages
over ten updates, so a bounce may show in c_g and not in c_u), "both" ≈ 20 %. R_flip agrees with
R_bounce ≈ 70 %. c* below 1 at 256 and 288 on this order too ≈ 85 % (U2's values).

**Exit and budget:** R_bounce and R_flip read, λ's beside; 1 unit with the close-out. ≈ 75 GPU-min
of training, ≈ 15 of λ.

**Not established by design:** that bouncing *causes* the transient (it is a signature on the same
runs); one order, one factor, one re-run each; a Hessian spectral density (only the extreme Ritz
values of `power`, not stochastic Lanczos quadrature: left for a later unit if the extremes move).

## Worth challenging

1. **c_g as the primary statistic**, not c_u: with β₁ 0.9 successive updates agree even when
   gradients flip, so c_u is beside.
2. **L branched from T's 288**, not re-trained from 256.
3. **Placed thresholds (0.1, 0.05)** without a calibration; the twin's sd is beside instead.
4. **No new trainer guard work:** the harness list's "move the done-path divergence check into
   `core/train_guard`" is not done here; this file imports `c8pn_train.first_bad` and
   `finish_if_done` unchanged, as `c8pn2_train` does.
5. **The bottom Ritz value as the "saddle" reading:** `power`'s bottom value after ≈ 10–15 Lanczos
   steps is a rough lower bound on λ_min, not converged; it is described only. *(Corrected after the read,
   CodeRabbit on #472: the smallest Ritz value is an **upper** bound on λ_min; unconverged, it cannot
   exclude a more negative eigenvalue outside the subspace explored.)*

## Added after the read: no `tools.design_preflight` report (CodeRabbit on #472)

`CLAUDE.md` asks a design to cite its preflight report's sha256 before it freezes; this one does not,
and no planted null or planted effect was run through (s2)'s rule before it was fixed (as (p⁗)'s D6,
#470). The rule's labels are tier 1 descriptions; the checks (builder, known answer, reproduction)
are the only gates. Retrospective, not a calibration: what the rule can reject is not shown.
