# C5 M1ag (X3t) — an edit-matched placebo for C5 M1y's step-4000 attention windows (frozen 2026-12-20, before any code or output)

**Opened 2026-12-20 05:07** on the user's in-session pick "X3t" (`docs/state_log.md` "Decided 2026-12-20 05:07"),
which lifts C5's written stop for this unit only. **Frozen on that opening, the user to confirm.** Tier 1, a control
on M1y's step-4000 attention rows (C5 M1aa's Parked); nothing registered; not X3g. Scan: none new. Budget: **1 unit +
close-out, one GPU run (≈ 4 GPU-min), no re-runs.** Exit: the readings below, or a known answer refuses.

## Question

At step 4000 M1y's attention patches (A [3, 6), A [0, 6)) remove 0.47–0.55 and 0.69–0.73 of the same-id pairs'
parting; C5 M1z/M1aa's placebo (unrelated tokens patched the same way) moves the pairs by 0.10–0.14 and 0.15–0.21, but
it patches ≈ 0.5 as many tokens (ρ) with a per-token edit 1.25–1.44× the real one, so neither count nor edit is
matched and the rows stay "not separable from collateral disruption". **With a placebo whose summed edit equals the
real patch's at every hooked layer, how much of the real R does unrelated-token disruption give?**

## Input

M1aa's: `pythia-410m` weight seeds 0, 1, 4 (one pair set: C5 M1u's same-id pairs), step **4000**, the 7 v1 prompts,
float32, TF32 off, frames raw and centred (on the baseline's mean, as M1y), state 24. Windows **A [3, 6)** and
**A [0, 6)**. **Eight draws** of placebo groups, M1aa's random-order rule with M1aa's seeds (`[seed·100003 + step,
pidx, d]`), so the groups are M1aa's own.

## Variants (fixed now)

For a placebo member m with group first f, at a hooked layer l, on that run's own unpatched output o:
o′_m = o_m + s_l (o_f − o_m). The edit size of a run at layer l is the sum over its patched members of
‖o′_m − o_m‖ / ‖o_m‖ (M1aa's E is its mean).

| variant | s_l | role |
|---|---|---|
| **real** | 1 on the real groups | M1y's patch; its per-layer summed edit Σ_real(l) is recorded in the same prompt's pass |
| **plc1** | 1 | M1aa's placebo, re-run (known answer K8) |
| **plcT** (primary) | Σ_real(l) / Σ_plc(l), so the placebo's summed edit at layer l equals the real patch's | edit-and-count matched in total |
| plcE (beside) | mean_real(l) / mean_plc(l), so the per-token edit matches (M1aa's E) | edit matched per token, count not |

s_l is computed inside the hook from that run's output at l (earlier layers of the run are already patched), and
Σ_real(l) is the real run's at the same layer; s_l > 1 extrapolates past the first member's output and is recorded.

## Statistic and reading (fixed now)

R = (median cos_variant − median cos_base) / (1 − median cos_base) at state 24, pairs pooled over the 7 prompts, per
seed and frame (M1aa's `cell`). **Per (seed, frame, draw), on plcT:** "local" if |R_plcT| < 0.25 · R_real; **"not
local"** if |R_plcT| ≥ 0.5 · R_real; else "in between". **Per window:** the label if all 48 (3 seeds × 2 frames × 8
draws) agree, else **"draw-dependent"** with the three counts. Beside: plcE's labels on the same rule, s_l's median
and range, R_plcT / R_real and R_plcE / R_real per seed.

## Known answers (refused otherwise)

| # | check | refuses when |
|---|---|---|
| K1 | the baseline's raw cosines at states 1–24 equal C5 M1u's | > 1e-5 |
| K2 | the identity patch reproduces every hidden state | any difference |
| K3 | the real patch reproduces C5 M1y's pooled medians at state 24 | > 1e-6 |
| K4 | groups disjoint from the real groups, distinct ids within each; pooled ρ ≥ 0.45 | any fails |
| K5 | plcT's realised summed edit equals Σ_real(l) at every hooked layer; plcE's realised mean equals mean_real(l) | relative > 1e-4 |
| K6 | the draws give ≥ 2 distinct plcT cosine arrays per prompt | fewer |
| K7 | records populated (finite, \|cos\| ≤ 1 + 1e-5, edits > 0) | any fails |
| K8 | plc1's cosines equal M1aa's records for the same draw | > 1e-6 |

## Lean (before any output, not a reading)

A [3, 6): "not local" 35 %, "draw-dependent" 45 %, "local" 20 %. A [0, 6) alike. (plcT scales M1aa's placebo up by
≈ 1/(ρ · 1.3) ≈ 1.5; if R grew linearly, R_plcT / R_real would be ≈ 0.3–0.45, near the 0.25 and 0.5 bars.)

## What it could change

"Not local" with matched total edit would say M1y's step-4000 attention rows are mostly generic disruption of that
size (the chain's step-4000 attention claim is withdrawn); "local" would restore them as the same-id tokens' own
difference. Steps 512 and 1000 are not re-asked (M1z/M1aa: local).

## Not covered

Matching per layer *and* per token at once (impossible with fewer placebo tokens); placebos matched on position,
frequency or gap; the residual-stream size of the edits; step 1000; the MLP windows.

## Worth challenging

1. **Matched in total, not in count.** The pool of positions with a once-occurring id is ≈ half the real members, so
   count cannot be matched; matching the summed edit puts ≈ 1.5× the per-token edit on half the tokens, which a
   nonlinear response would read differently from the same total spread over twice as many tokens.
2. **s_l from the run's own output** (adaptive) rather than a fixed s from M1aa's E: keeps K5 exact at every layer but
   makes s depend on earlier layers' patched outputs.
3. **The 0.25 / 0.5 bars** are M1aa's LOCAL_REL and M1ad's PLC_HIGH, placed, not calibrated.

## No `tools.design_preflight` report

None produced; evidence before the freeze: M1aa's pipeline and records at the same input (K1–K4, K6–K8 are its
checks or reproduce it); M1aa's E ratio (1.25–1.44) and ρ (0.49–0.53) give the expected s ≈ 1.4–1.6, stated in the lean.

## Code and records

`trackC_writeup/c5_m1ag.py` (`run`, `read`); records `data/trackC/c5m1ag/2026-12-20/`. Re-run: `python -m
trackC_writeup.c5_m1ag run --out <dir> --seeds 0` (seed-0 cache) and `--seeds 1 4` (HDD cache), then `read --out <dir>`.
