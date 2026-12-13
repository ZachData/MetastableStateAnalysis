# C5 M1ad — does making identical tokens equal remove the energy break's drops? M1y's patch, read on E_β (frozen 2026-12-13, before any code or output)

**Opened 2026-12-13** from C5 M1ac's Parked: the parting of identical tokens arrives in the interval where the energy break is dated (512), and C5 M1l/M1r localise the centred drop in same-id pairs; none of it is causal on the *energy*. Tier 1, causal; nothing registered; **not X3g** (Blocked 237). Scan: none new.
Budget: **1 unit + close-out, one GPU run (≈ 5 GPU-min), no re-runs.** Exit: the statistics below printed, or a known answer refuses.

## Question

The energy break is that E_β, computed on the cloud of each layer's state (t = 0…24), **falls** from one layer to the next (relative fall > 1e-3: a "drop") at step 512 and not at 256 (C5 M1x, all ten seeds, β 3.5 and 5). **If the same-id tokens' attention (or MLP) outputs are made equal to the first member's — C5 M1y's causal patch, which removes 0.85–0.90 of the pairs' parting at 512 — do the drops along depth go away, and does a placebo patch (C5 M1z's) remove them too?**

## Input

`pythia-410m` weight seeds 0, 1, 4 (one pair set), steps **512** (the break) and **1000** (a contrast); the 7 v1 prompts; float32, TF32 off; frames **raw** and **centred** (`c2_aniso.centred`, on the cloud's own mean at every state: the energy is a property of the cloud, not of C5 M1y's baseline-mean pairs statistic); β ∈ {1, 3.5}.
Variants per prompt: the **baseline**; the **real patch** (C5 M1y's first-member copy) in windows **A [0, 6)** and **M [6, 24)**; **three placebo draws** (C5 M1aa's random-order draw, draw indices 0–2) of the same two windows. Code reused from C5 M1y/M1z/M1aa; the moments by C5 M1x's `cloud_moments`, the drops by C5 M1 moments' `drop_split`.

## Statistics (fixed here; per seed, step, frame, β; prompts pooled)

| # | statistic |
|---|---|
| E1 | n_drops: the number of drops (relative fall of E_β between consecutive states > 1e-3) pooled over the 7 prompts, for the baseline and each variant |
| E2 | S = Σ over the pooled drops of their relative falls (E_{t−1} − E_t) / E_{t−1} |
| E3 | removal Rm = 1 − S_variant / S_baseline (1 = all the falling gone; negative = more); read only where the baseline has ≥ 10 drops (M1x's THIN) |

**Reading (placed, not calibrated), per window, step, frame, β, on ≥ 2 of 3 weight seeds:** with Rm_real the real patch's and Rm_placebo the median of the three draws': **"removes the drops"** if Rm_real ≥ 0.5 and Rm_placebo ≤ 0.25 · Rm_real; **"collateral"** if Rm_placebo ≥ 0.5 · Rm_real (Rm_real ≥ 0.25); **"does not remove them"** if Rm_real < 0.25; else **"not separable"**. A headline is stated only where raw and centred agree; the placebo patches ≈ 0.5 as many tokens as the real one (C5 M1z's ρ), as C5 M1z/M1aa disclosed, so "removes" is the claim that survives that handicap.

## Known answers (refused otherwise)

| # | check | refuses when |
|---|---|---|
| K1 | the baseline's moments (raw and centred, every state, k = 1…24) equal C5 M1x's records (steps 512 and 1000) | relative difference > 1e-5 |
| K2 | the identity patch reproduces every hidden state | any difference |
| K3 | the patched members' outputs equal the first member's, at every hooked layer, for the real and the placebo variants | any > 0 |
| K4 | placebo groups disjoint from the real groups with distinct ids; ρ pooled ≥ 0.45 | any fails |
| K5 | records populated (25 states × 24 moments, finite, moments in [−1, 1], even moments ≥ −1e-12) | any fails |
| K6 | the baseline has ≥ 10 drops in at least one cell per frame (else the unit would read nothing) | none |

## Lean (before any output, not a reading)

A [0, 6) at 512: "removes the drops" 30 %, "not separable" 30 %, "collateral" 25 %, "does not remove them" 15 %. M [6, 24): "removes" 25 %, "not separable" 30 %, "collateral" 30 %, "does not" 15 %. (A patch that forces every repeated token's attention equal changes the whole cloud, not only the pairs; I expect the placebo to move E too.)

## What it could change

If the patch removes the drops and the placebo does not, the energy break at 512 is, causally, the same-id tokens' parting (C5 M1l/M1r's localisation becomes a mechanism claim, and the paper's break statement can name it). If the placebo does as much, the patches disturb the cloud's energy generally and the question is not answered by this tool.

## Not covered

Other windows; other steps; 70m and 160m; patches that change the first member; the ln1 frame; whether the break is *only* the same-id tokens (a residual after the patch is reported, not explained); other β.

## Worth challenging

1. A patched cloud's E trajectory differs for reasons other than the drops (the pairs become exact duplicates inside the window), so n_drops can move for arithmetic reasons; the placebo is the only guard and it patches half as many tokens with larger per-token edits (C5 M1aa).
2. The centred frame here is each cloud's own mean; M1y's was the baseline's.
3. The bars (0.5, 0.25, ≥ 10 drops) are placed; three draws are few.

## No `tools.design_preflight` report

None produced; evidence before the freeze: the reused code paths' known answers (C5 M1x K1, C5 M1y K2/K4, C5 M1z/M1aa K4/K5); I did not count the baseline's drops per cell for this input before placing K6 and the ≥ 10 bar (C5 M1x's cells are thin on some frames); stated before the freeze.

## Clarification 1 (2026-12-13 09:57, before any code ran)

K1's "relative difference of the moments" is made precise: **the baseline's E_β (β = 1 and 3.5, every state, both frames) against C5 M1x's records' E_β, relative, ≤ 1e-5** (the moments of high k are tiny, so a per-moment ratio is ill-conditioned: `LESSONS.md` lesson 4), **and the drop counts equal**. A change of wording, written before the first run.
