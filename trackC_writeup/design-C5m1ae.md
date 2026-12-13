# C5 M1ae — which sublayer writes the energy break's drops? A per-transition split of ΔE_β into attention, MLP and interaction (frozen 2026-12-13, before any code or output)

**Opened 2026-12-13** from C5 M1ad's Parked: the raw energy break is not the parting of identical tokens (neither the dedup of C5 M1d nor the patches of C5 M1y/M1ad remove it), so **what writes it is the open question about the break itself**. Tier 1, description (a one-layer counterfactual split, no patch); nothing registered; not X3g. Scan: none new.
Budget: **1 unit + close-out, one GPU run (≈ 4 GPU-min), no re-runs.** Exit: the statistics below printed, or a known answer refuses.

## Question

Pythia is parallel-residual: at layer l the state moves h_{l−1} → h_l = h_{l−1} + a_l + m_l (a_l the attention output, m_l the MLP output; C5 M1v's identity). The energy break is E_β(t) falling between consecutive states. **At each layer where E_β falls, is the fall written by the attention, by the MLP, or by their interaction?**

## Definition (fixed here)

For transition t = 1…23 (state 24 follows the final LN and is not decomposed: C5 M1v's convention) and a cloud frame (raw = unit-sphere normalised states; centred = `c2_aniso.centred`, each hypothetical cloud on its own mean), with E the cloud's E_β (C5 M1x's moments, C5 M1 moments' `energy`, β ∈ {1, 3.5}, K = 24):

- ΔE = E(h_t) − E(h_{t−1}) (the real transition; a **drop** when the relative fall (E_{t−1} − E_t)/E_{t−1} > REL_TOL = 1e-3, the break's own rule);
- ΔE_a = E(h_{t−1} + a_t) − E(h_{t−1}): the attention alone; ΔE_m = E(h_{t−1} + m_t) − E(h_{t−1}): the MLP alone (each for every token, in the same pass); ΔE_int = ΔE − ΔE_a − ΔE_m.

Shares s_a = ΔE_a/ΔE, s_m = ΔE_m/ΔE, s_int = ΔE_int/ΔE (sum to 1 on each drop).

## Input

`pythia-410m` weight seeds 0, 1, 4 (one pair set), steps **512** (the break) and **1000**; the 7 v1 prompts, float32 states and sublayer outputs (hooks), moments in float64, TF32 off.

## Statistics (per seed, step, frame, β; drops pooled over the 7 prompts; cells with < 10 drops are "not read")

| # | statistic |
|---|---|
| S1 | the medians of s_a, s_m, s_int over the drops, and the **weighted** shares (Σ ΔE_a / Σ ΔE, ...) |
| S2 | where the drops are: the fractions of drops with t ≤ 6, 7 ≤ t ≤ 12, 13 ≤ t ≤ 23 |
| S3 | the sentence: **"attention"** if the median s_a ≥ 0.5, **"MLP"** if the median s_m ≥ 0.5, **"interaction"** if the median s_int ≥ 0.5, else **"split"**; the label on ≥ 2 of 3 weight seeds, else "mixed"; a headline only where raw and centred agree |

The 0.5 is placed, not calibrated. Shares are unbounded where ΔE is small: the median, not the mean, is the statistic, and the weighted share is reported beside it.

## Known answers (refused otherwise)

| # | check | refuses when |
|---|---|---|
| K1 | the real E_β series (states 0…24) from this pass equals C5 M1x's records' (raw and centred, both β), and the drop counts at t ≤ 23 equal | relative difference > 1e-5, or a count differs |
| K2 | h_{t−1} + a_t + m_t reproduces h_t at every transition 1…23 | max difference > 1e-6 · max|h_t| (float32 rounding scale) |
| K3 | the cloud pipeline run on the reconstructed state h_{t−1} + a_t + m_t gives E(h_t) | relative difference > 1e-6 |
| K4 | records populated: every E finite and positive; the three series have 23 entries | any fails |
| K5 | the planted check: on a synthetic series the shares sum to 1 (test) | any fails |

## Lean (before any output, not a reading)

Raw, β 3.5: "MLP" 40 %, "interaction" 25 %, "split" 20 %, "attention" 15 %. Drops sit mostly at t ≥ 7 (the MLP layers where C5 M1v put the pairs' separation, and where C8′ (s1) put the early transient's excess): 60 %.

## What it could change

It names the sublayer family whose output the raw break is; the next patch (a window scan on the *raw* drops) can then be aimed at it; "interaction" would say the break is not additive in the sublayers (a nonlinear effect of the sphere's normalisation).

## Not covered

Which heads or neurons; causality (this is a one-layer counterfactual on the real states, not a patch run forward: an a_t-only state is not what the network computes, and later layers see the real state); other windows or steps; 70m and 160m; the centred cloud's split beyond reporting it.

## Worth challenging

1. ΔE_a and ΔE_m are evaluated at the real h_{t−1}; an energy that is a nonlinear function of the whole cloud need not split additively, and the interaction share measures exactly that.
2. Normalising to the sphere makes ΔE depend on |h| as well as direction.
3. Medians of shares on few drops are noisy (≥ 10 bar, placed).

## No `tools.design_preflight` report

None produced; evidence before the freeze: C5 M1v's capture hooks and identity (K2) and C5 M1x's K1 on the same code path. I did not count the drops at t ≤ 23 per cell for this input before placing the ≥ 10 bar; stated before the freeze.
