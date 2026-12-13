# C5 M1t — where the k ≥ 3 drop lives on pythia-70m and pythia-160m: C5 M1l's split, raw and centred (frozen 2026-12-13, before any output)

**Opened 2026-12-13** on the user's "continue from state for at least 6hrs", as the discovery C5 M1s parked ("C5 M1l's pair split on 70m raw", cost ≈ 5 GPU-min), **followed here; said so to the user**.
Tier 1, description; nothing registered. Scan: none new. Budget: **1 unit + close-out, one GPU run (≈ 6 GPU-min), no re-runs.** Exit: the rule below read, or a known answer refuses.

## The question

C5 M1s found that on `pythia-70m` the **raw** cloud already has a beyond-second-order excess (E_D 0.28–0.72 on seeds 0, 1, 4) that masking same-id pairs takes *below* the null, while on 410m and 160m the raw cloud has ≈ 0.
**On which pairs does the k ≥ 3 drop of the 70m raw cloud sit (the first token, repeated tokens, a few tokens, tight pairs), and does the centred 70m / 160m cloud read as 410m's "repeated tokens"?**

## The rule (C5 M1l's, unchanged)

The exact decomposition ΔT_{≥3} = Σ_ij c_ij, c_ij = (h(G′_ij) − h(G_ij)) / n², its pair classes first / same / tight (|G| ≥ 0.5) / rest, the Gaussian-matched null of C5 M1n at the same transitions
(common random numbers, 3 draws, averaged), and the label by first match: "the first token" (excess `first` ≥ 0.25), "repeated tokens" (excess `same` ≥ 0.25), "a few tokens" (cloud top5 ≥ 0.5 and neff/n < 0.10 while the null's ≥ 0.10),
"tight pairs" (excess `tight` ≥ 0.25), else "no concentration beyond the null". Excesses are cloud − null paired by drop, medians over the cell's drops. Code: `c5_m1l.pair_stats`, `label`, `paired_excess`, `medians`, imported, not copied.

**Changes from M1l, all stated:** (i) the models, (ii) a cell is a (model, seed, frame) **pooled over steps 256, 512, 1000, 2000** and the 7 prompts (70m has 6 transitions per prompt, so M1l's one-step cell would be thin; M1s pooled the same steps),
(iii) thin below 10 paired drops, (iv) a seed set of 0, 1, 4 on 70m and seed 0 on 160m (no sentence on 160m), (v) the sentence is the label shared by ≥ 2 of the 3 read seeds, else "mixed", and **"not read" if all three are** (the `c5_m1s.sentence_of` rule).

## Input

`pythia-70m` seeds 0, 1, 4 (`EleutherAI/pythia-70m`, `-seed1`, `-seed4`) and `pythia-160m` seed 0, steps 256, 512, 1000, 2000, the 7 v1 prompts, float32, TF32 off, raw and centred frames, β 3.5.

## Known answers (refused otherwise)

| # | check | refuses when |
|---|---|---|
| K1 | Σ_ij c_ij equals ΔE − Δt₁ − Δt₂ from the moments, per transition | relative difference > 1e-6 |
| K2 | the four class shares sum to 1 | difference > 1e-9 |
| K3 | M1l's planted checks (token jump → "a few tokens"; equal-id merging group → "repeated tokens"; distinct-id → "tight pairs"; anisotropic Gaussian → "no concentration beyond the null") | any wrong |
| K4 | the records' moments equal C5 M1s's full-arm moments at every (model, seed, step, prompt) | relative difference > 1e-9 |
| K5 | records populated: 7 (70m) or 13 (160m) states, finite | any fails |

## Lean (before any output, not a reading)

70m raw: "repeated tokens" 40 %, "the first token" 25 %, "tight pairs" 10 %, "a few tokens" 5 %, "no concentration beyond the null" 15 %, "not read" 5 %. 70m centred and 160m centred: "repeated tokens" 75 %.

## Not covered

Other seeds, steps, β, models; why the 70m raw excess exists; the 160m raw frame's (≈ 0 excess, so not asked here but listed). Prompts are the 7 chosen by hand.

## Worth challenging

1. The pooled four-step cell mixes steps with different drops' causes; M1l read steps separately.
2. 70m's few transitions per prompt: a drop is a layer-to-layer fall over 6 transitions; "median over drops" of a handful of drops.
3. 160m has one seed: its label is one seed's, no sentence.
4. M1l's bars (0.25, 0.5, 0.10) were placed on 410m.

## No `tools.design_preflight` report

None produced; the evidence before the freeze is K3 (M1l's planted checks, as run before M1l's own data) and K4. Stated here before the freeze, not after.
