# C5 M1u — how identical tokens part: the same-id pairs' cosine across depth, pythia-410m (frozen 2026-12-13, before any output)

**Opened 2026-12-13** on the user's "continue from state for at least 6hrs", from `/challenge-pr` round 3 on #482 (finding 2: C5 M1l localises the centred drop in same-id pairs; "parting" is not measured, and M1n's
null has no duplicates) and C5 M1l/M1d's "Not established: why identical tokens part". This unit **measures the parting directly, with no null**. Tier 1, description; nothing registered. Scan: none new.
Budget: **1 unit + close-out, one GPU run (≈ 15 GPU-min), no re-runs.** Exit: the statistics below printed, or a known answer refuses.

## The question

Identical tokens (same id, i ≠ j, neither at position 0) start at cosine exactly 1 at state 0 (embeddings; Pythia's positions are rotary, so the state-0 rows are equal). **How does their cosine fall with depth, and what does the fall depend on?**
Three descriptive readings: **U1** the curve; **U2** its dependence on the pair's position gap; **U3** its dependence on how often the token occurs in the prompt.

## Input

`pythia-410m` seeds 0, 1, 4, steps **128, 512, 1000, 4000, 143000**, the 7 v1 prompts, float32, TF32 off, 25 states, frames raw and centred (`c2_aniso.centred`, over all rows). For each prompt the set P of same-id pairs {i < j, ids equal, i ≥ 1}; the cosine
G_ij^t of every pair at every state, in both frames, with the gap j − i and the id's count c in the prompt.

## The statistics (fixed here; per seed, step, frame; pairs pooled over the 7 prompts)

| # | statistic |
|---|---|
| U1 | the median of G^t over P at each state t = 0…24 (curve); the **parting state** = the first t with median G^t < 0.5 (none → "does not part"); the **final** median G^24 |
| U2 | Spearman ρ between the pair's G^24 and log gap, over P; and the median G^24 in gap terciles (cut at the pooled 1/3, 2/3 quantiles) |
| U3 | Spearman ρ between the pair's G^24 and log c (the token's count in its prompt); and the median G^24 for c = 2 and c ≥ 5 |
| U4 | beside: the *fraction* of the cloud's centred k ≥ 3 drop's same-id share (C5 M1l) explained by pairs with G^24 < 0.5 is not asked; U1–U3 only |

Sign convention for reading: ρ < −0.2 "farther / more frequent pairs part more", ρ > +0.2 "… part less", else "no clear dependence"; a sentence per (step, frame, statistic) is the label on ≥ 2 of 3 seeds, else "mixed". The 0.5 and 0.2 are placed, not calibrated.

## Known answers (refused otherwise)

| # | check | refuses when |
|---|---|---|
| K1 | raw G^0 of every pair in P equals 1 (identical embeddings); the number of pairs per prompt equals Σ_ids C(c, 2) minus pairs that involve position 0 | any pair < 1 − 1e-5 at state 0 in the raw frame, or a count differs |
| K2 | the pairs' contribution to the k ≥ 3 part, Σ_{(i,j) ∈ P, both orders} [h(G^t) − h(G^{t−1})] / n², divided by the transition's total ΔT_{≥3}, equals C5 M1l's recorded `same` share for the centred and raw frames (the record `data/trackC/c5m1l/2026-12-13`, steps 512 and 1000) | relative difference > 1e-6 at any (seed, step, prompt, transition) with a non-thin record |
| K3 | records populated: 25 states, finite, G in [−1 − 1e-6, 1 + 1e-6] | any fails |

## Lean (before any output, not a reading)

U1 raw: "does not part" 55 % (raw clouds are anisotropic; a pair can lose 0.3 and stay above 0.5); centred: parts by state 12–20 at 410m 65 %. U2: ρ < −0.2 (far pairs part more) in 60 % of cells, "no clear dependence" 35 %.
U3: ρ < −0.2 40 %, "no clear dependence" 40 %, ρ > +0.2 20 %.

## Not covered

Why (attention, MLP or position: no component is read); other models, prompts (seven, chosen by hand), β; a non-identical control pair class (layer-0 near-duplicates are too few to match); whether the parting is more than a generic dynamics would give (X3g).

## Worth challenging

1. No control: "parts" is a fall of the cosine from exactly 1, which any dynamics that mixes context in produces; U2/U3 say what it depends on, not whether it is beyond a baseline.
2. The 0.5 and 0.2 are placed; the terciles are over a pooled, prompt-dependent set.
3. Counts are per prompt; the 7 prompts' token repeats are dominated by function words (the same ids across seeds), so the three seeds are one set of pairs, not three samples.
4. Centring is over all rows of the prompt; the fall in the centred frame includes the effect of the mean moving.

## No `tools.design_preflight` report

None produced; the evidence before the freeze is K1–K3 on the same code path as C5 M1l's. Stated here before the freeze, not after.

## Revision note (2026-12-13, after the first read refused; no U1–U3 output had been read)

K2 as frozen (relative difference of the same-id share > 1e-6) **refused** the record. Diagnosis from the records (not from U1–U3): in the centred frame the pair part agrees with C5 M1l to 1.4e-12 relative (float64);
in the raw frame the cosines are float32 sums here and a float32 matmul there, and the share is an ill-conditioned ratio (a transition with ΔT_{≥3} = 3.9e-4 and a pair part of −1.0e-2 has share −26). A first restatement
(1e-5 of the pair part for raw) was also refused (worst 3.0e-4, in a transition where the pair part nearly cancels). **Final K2:** centred: |Σ_P − same·total| / |Σ_P| ≤ 1e-9; raw: |Σ_P − same·total| ≤ **1 × the float32 rounding scale**
2 · 6e-8 · 2 Σ_P (|h′(G^t)| + |h′(G^{t−1})|) / n² (h′ = (e^{βg} − 1 − βg)/2), which is where a float32 cosine's rounding, weighted by h′ and summed, sits. The scale comes from the arithmetic, not from the observed differences
(which reach 0.46 of it). Nothing else changed; the records are those the refused reads saw.
