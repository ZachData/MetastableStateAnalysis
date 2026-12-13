# C5 M1s — the C5 chain on smaller rungs: pythia-160m and pythia-70m (frozen 2026-12-13, before any output)

**Opened 2026-12-13** on the user's "continue from state for at least 6hrs" as a new unit from the C5 chain's own "Not established" (every reading is on `pythia-410m`; `CLAUDE.md`:
"410m and 70m are exploration rungs; a confirmatory claim names its rung"). Tier 1, description; nothing registered. Scan: none new. Budget: **1 unit + close-out, one GPU run
(≈ 20 GPU-min), no re-runs.** Exit: the rules below read, or a known answer refuses.

## The question

On `pythia-410m`: (i) the raw energy break (C5 M1d's V-date, 512 or 256) survives a cloud with one token per id; the centred count's date does not; (ii) the centred cloud's Gaussian-matched excess
(C5 M1n) is gone when the same-id pairs are masked out of the moments (C5 M1r). **Do the two readings hold on the two smaller rungs the project also uses?**

## Input

`pythia-160m` (seed 0; 12 layers, d = 768, 13 states) and `pythia-70m` (seeds 0–9: `pythia-70m` and `pythia-70m-seed1…9`; 6 layers, d = 512, 7 states), the 18 grid steps
(0, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 2000, 4000, 8000, 16000, 32000, 54000, 143000), the 7 v1 prompts, one float32 pass per (model, seed, step), TF32 off, as C5 M1d.
Frames raw and centred (over the kept rows), β 1 and 3.5 for the counts.

## The reads (family fixed here)

| # | statistic |
|---|---|
| S1 | **Dates by arm** (C5 M1d's): V_β(step) summed over the 7 prompts per (model, seed, frame, β); `a3.d4a` date for **full**, **dedup** (first occurrence of each id) and **sub** (3 random subsets of the dedup size, mean V); the survival rule **unchanged** (over 10 seeds on 70m: "not read" if no plateau on ≥ 5; "survives" if the dedup date equals the full date on ≥ 8; "moves" if it differs on ≥ 8; else "mixed"); the sub arm the size control. On 160m (one seed) the full, dedup and sub dates are listed, no sentence. |
| S2 | **The excess with and without same-id pairs** (C5 M1r's pipeline): on 70m seeds 0, 1, 4 and 160m seed 0, the steps **S_q = {256, 512, 1000, 2000}**, centred and raw, β 3.5: C5 M1n's E_D (null with common random numbers, 6 draws, surrogate) for the **full** cloud and for the cloud with the **same-id pairs masked** (moments, null and surrogate masked alike). **A cell pools the 7 prompts' drops at all four steps** (placed: with 6 transitions per prompt on 70m a single step has too few drops; M1n read one step per cell). Thin below 10 drops. |
| S3 | **Reading of S2** per (model, frame, seed) by M1n's bars for E_D (≥ 0.20 "beyond second order"; \|E_D\| < 0.10 "second order"; ≤ −0.10 "below the null"; else "graded"), and **M1r's rule for the masked cell**: if the full cell is "beyond second order": masked E_D < 0.10 → "same-id pairs are all of it", else "a residual in other pairs"; if the full cell is not beyond second order: "no excess to remove". The sentence per (model, frame) is the label shared by ≥ 2 of the read seeds (70m: 3 seeds; 160m: the one seed's label, no sentence), else "mixed". |

## Known answers (refused otherwise)

| # | check | refuses when |
|---|---|---|
| K1 | the raw full cloud's E_1 from the moments equals `core.metrics.interaction_energies_batched` on the same Gram, at every record and state | relative difference > 1e-9 |
| K2 | the arm builders: dedup rows have distinct ids, start at position 0, sub arms have the dedup size; the mask counts Σ c(c−1) pairs | any fails |
| K3 | **planted** (the same series C5 M1d and C5 M1r use): dedup loses a parting-pairs series' drops and sub keeps them; masked E_D < 0.10 and unmasked ≥ 0.20; empty-mask calibration reproduces M1n's (gauss \|E_D\| < 0.10, clusters ≥ 0.20) | any wrong |
| K4 | records populated, finite, shapes (layers + 1, 24) | any fails |

## Lean (written before any output, not a reading)

S1: 70m raw: "survives" 55 %, "moves" 25 %, "mixed" 15 %, "not read" 5 % (a smaller model's break comes earlier and is shallower); 70m centred β 1: "not read" or "moves" 70 %, "survives" 20 %.
S3: 70m centred: "same-id pairs are all of it" 55 %, "a residual in other pairs" 25 %, "no excess to remove" 15 %, "mixed" 5 %. 160m: as 70m. If either rung disagrees with 410m the 410m chain is a statement about 410m.

## Not covered

Other seeds of 160m, other β, other steps for S2, a model other than Pythia, the first-token and tight-pair classes (C5 M1l's split is not re-run; M1r's masked excess is the check that matters), which tokens repeat.

## Worth challenging

1. **Pooling four steps into one S2 cell** differs from M1n's one-step cell: it mixes the break with later steps; the rule's bars were placed on one-step cells.
2. **7 states (70m) is a short series**: a drop is a layer-to-layer fall; fewer layers means each prompt contributes at most 6 transitions, and the energy-violation counts are small integers (V ≤ 42 per step). The date rule (half the 1000–4000 median) can read "no change" on counts that stay near 0.
3. **160m has one seed** so no survival sentence, and its S3 reading is one seed's.
4. **Same bars, different models**: 0.10 / 0.20 / 8 of 10 are 410m's placed bars.

## No `tools.design_preflight` report

The unit is a description with the rules above applied to stored readings; it scores no cell against a registered threshold and its pre-freeze evidence is K1–K4 (the planted checks are the same ones C5 M1d and C5 M1r used before their runs). A tool report has not been produced; stated here before the freeze, not after.
