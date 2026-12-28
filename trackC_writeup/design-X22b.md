# X22 stage B: why the step-0 falls are gone by step 8, and whether seeds move to one place

**Frozen 2026-12-28, before any output of either unit.** Tier 1; nothing registered. Thread, budget and scan:
`design-X22a.md`, `lit-X22.md`. Plan: `docs/PLAN_INIT_TRANSPORT.md` X4, X5, X8.

## Unit B1 · X4 and X5: the first updates

**What is known (seen, `trackA_force/status-A.md` A5).** E₁ falls, counted over the 7 v1 prompts at steps 0 / 4 / 8:
seed 3: 6 / 8 / 0; seed 8: 5 / 5 / 0; seed 9: 1 / 4 / 0. Steps 1–8 are seven updates. **Unseen:** which layers fall,
by how much, and every number below. Seed 0 has no fall at any of these steps, so the plan's "all seeds" cannot be
tested on it.

**Inputs.** `pythia-410m-seed{3,8,9}` at steps 0, 4, 8 (steps 4 and 8 fetched 12-28 to
`Mets_hdd_storage/x22_hub`); the 7 v1 prompts; the forward of `x22_step0.states`. V = falls of E₁ by more than 10⁻³;
S = the summed relative size of all falls; V at 10⁻⁵ beside.

**Known answers (each refuses).** K1: at steps 0, 4, 8 every state's E₁ is within 1e-4 of A5's record (its own
tolerance) and V equals A5's. K2: W₀ + A + B (below) gives step 8's E₁ within 1e-5.

### X4: is it the vector every position shares?

The first updates write one vector into every position (`MATH_TRAINING_SYMMETRY.md` §9.3: the writers' biases, and
rank-one weight parts along the same column). A shared vector raises all cosines and shrinks their spread
(plan §2), which would shrink every relative fall below the count's tolerance. û = the unit vector of the sum of all
24 layers' attention-out and MLP-out biases at step 8.

| variant of step 8's states (all 25) | what |
|---|---|
| projected | every token's component along û removed |
| control | from token i, a vector of the **same length** as that component subtracted, along a fixed random unit vector of its own (not shared, ⊥ û) |

| word (per seed) | rule |
|---|---|
| no reading | the control's V ≥ ⌈V₄/2⌉ |
| **hidden by the shared vector** | projected V ≥ ⌈V₄/2⌉ |
| **not hidden** | projected V ≤ 1 |
| partly | otherwise |

**Planted effect (refuses):** step 4's states plus a shared a·û, a = each token's own norm, must have V < V₄, and
projecting û out again must return V ≥ V₄ − 1. **Planted null:** the control above; step 4 projected is printed
beside. Planted null fails if removing a vector of that length, shared or not, creates falls by itself.

### X5: which part of the first updates removes them?

ΔW = W₈ − W₀, per tensor. **A** = the top singular component of every matrix's ΔW, plus every bias change
(LayerNorm biases included). **B** = the rest of every matrix's ΔW, plus LayerNorm's weight changes. **R** = for each
matrix a random rank-one of the same singular value, for each bias a random vector of the same length (the size
control). Read W₀ + A, W₀ + B, W₀ + R. "Removes" means V ≤ ⌊V₀/4⌋.

| word (per seed) | rule |
|---|---|
| no attribution | W₀ + R removes |
| **the rank-one and bias part** | W₀ + A removes, W₀ + B does not |
| **the rest** | B removes, A does not |
| either alone | both remove |
| only both | neither removes |

**Overall (X4 and X5):** the word seeds 3 and 8 share, else "mixed". Seed 9 has V₀ = 1: printed, not counted.

**Lean (placed before any output).** X4 "not hidden" 0.75, "hidden" 0.1. X5 "the rank-one and bias part" 0.55,
"either alone" 0.15, "no attribution" 0.1.

**Cannot say.** How training would go without a part (a measurement on fixed weights, not an intervention on
training); anything about steps 128 and later.

## Preflight

`tools.design_preflight` omitted, argued: no instrument over checkpoint series; the planted effect and size controls
are above.
