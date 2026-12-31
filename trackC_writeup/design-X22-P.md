# X22-P: stage C on Pythia-70m: is a repulsive start moved further, or undone, at Pythia's recipe? (proposed)

**Status: proposed 2026-12-31, not frozen. Nothing has run.** The user's pick (12-31 05:14, "X22-P design
(writing)": a draft with its scan and preflight; no GPU, not frozen). Opening it, its budget, the horizon and the
arms are the user's (`docs/EXTENDED_STATE.md` §3 X22-P). Scan: `lit-X22-P.md`. Code: none yet; it would import
`c4_train.py` (not editable until the 160m chain ends) and `x22_stagec`'s edits and invariants, unchanged.

## Why

The toy read "against H-T" at α = 8 (12-30) and is being read at α = 1 with a sign-keeping arm (`design-X22-stageC1.md`,
12-31). Its own "Cannot say": the toy's intact turn is in one layer, Pythia's in most, so a repulsive start may sit
near the toy's destination and not Pythia's. And the toy could not say whether training *undoes* a repulsive start
(at α = 8 every head was still at E2 = 0 after 1024 steps). The scan adds a prior: mimetic initialization
(2305.09828) starts each head's value-projection product near −I and trains well, and trained models show a negative
diagonal there.

## Model and arms (proposed)

Pythia-70m from scratch at Pythia's recipe through `c4_train` (the preshuffled Pile batches, batch 1024 × 2048, the
cosine schedule's first steps, bf16). α and the edits as `x22_stagec1`: the added part's Frobenius size equals the
head's own `‖O V‖`.

| arm | init | role | cost (at ≈ 25 s an update; the 70m pilot's `Pi` ran 26.9 s with its projection) |
|---|---|---|---|
| `A0` | released seed's init, as drawn | intact: **reused** from C4 (checkpoints at `HDD_1TB/mets_data/c4/A0/ckpt`, 0–4000 on a grid; code `1c1e1d2df083`), checked by its step-0 weights against the released step 0 | 0 |
| `null` | another released init (`pythia-70m-seed1`'s step 0), same data | gate: planted null, the bar's spread across inits | one arm |
| `lr09` | as `A0`, learning rate × 0.9 | gate: planted small effect (what "same" sees) | one arm |
| `sym` | `O V − c VᵀV` | treatment | one arm |
| `anti` | `O V + c VᵀJV` | control, size, no sign | one arm |
| `keep` | `(1 + α) O V` | control, size, the head's sign | one arm |

One arm is ≈ 3.6 GPU-h to 512 updates, ≈ 7 h to 1000 (70m's turn is deepest at 1000 on all ten released seeds).

| option | arms | horizon | GPU |
|---|---|---|---|
| **A (recommended)** | `null`, `lr09`, `sym`, `anti`, `keep` | 512 | ≈ 18 h, two units |
| B | `sym`, `anti`, `keep` (bars from the released seeds' losses at 0–512, log grid) | 512 | ≈ 11 h, one unit; T only on the log grid |
| C | as A | 1000 | ≈ 36 h; sees the turn's least |

## Readouts (proposed; stage C's, plus the one the toy could not read)

| readout | what |
|---|---|
| **T** | the first update on `A0`'s checkpoint grid (… 128, 160, 192, 256, 320, 384, 512) with held-out loss at or under `A0`'s at 256; new arms save on the same grid. The grid's spacing (32–128 updates here) is T's resolution |
| **D** | stage C's distance in basis-free invariants, intact = 1; beside, without the attractive share |
| **U, undone** | per layer, the median head's OV attractive share at the end, as a share of the way from `sym`'s step-0 value (0) back to `A0`'s at the same update; median over layers |

Words as stage C's (paired, bar = the gate's spread; "more", "less", "same", "mixed"), on one seed: so each pair is
one difference against one bar, and the verdict is descriptive (tier 1), not a test. **U** reads "undone" at ≥ 0.75,
"kept" at ≤ 0.25, else "partly".

**Gate** (before `sym` trains): `null` against `A0` reads within the floor (T one grid step, D 0.05), and `lr09` is
recorded with whatever word it gets (it is the calibration, not a pass/fail). A gate where `null` exceeds the floor
widens the bars to its distance, and says so.

Planted null fails if `null`, a fresh init on the same data, differs from `A0` by more than one grid step on T or
by more than 0.05 on D: then one seed's difference between inits is as large as the bar, and no single-seed word about
`sym` means anything unless the bars are widened to it.

**Verdict** as `design-X22-stageC1.md` (`sym` against both `anti` and `keep`), with U beside it as the new reading.

## Lean (Claude's, before anything)

Verdict "against H-T" 0.6 (the toy, mimetic initialization); U "partly" 0.5, "kept" 0.3 (the toy kept E2 = 0 for 1024
steps at α = 8; at α = 1 the head's own part is as large as the added one).

## Preflight

Not run: the statistics have no values on 70m yet. Proposed: once the toy C1 reads, run `tools.design_preflight` on
T over the toy's own planted-control doses (learning rate × 1, 0.9, 0.5: `intact`, `lr09`, `halflr`) with `null` as
the null, and cite its sha256 here; it checks the instrument, not 70m. A 70m preflight would need `null` and `lr09`
first (option A's gate).

Tried before the freeze: nothing on 70m (no arm has run; this is a proposal). The toy's records at α = 8 and α = 1
are its only evidence, and A0's checkpoint grid was listed, not read.

## Cannot say

One seed: a difference is not separated from the run's own noise beyond `null`'s one draw. Anything about 160m and
410m, where the turn is near-complete (least 0.02 and 0.00). Whether a start that only tilts the heads behaves alike
(α = 1 already sets every head's E2 to 0 in the toy).

## Choices that are yours

1. Open it or not; option A, B or C (GPU after the 160m chain).
2. Whether U (undone) is the primary reading rather than T and D: it is the question the toy left, and the one
   mimetic initialization's negative diagonal bears on.
3. Whether to read 2305.09828's ablations first (does −I persist through training).
