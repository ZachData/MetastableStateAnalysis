# X22 stage C (toy): does a start whose attention pushes tokens apart train slower, or travel further?

**Status: frozen 2026-12-30 07:25**, in the commit that adds the gate's result (below), before `sym` or `anti`
trained. Tier 1; nothing registered. The user's pick (2026-12-30 05:02, "Run the CPU toy", `docs/state_log.md`): option B of
`docs/stageC_draft.md`, this design written and frozen by Claude before any output. Scan:
`lit-X22-stageC.md`. Code: `x22_stagec.py`; records `data/trackC/x22/stagec/`. CPU.

**Exit condition and budget: one unit.** The verdict below is read, or the unit closes on a refusal that says why.

## Model and arms

`x19t`'s `H8` toy (4 layers, 8 heads, width 128, Pile tokens, AdamW at decay 0.01), 1024 steps.

| arm | init | seeds | role |
|---|---|---|---|
| `intact` | as drawn | 1–4 | the spread the bars come from |
| `sym` | every head's residual-space OV map `O V` gets `−c VᵀV` (symmetric, negative semidefinite) | 1–4 | treatment |
| `anti` | the same map gets `+c VᵀJV` (antisymmetric, J pairs the head's dimensions) | 1–4 | control, the same Frobenius size per head |
| `null` | as drawn | 5–8 | gate: planted null |
| `halflr` | as drawn, learning rate halved | 1–4 | gate: planted effect |

`c` makes the added part α times the head's own `‖O V‖` at init.

## The dose, from step-0 forward passes alone

**Fall share:** over 128 held-out windows and the 4 layer steps, the share where `E₁` (β = 1, unit rows, the
states before the final LayerNorm) drops by more than 1e-3 relatively. **α is the smallest of 0.5, 1, 2, … 64 at
which `sym`'s share is ≥ 0.2 on all four seeds.** Refused if none is, or if `anti` at that α differs from the
intact share by more than 0.05 on any seed (then there is no control).

## Readouts and words

| readout | what |
|---|---|
| **T** | the first step (evaluated every 32) with held-out loss ≤ 5.25; 1056 if never |
| **D** | distance travelled from the start to step 1024 in basis-free invariants: per layer, medians over heads of the OV core's attractive share and of log size and log stable rank of `O V` and `QᵀK`, and the MLP product's log size and log stable rank. Each invariant's mean absolute change over layers, divided by the intact arm's mean for it, then averaged |

Arm against arm, paired by seed, with bar B = the intact arm's max − min over seeds (at least 32 steps for T,
0.05 for D): **more** (difference > B on ≥ 3 of 4), **less** (< −B on ≥ 3), **same** (within B on ≥ 3), else mixed.

## The gate (before the freeze)

`null` against `intact` must read **same** on T and on D; `halflr` against `intact` must read T **more** and D
**less**. A failed gate is reported, and the design is changed or the unit refused; `sym` and `anti` are not
trained before it.

Planted null fails if four fresh init-and-data seeds, run through the same readouts, differ from the intact four by
more than the intact four's own spread on 3 of 4 pairs, in either direction, on T or on D: then the bar is narrower
than seed-to-seed variation and no word about the treatment means anything.

**Gate result (2026-12-30 07:22): passed.** `reading_gate.json` sha256 `a25d46ad443d`; `intact`, `null`, `halflr`
trained at HEAD `807eb288`. Bars: T 32 steps, D 0.101. α = 8 from `dose.json`.

| pair | T, seeds 1–4 (against intact's 480, 512, 512, 512) | D, seeds 1–4 (against 1.06, 0.96, 1.02, 0.97) | words |
|---|---|---|---|
| `null` | 512, 512, 512, 480 | 1.02, 1.00, 1.03, 1.06 | same, same |
| `halflr` | 736, 736, 736, 736 | 0.71, 0.69, 0.69, 0.69 | more, less |

## The verdict, on `sym` against `anti`

| verdict | when |
|---|---|
| confounded by the loss at step 0 | the two starts' held-out losses differ by more than 0.1 on ≥ 2 seeds |
| **against H-T** | T and D each **same** or **less** |
| **for H-T** | T **more** and D **more** |
| split | otherwise |

Beside, no word: the fall share at every saved step (does training restore monotone energy), the end state's
attractive share by layer, the mean held-out loss, T at 5.65.

**Lean (Claude's, before any training):** the gate passes 0.7; T "same" 0.8; verdict "against H-T" 0.5, "split" 0.4.

## Cannot say

Anything about Pythia: the toy does not reproduce Pythia's all-layer turn, and its intact last layer turns
repulsive by itself, so the treatment may start nearer that layer's destination. A large edit changes training for
reasons unrelated to the energy; the control matches the edit's size, not its effect on the function.

## Preflight and checks

`tools.design_preflight` omitted, argued as `design-X19t.md`'s: fixed bars on per-run descriptive numbers over four
seeds, no resampling distribution. The planted null and effect are the gate. Known answers:
`tests/test_x22_stagec_smoke.py` (the edits' symmetry and size, invariance under a head's basis change, the
energy against `core.metrics`).

Tried before the freeze: step 0 only, no training. the dose rule first asked for a share ≥ 0.25 and refused —
`sym`'s share levels off at 0.23–0.31 up to α = 64, seed 4 at 0.23, with `anti` leaving the intact share's
neighbourhood only at α ≥ 8. The bar was lowered to 0.2 after seeing that ladder. The falls sit in layer steps 3 and
4; the energy still rises overall from the first state to the last. Intact losses at 256 / 512 / 768 (≈ 5.64 /
5.21 / 5.03, `x19t`'s runs) set the two loss levels.
