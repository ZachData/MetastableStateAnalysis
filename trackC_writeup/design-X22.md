# X22 step 0: do the released checkpoints fall as drawn weights do?

**Frozen 2026-12-27, before any draw was run or any record's layers were read.** Tier 1 (the user's, 12-27: see whether
`docs/PLAN_INIT_TRANSPORT.md` holds CPU work, or queue it). This is that plan's X3 at step 0 with X0a's "which layers,
how large"; it does **not** open the plan as a phase (its §7, the user's). Budget: one unit.

## Question

`MATH_TRAINING_SYMMETRY.md` §20 says what a network with Pythia's shape and init law does to the energy. The real
step-0 checkpoints fall somewhere in some seeds and not in others. Is that the law's own spread?

## Inputs

| | |
|---|---|
| Prompts | the 7 v1 (`trackA_force.a5_seeds`: tokenizer `pythia-410m` step143000, ≤ 512 tokens); each record's `ids_sha` must match |
| Real counts | `data/trackA/a5/2026-10-20-u1` (seed 0) and `-u2` (seeds 1–9), step 0: `e1`, 25 states |
| Draws | 200 weight sets from the init law at 410m's shape (`small_init` √(2/5d): embeddings, QKV, MLP in; `wang_init` 2/(L√d): attention out, MLP out; biases 0), one set read on all 7 prompts, float32 |
| Count | V: transitions where E₁ (β = 1) falls by more than 10⁻³ of its value (`core.metrics.energy_violation_severity`), summed over the prompts; 10⁻⁵ beside |

**Seen before the freeze:** each seed's V at steps 0, 2, 4 (the plan's §2.1: at step 0, between 0 and 6). **Unseen:**
the draws, and which layers fall in the records and by how much.

## Gates (both must pass, else no reading)

| Gate | Pass |
|---|---|
| K1, the forward | on seed 1's real step-0 weights, every state's E₁ on all 7 prompts is within 10⁻⁵ relative of the record's |
| K2, the law's scales | on the same weights, each matrix type's standard deviation is within 2 % of the law's σ, and every bias is 0 |

## Reading

u_s = a seed's V ranked in the 200 draws (share below, ties counted half); ū = mean over the 10 seeds.

| Word | Rule |
|---|---|
| **as drawn** | 0.3 ≤ ū ≤ 0.7 and no seed's V above the draws' largest |
| **more falls than drawn** | ū > 0.7, or a seed above the draws' largest |
| **fewer falls than drawn** | otherwise |

**Planted null:** 10 weight sets of the law drawn by torch's generator, loaded into the Hugging Face model and read
through the records' own path (`hidden_states`, then E₁), must read "as drawn" or the reading is refused. Planted null
fails if that path and the draws' NumPy forward disagree (precision, a missing term), or 10 sets of the law itself land
outside the rule. Beside it, the rule's own false-alarm rate: 10 000 sets of 10 draws ranked against the other 190.
**Planted effect:** 10 sets with both output matrices' σ doubled must not read "as
drawn"; if they do, the record says the rule cannot see a change of that size and "as drawn" means little.

Beside, unscored: falls by layer (real against draws), the largest relative drop, the share of draws with V = 0.

## What it can and cannot say

"As drawn" means the seeds' step-0 falls need no explanation beyond the random weights themselves. It says nothing
about steps 2–4 (those follow updates), about the window 8–64, or about H-T. With 10 seeds a small shift is invisible.

`tools.design_preflight` omitted: it models instruments over checkpoint series; this one is a resampling rank with its
own planted null and effect above.

## Errata (2026-12-27, PR #496's review)

- The planted null *can* fail on a forward disagreement; it compares fall counts, not paired energies, so it does not
  catch every one. K1 is the paired check.
- K1 and K2 are now run on all ten seeds' weights, not seed 1 alone (stricter; the pass marks are unchanged).
