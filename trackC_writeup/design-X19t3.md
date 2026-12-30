# X19t″: the two parked toy questions — the turn without attention's variation, and at a long horizon under strong decay

**Frozen 2026-12-29, before any output.** Tier 1; nothing registered. The X19 thread closed at its budget
(`design-X19t2.md`); this one unit is the user's extension (12-29 pick "Toy OV-turn leftovers",
`docs/state_log.md`). Model, data and schedule are `x19t`'s (`x19t.py` is not edited). CPU.

## Part A · does the turn need attention's per-token output?

The parked question was "with attention's output detached from the loss altogether". **As written it has no content**:
with no gradient AdamW skips the parameters, so nothing moves (kept below as the known answer). **What runs instead
(my substitution):** during training every layer's attention output is replaced, in the forward pass and so in the
gradient, by its mean over the batch and positions. The loss then uses attention only as one vector per layer, and
each step's gradient to the output matrix has rank one.

Arms `H8` (real text) and `BIG` (bigram chain), seeds 1–4, 768 steps.

| word (per arm) | rule, on the last layer's median-head E2 at 768 |
|---|---|
| **turns** | ≤ 0.25 on ≥ 3 of 4 seeds |
| **does not turn** | ≥ 0.4 on ≥ 3 of 4 |
| mixed | otherwise |

Beside, no word: E2 without each head's largest eigenvalue, and the last layer's movement ‖ΔVO‖ / ‖VO₀‖.
Seen before: with attention intact both arms turn (0.04–0.15 on four seeds). **Lean:** "does not turn" 0.7.

## Part B · does it last, and survive decay strong enough to remove the init?

Arm `H8`, seeds 1–4, **3072 steps**, weight decay 0.01 (`H8L`) and 1.0 (`H8D`). At decay 1.0 about e⁻³ (5 %) of the
initial weights is left by step 3072.

| word (per arm) | rule, last layer's median-head E2 at 3072 |
|---|---|
| **holds** | ≤ 0.25 on ≥ 3 of 4 |
| **reversed** | ≥ 0.5 on ≥ 3 of 4 |
| partly | otherwise |

**Gate (else "not readable"):** the run's held-out loss at 3072 is at most 5.08 (the intact `H8`'s 5.02–5.03 at 768,
plus 0.05) on ≥ 3 of 4 seeds: decay must not have stopped learning. Beside: E2 without the largest eigenvalue at every
saved step. **Lean:** `H8L` holds 0.8; `H8D` holds 0.6.

## Known answer (refuses)

A 20-step run with attention's output detached leaves every layer's VO **exactly** at its initial value.

## Cannot say

Anything about Pythia (its turn is in every layer; this toy's is in the last). Part A does not show what an
attention head with per-token output but no *use* would do: no such thing exists under this loss.

## Preflight

`tools.design_preflight` omitted, argued as `design-X19t.md`'s: fixed thresholds on per-run descriptive numbers over
four seeds; no resampling distribution.

**Tried before the freeze:** nothing with any of these three changes. The intact arms' values at 768 are seen.

## After the read (2026-12-29, CodeRabbit on #497): the rule on a planted effect and null, post hoc

The calibration gate asks for this before the freeze and it was not done. On runs that already existed: the intact
`H8` and `BIG` runs at step 768 (median-head E2 0.04–0.07 and 0.07–0.15) read **turns**; unchanged weights (step 0 of
the part-A runs, which the detached arm keeps: 0.41–0.52) read **does not turn**. So part A's two words were both
reachable through the same measure. No such check for part B's "holds / reversed / partly".
