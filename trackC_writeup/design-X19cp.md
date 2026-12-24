# X19c′ — does the data's span add anything to the sign? (design, FROZEN 2026-12-24, before any output)

**Frozen by Claude on the user's word** (2026-12-24 05:03: Blocked 258 (b), "Open, I freeze it": written as 258 (b)
describes, gated, frozen and run without a further review by the user; `docs/state_log.md` "Decided 2026-12-24 05:03").
No run of this design and no output of it existed when the rule below was written. Tier 1, unregistered, description.
Budget: 1 unit. Exit: the reading at the scored cell, or a known answer or the gate refuses.

## The question

X19c undid C10 U3's flip by writing a repulsive projection on the layer input's top-50 principal span, at the energy of
what the flip removed. It returned 0.915 of the NLL at step 1000 and was refused at its gate, because repulsive
projections on **random** spans of the same rank returned 0.84–0.86 (`status-C.md` "X19c on one page"). Two faults in
that comparison (#493 challenge): a random rank-50 span in a head's 128-dimensional frame shares 39 % of the data's
span, and the arms were matched on the coefficient c, so the random ones carried only 0.53 of the span's energy on data.

**Does "the data's span" add anything to "the sign"**, when the alternatives lie wholly outside the span and every arm
writes the same energy on data?

## The arms (per head, in S2's core coordinates; notation as `design-X19c.md`)

K the head's core, K′ U3's flip, D = K − K′, S = E[z zᵀ] the second moment of the core's input over X19c's calibration
set, E₀ = E‖Dz‖² = tr(D S Dᵀ). W_k = an orthonormal basis of the top-k span in the head's frame (QᵀU_k). Every arm
below is K′ ∓ c·X with **c set so that E‖cXz‖² = λ·E₀**, λ the dose.

| arm | X | what it is |
|---|---|---|
| base, t | | K; K′ (the damage) |
| d | D (λ = 1, sign fixed) | known answer: K′ + D = K |
| pl_λ | D | **planted effect**: K′ + √λ·D, the true direction at dose λ |
| span_λ | P = W_k W_kᵀ | **the arm read**: a repulsive projection on the data's span (X19c's, re-matched) |
| iso_λ | I (the head's whole frame) | **the sign alone**: a repulsive shrink with no span preference |
| out_j,λ (j = 0..24) | N_j | a repulsive projection on a random rank-k span drawn **inside the orthogonal complement of W_k**; j = 0..19 set the bar, j = 20..24 are held out for the gate |
| att_span, att_iso (λ = 1) | +P, +I | the sign control, beside |

Doses λ ∈ {0.25, 0.5, 1, 2}. Ranks k = 50 (scored) and k = 10 (beside). Steps 1000 (scored) and 4000 (beside). All
heads are edited at once (X19c's (a)); the per-layer part (b) is not re-run.

## The reading (frozen)

ρ(arm) = (X_t − X_arm) / (X_t − X_base), X = mean NLL over V1's 7 prompts. "Above the bar at λ": ρ(arm at λ) is
greater than ρ(iso_λ) **and** greater than ρ(out_j,λ) for every j in 0..19.

| label | condition |
|---|---|
| **"span adds"** | the span arm is above the bar at λ = 0.5, 1 and 2 |
| **"no more than the sign"** | the span arm is not above the bar at λ = 1 (an isotropic shrink, or some span outside the data's, returns as much) |
| **"mixed"** | above the bar at λ = 1 but not at both 0.5 and 2 |

**Scored cell: step 1000, ρ on NLL, k = 50.** G (copying) and every other cell are read by the same rule, beside.

## Known answers and the gate (each refuses)

1. X19c's known answers at each step: U3's (i)–(v), P a projection, arm d's logits equal base's (≤ 1e-4 relative).
2. **Energy matched:** |E‖cXz‖² − λE₀| / E₀ ≤ 1e-6 for every head, arm and dose.
3. **Outside means outside:** ‖W_kᵀ N_j W_k‖ ≤ 1e-10, N_j a projection of rank k; needs frame size − k ≥ k (refused
   otherwise).
4. **Gate, planted effect:** the planted D-direction arm, put in the span's place, is above the bar at λ = 0.25, 0.5 and
   1. (λ = 2 is not required: K′ + √2·D overshoots the trained head.) At λ = 0.25 this is X19c's half-undo at matched
   energy: the intermediate effect the rule must resolve.
5. **Gate, planted null:** each held-out draw out_j (j = 20..24), put in the span's place, is read by the rule; at most
   1 of the 5 may read "span adds". A held-out draw is not among the draws that set the bar, so this can fail.

A gate failure refuses the label at that cell; the arms' ρ stay as description.

## What this can and cannot say

- "span adds" says that, at equal energy on the calibration tokens, writing against the data's top-k span returns more
  of what the flip took than writing against any other direction set tried. It does not say the trained heads compute
  their repulsion as that projection.
- The energy is matched on the calibration tokens, not on V1's own tokens. Arms outside the span act on low-variance
  directions, so they need a larger c; the c per arm is recorded.
- The return is not linear in the dose (X19c). Arms are compared at equal dose, and each arm's best ρ over the four doses
  is reported beside: if the alternatives reach the span's best at a larger dose, the span is only cheaper.
- One model, one seed, one scored step, 7 prompts.

**Lean (placed by Claude, before any output):** "span adds" 0.50, "no more than the sign" 0.30, "mixed" 0.20; the gate
refuses 0.15.

**Preflight** (`tools.design_preflight`, argued; no report): the tool reads a population of at least 20 trained units,
and here a cell is one whole-model arm. Its five shapes by hand: a band nearly everything leaves (there is no band; the
bar is the arms themselves); a control at its ceiling (ρ = 1 is the planted full arm; X19c's random arms sat at
0.84–0.86 at λ = 1, so a margin exists, and the gate fails if none does); a dose below the null's mean (the planted
effect is required at λ = 0.25, the smallest dose); a floor below the threshold (the bar is "beyond all 20 draws", rank
p = 1/21, and the isotropic arm beside it); a largest plant the design cannot see (the gate's planted effect). No new
literature scan: a control unit inside thread X19, whose scan is `lit-X19p.md`.
