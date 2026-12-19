# X19g″ — what `L7H8` does (design)

**Opened 2026-12-19** on the user's "continue from state for a minimum of 10hrs", from `docs/EXTENDED_STATE.md` §1
row X19g″ (X19g′ Parked (i); its "Blocked on" column reads "a new unit", no decision of the user's). A **new unit with
its own budget**, not more units of X19 or X19′ (both closed at their budgets). **Frozen at its first commit, before
any output** (the pass, the gate and the read come after it). Tier 1, exploratory, unregistered.
**Budget: 1 unit.** Exit: the reading below at 8000, or the gate refuses it, or a known answer fails.
**Closed 2026-12-19 at its budget: "neither (attends: dup)"**; a repeated-bigram head (a post hoc beside, #489
round 1); the OV bar misses the in-model copiers and the positive control (`status-C.md` "X19g″ on one page"; `LESSONS.md` 6, 2026-12-19).

## The question

X19g′ read the four 7d members' specific share of copying (S2's G on the repeated-token probe) at 8000 as **"one
head's"**: flipping `L7H8`'s repulsive eigenvalues alone costs 3.2 % of copying beyond its layer-mates; `L7H8` is
the member that never turns back (E2 ≤ 0.14 to 143000). What does the head *do*? The named candidate (`lit-X19p.md`:
McDougall et al. 2023) is **copy suppression**: a head that attends to earlier tokens the model is predicting and
writes against their logits. Its alternatives: plain negative copying, anti-induction, positive copying (induction or
not), or none of these. The answer could turn "the members' share" (X19g, X19g′) into a named function.

## Scan (2026-12-19, before the freeze)

Added to `lit-X19p.md`: **Dahiya & Blondin, arXiv 2610.04119 (EMNLP Findings 2026)**: on IOI, Pythia 160M/410M/1B
pass a below-chance floor (step **2000** at 410M) while copying heads lead, recovering as a suppressing head engages;
the 410M suppressor they select is **`L12H12`** (END→S2 attention 0.336, direct projection −2.105 at maturity;
0.722 and −0.246 at step 3000); their 17-head 410M copying set (App. D.1, Table 3) contains no 7d member except
`L11H14`. They do not use OV spectra. Verified verbatim from the HTML by a fetch agent (12-19). Their floor sits in
the OV turn's window (1000–2000): a co-location, not tested here (`EXTENDED_STATE.md` §6 note).
**Use here:** `L12H12` is an external **positive control** for the suppression readout (quoted beside, not a gate
condition: their criterion is IOI's, not ours).

## Cells

`pythia-410m` seed 0, steps **1000, 2000, 4000, 8000, 16000, 32000, 143000** (all cached). Heads: **all 16 of layer
7** (`L7H8` and its 15 layer-mates, the null), the other members **`L5H2`, `L8H6`, `L12H5`**, and **`L12H12`**
(positive control). Inputs: the seven v1 prompts (natural text; S2's `Inputs`) and S2's probe (16 sequences of 96
random ids, each repeated once; length 192). float32 on the 3080, TF32 off (S2's `load`).

## Measurements (fixed now)

Per head h, with LN1 the layer's input norm, x_j the layer's input at source position j, (W_V,h, b_V,h, W_O,h) the
head's slices of the fused QKV and dense weights (S2's layout):

* **w_j = W_O,h (W_V,h LN1(x_j) + b_V,h)**: the head's write per unit attention from j.
* **OV self-readout (v1 prompts, j ≥ 1).** Direct logits through the final norm with its scale frozen:
  ℓ_j = W_U (γ_f ⊙ (w_j − mean(w_j))), over the tokenizer's vocabulary (`len(tok)` rows of `embed_out`). r_j = the
  rank of ℓ_j[id_j] in ascending order (0 = the most suppressed token). **S− = share of sources with r_j < 10**,
  **S+ = share with r_j ≥ V − 10** (McDougall's top-10; chance 10/V ≈ 2·10⁻⁴ each). σ drops out: ranks do not move
  under a positive scale.
* **Prediction-led attention (v1 prompts).** T_i = the base model's top-10 final-logit tokens at destination i; for
  destinations i ≥ 1 with a non-empty S_i = {1 ≤ j ≤ i : id_j ∈ T_i}: P = Σ_i Σ_{j ∈ S_i} A_ij, chance
  C = Σ_i (1 − A_i0) · |S_i| / i (the head's non-first mass spread evenly over positions 1..i);
  **R = P / C** (1 for even spread; copy suppression attends to predicted tokens: R > 1).
* **Attention classes (probe, destinations i ∈ [97, 191]):** mean mass on **prev** (i − 1), **dup** (i − 96, the
  same id's first occurrence), **ind** (i − 95, the token after it), **first** (0), **self** (i), **other** (the rest).
  The head's **class** = the largest of the six.

## The rule (per head and step, first match wins; thresholds placed now)

OV class: **suppressor** if S− ≥ 0.25 and S− ≥ 2 S+; **copier** if S+ ≥ 0.25 and S+ ≥ 2 S−; else **neither**.

| condition | label |
|---|---|
| suppressor and R ≥ 2 | **copy suppression** |
| suppressor and class = ind | **anti-induction** |
| suppressor | **negative copying** |
| copier and class = ind | **induction (copying)** |
| copier | **copying** |
| otherwise | **neither (attends: ⟨class⟩)** |

**The reading:** `L7H8`'s label at **8000** (X19g′'s read step). **Beside, no label moves:** its labels at the other
six steps; S−, S+, R and the class masses; its rank among its 16-head layer (S−, R); the other members' and
`L12H12`'s labels at every step; `L7H8`'s S− against `L12H12`'s (the positive control) at 32000 and 143000; S± on
the probe's sources too.

## The gate (per step, on `L7H8`'s own positions, ids, first-position masses and T_i; before the read)

Plants put in the head's place inside the same readout code:

* OV plants, each w_j norm-matched to the real head's median ‖w_j‖ at that step: **minus** = −c·L⁺e_{id_j}, the
  least-squares write that lowers only id_j's logit (L the 1024 → V map above; L⁺ by `pinv` of LᵀL); **plus** its
  negation; **null** a standard Gaussian per j.
* Attention plants: **pred** (v1): the head's first-position mass kept, the rest spread evenly over S_i;
  **even** (v1): the rest spread evenly over 1..i (R = 1 by construction); **ind**, **prev** (probe): all mass on
  i − 95 or on i − 1.

| plant | must read |
|---|---|
| minus + pred + ind | copy suppression |
| minus + even + ind | anti-induction |
| plus + even + ind | induction (copying) |
| null + even + prev | neither (attends: prev) |

and the null's S− and S+ both < 0.01. A step whose gate fails is refused (no label). **Known answers** (each step,
before any readout): (i) for layers 5, 7, 8, 12 on the first v1 prompt, Σ_h Σ_j A_ij w^h_j + the dense bias equals the
attention block's output (relative error ≤ 1e-4), so the slices are the heads; (ii) every attention row sums to 1
(≤ 1e-5); (iii) the base model's v1 NLL equals S2's W3 base for 4000, 8000 and 16000 (X19g′'s record; ≤ 1e-5).
**What the gate does not show:** that the thresholds are the right ones for a real head (plants are extreme), or
that the frozen final-norm scale is harmless (the direct path only; indirect effects through later layers are not
read; McDougall's 77 % is for the direct path of one head).

## No `tools.design_preflight` report (argued before the freeze)

The tool reads a statistic against a null band and planted doses. Here the null band is the Gaussian plant
(S± < 0.01 against a bar of 0.25: (i) **the floor is reachable**, a plant reaches S− ≈ 1); (ii) **no control at
its ceiling**: R has no ceiling and the even plant fixes R = 1 exactly; (iii) **a plant the design cannot see**:
every plant must read its own label on every step's real positions. What none of these checks is a dose series
(a mixed head between the plants); the layer-mates' spread, beside, stands in for it.

## Lean (before any output)

`L7H8` at 8000: "negative copying" 30 %, "copy suppression" 25 %, "neither" 25 %, "anti-induction" 10 %,
a copier 10 %. (Its flip *lowers* copying on the probe, which a pure anti-induction head's flip would raise; but
the flip acts on the residual-space spectrum, not on this readout.)

## Not established by design

One seed; one model size; the direct logit path only; seven prompts and one probe; a function label is a
description of the head's own write and attention, not a causal account of X19g′'s 3.2 % (that would need an
ablation along the label's direction, not run); thresholds placed, not derived.

## Code and records

`trackC_writeup/x19g2.py` (`pass` GPU, `gate`, `read` CPU), tests `tests/test_x19g2.py`; records
`data/trackC/x19g2/2026-12-19/` (main tree, untracked).
