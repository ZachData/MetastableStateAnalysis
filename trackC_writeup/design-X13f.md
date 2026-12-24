# X13 (f): when the previous-token heads form, against the transient (design, written 2026-12-24 before any output)

X13 (f)'s second item ("previous-token heads' date on F¹ and B_P"; carried from C8 U4's (iii), ROADMAP §8 C8′). The
user's pick on 2026-12-24 ("X13 (e)–(f)"). Tier 1, description, no registry row. CPU (`pythia-70m`-sized models, 16
sequences; the 3080 is held by the X19d pilot). Budget: 1 unit. Exit: the dates below, or a failed gate.

## The question

On a trained state, a transient (the energy rises and falls again) follows a fresh optimiser at the peak rate, and the
user's remark of 2026-11-24 is that it seems "deeply linked to induction". Induction needs a previous-token head. Do
the arms' previous-token heads form before, inside or after the step window in which each arm's transient starts, and do
the arms without a transient form them at the same states?

## Inputs

| arm | states read | weights (`HDD_1TB/mets_data`) | transient onset window (rule T, C8 U1's table) |
|---|---|---|---|
| F (= F¹, bit for bit ≤ 128) | 0–4000, both grids | `c4/F`, `c4pdf/F1` | (32, 48] at 9.61e-5 and 1e-4; (48, 64] at 3e-4 |
| B_P | 256–512 | `c4pdf/BP` | (264, 280] / (264, 280] / (264, 288] |
| A0 (control, warmup) | 0–4000 | `c4/A0` | none |
| B_K, B_O (controls, branches) | 256–384, 256–512 | `c4pdf/BK`, `c4pdf/BO` | none |

## Measure

Per head (6 × 8), the mean attention from position i to i − 1, i = 1 … 63:

- **scored:** on the first 16 of `c4peg_g.induction_batch()`'s random sequences (first copy only);
- beside: on the first 64 tokens of the same 16 rows of C4's held-out text (`c4peg_g.held_rows`);
- beside: the induction score at +1 (second copy, attention to the token after the first copy) and the copy gain
  (first-copy loss − second-copy loss), so a previous-token date can be read against induction's.

The arm's score at a state is the maximum over heads.

## Rule (fixed here)

**Formed at s:** the arm's scored maximum is ≥ 0.5 at state s and at every later state read. 0.25 and 0.7 beside.
Seen before this text: the scores at 4000 (`c4peg` `g3_post_hoc.json`: F's L1H7 0.91, L1H3 0.89, A0's L2H1 0.94, other
heads ≤ 0.45). No trajectory on these arms has been read.

Per transient arm and τ window (lo, hi]: **"before"** (formed at s ≤ lo), **"inside"** (lo < s ≤ hi), **"after"**
(s > hi), **"not formed by N"** (N the last state). A date between saved states is the saved state that first meets
the rule. On B_P, "before" at 256 means the head was there at the branch. The controls' dates are stated beside; no
word is derived from the difference.

## Gates

1. **Known answer:** at 4000, F's and A0's per-head scored values equal `g3_post_hoc.json`'s to within 2e-3 (that was
   GPU float32; this is CPU).
2. **Planted null:** F and A0 at state 0 read below 0.25. Planted null fails if the position embedding alone (rotary,
   untrained weights) already puts the score near the bar, so that crossing it would say nothing about training.
3. **Planted effect:** a synthetic attention tensor with one head on i − 1 reads 1 and names that head (a test).

A gate failure refuses the words; the trajectories stay as description.

`tools.design_preflight` not run: there is no noise model and no null distribution, one fixed bar on a directly
measured attention weight.

## What it cannot say

- Attention to i − 1 is not a circuit: nothing is ablated, and "formed" says nothing about what reads the head.
- One run per arm, one seed. A date is a saved state, so windows narrower than the grid are not resolved.
- A head forming inside a window would be a coincidence in time, not a cause.

**Lean (placed by Claude, before any output):** F: "after" 0.8, "inside" 0.1. B_P: "after" 0.6, "before" 0.2,
"inside" 0.15. The controls form them too (A0 certainly; B_K by 384: 0.4).
