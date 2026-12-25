# X13 (f): how much of blocks 3–5's neurons the current and previous token fix (design, 2026-12-24, before any output)

The other half of X13 (f)'s remainder (ROADMAP §8 C8′; the C8 row's (v): "per neuron in blocks 3–5, the share of
activation variance explained by the current token, by the previous and current token, and the rest, against random
directions in the hidden space"; outside U4's budget, carried). The user's pick on 2026-12-24. Tier 1, description,
no registry row. CPU (the 3080 is held by the X19d pilot; ≈ 77 s a state). Budget: 1 unit. Exit: the table, or a
failed planted check.

## The question

(s1) found the early transient's excess in the MLPs of blocks 3–5. Around a transient's onset, do those neurons go
from following the token (unigram) to following the context, or neither, and do arms without a transient do the same
at the same states?

## Input

C4's 64 held-out rows (2048 tokens each, no arm trained on them), positions 1 … 2047. States, fixed:

| arm | states | window |
|---|---|---|
| F, A0 (control) | 0, 16, 32, 48, 64, 128, 256, 512, 1000, 4000 | F: (32, 48] |
| B_P, B_K, B_O (controls) | 256, 264, 272, 280, 288, 320, 384 | B_P: (264, 280] |

## Measure

Per neuron of blocks 3, 4 and 5 (post-GELU activation y), and per 256 random unit directions of the same block's MLP
input (seeded; the same at every state):

- rows split by parity into two folds; group means are fitted on one fold and scored on the other, both ways, averaged;
- **unigram:** the prediction for a token is (n·m + k·μ)/(n + k), m and n its group's mean and count in the fit fold,
  μ the fit fold's mean, k = 2;
- **bigram:** the same, grouped by (previous, current), shrunk toward the unigram prediction;
- R² = 1 − Σ(y − ŷ)² / Σ(y − μ)² on the scored fold.

**The statistic:** the median over a block's 2048 neurons of **R²_uni** and of **gain = R²_bi − R²_uni**; the random
directions' medians beside. No word is derived: the table is the result, controls beside.

## Planted checks (tests, on the real rows' token ids, before the run)

1. A unit that is a function of the current token plus small noise: R²_uni near 1, gain near 0.
2. A unit that is a function of (previous, current): gain well above 0.
3. **Planted null:** pure noise reads R²_uni and gain at or just below 0. Planted null fails if the folds leak, so
   that a group's mean fits the noise it is scored on.

`tools.design_preflight` not run: no bar and no label.

## What it cannot say

- A neuron's token-determined share says nothing about what the neuron writes matters to.
- Bigrams are mostly rare in 131k tokens, so the gain is a lower bound, shrunk toward 0.
- One run an arm.

**Lean (placed by Claude, before any output):** at the init R²_uni is moderate (the MLP input is a function of the
token embedding plus position-free attention at init: 0.3–0.9); it rises or holds through F's window and falls by 512
as context enters. No sharp change at the window on F beyond A0's at the same states: 0.6.
