# X19g‴ — does `L7H8`'s write part identical tokens? (design)

**Opened 2026-12-19** on the user's 15:46 pick "X19g‴: L7H8 and parting", which **lifts C5's written stop for this
one unit only** (`docs/state_log.md` "Decided 2026-12-19 15:46"); X19g″ Parked (i). Tier 1, causal, unregistered.
**Frozen before any output** (this file's first commit). Budget: 1 unit (≈ 10 GPU-min); exit: the reading, or a known
answer refusing.

**Closed 2026-12-19 at its budget: "not `L7H8`'s"** at all three steps (`status-C.md` "X19g‴ on one page").

## The question

X19g″ found `L7H8` (410m seed 0) to be a repeated-bigram head: at a token's later occurrence it attends to the earlier
copy that had the same predecessor. C5 found that identical tokens part (their centred cosine falls from 1) through
attention at layers 3–5, then the MLPs of 6–23 (M1y), with layers 6–12's attention "partly" needed at 1000–4000
(R 0.15–0.27). **Is `L7H8`'s write a part of that, and more than any other layer-7 head's?**

## The intervention (fixed now)

C5 M1y's causal first-member copy, at one head: in layer 7, a pre-hook on `attention.dense` replaces head h's slice of
the merged head outputs (the input to W_O) at every group member but the first by the first member's slice. A
member's slice depends only on positions ≤ its own, so the copy is causal, as M1y's. Arms, each alone:

- **`L7H8`**;
- **each other layer-7 head** (15 arms; the null: layer-mates);
- **the whole layer 7** (all 16 heads' slices; context);
- **A [6, 12)** (M1y's arm, the known answer below).

## Input

`pythia-410m` seed 0, steps **2000, 4000, 8000** (`L7H8` forms its pattern by 4000: probe dup 0.38 at 2000, 0.92 at
4000); C5's pair set (the 7 v1 prompts' same-id pairs, M1u's). float32, TF32 off.

## Statistic and rule (fixed now)

M1y's recovery **R = (G_patch − G_base) / (1 − G_base)** on the median pair cosine at state 24, raw and centred (the
centred frame on the baseline's mean), pairs pooled over prompts. Per (step, frame):

- **"`L7H8` parts them"**: R(`L7H8`) ≥ 0.1 and above every one of the 15 layer-mates;
- **"one of several"**: R(`L7H8`) ≥ 0.1, not above every layer-mate;
- **"not `L7H8`'s"**: R(`L7H8`) < 0.1.

A step's sentence is stated where raw and centred agree, else "frames differ". **The reading:** the sentence held at ≥ 2
of 3 steps, else "mixed". Beside, no label moves: R(`L7H8`) / R(layer 7); every head's R; R at states 12 and 24.

## Known answers (refused otherwise)

| # | check | refuses when |
|---|---|---|
| K1 | the baseline's raw pair cosines at 4000 (states 1–24) equal C5 M1u's recorded `G_raw` | difference > 1e-5 |
| K2 | the hook installed with no replacement reproduces every hidden state | any difference |
| K3 | arm A [6, 12) at 4000: R (raw and centred) equals C5 M1y's seed-0 record | difference > 1e-4 |
| K4 | the hook fired: after the patch, every member's head slice equals the first member's | any difference |
| K5 | records populated and finite | any fails |

## No `tools.design_preflight` report (argued before the freeze)

The null is exhaustive (every other head of the layer), and "above every layer-mate" has a fixed exchangeable rate
(1/16); the 0.1 bar is M1y's placed bar. There is no planted head whose R is known, so power is not claimed: "not
`L7H8`'s" means R < 0.1, not "no effect".

## Lean (before any output)

"not `L7H8`'s" at 2000 (its pattern has not formed); at 4000 and 8000 "one of several" 45 %, "not `L7H8`'s" 40 %,
"`L7H8` parts them" 15 %. A bigram head's later-occurrence write differs from the first's only where predecessors
match, a minority of same-id pairs.

## Not established by design

One seed and one head's index (seed 0's `L7H8`); seven prompts; the copy ties later members to the first member's
head output (M1y's caveat 1); later layers' reactions are included in R (it is a total effect); no claim on why.

## Code and records

`trackC_writeup/x19g3.py` (`run`, `read`); records `data/trackC/x19g3/2026-12-19/`. Re-run: `python -m
trackC_writeup.x19g3 run` (GPU), `read`.
