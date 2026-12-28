# X19t′: what the toy's late repulsive heads are for, and whether an informative bag of words prevents them

**Frozen 2026-12-28, before any output.** Tier 1; nothing registered. The user's pick (12-28 05:23,
`docs/state_log.md`): "X19t follow-ups", which opens a second and third unit in the X19 thread (closed at its budget
12-16; `design-X19t.md` was the first). Scan: `lit-X19t.md` (12-27; same question, not repeated). **Budget: 2 units.**
**Exit:** the two readings below. CPU.

## Seen already (`status-C.md` "X19t on one page")

The last layer of `H8` and `BIG` reads E2 0.04–0.15 (repulsive) on four seeds; `SHUF` 0.45–0.58, `IID` 0.95–0.98.
Post hoc: without each head's largest eigenvalue `IID` reads 0.02 and `SHUF` 0.49. The heads' direct-path copy score
is small and of either sign. No head has been ablated.

## Unit 1 · what are they for?

**Runs.** `H8` and `BIG`, seeds 1–4, retrained with `x19t`'s model, data and schedule, weights saved at 768.
**Gate:** each run's last layer reads E2 ≤ 0.25 (median head), else that run is not read; the gap to the stored cores
is printed.

**R**, per run: the last layer's heads with E2 ≤ 0.25. **Held tokens:** 16 fixed batches (the run's own data law,
`x19t`'s held-out seed 10000 continued). Ablation is by **mean**: a head's output replaced by its mean over the held
tokens.

| # | counted | rule |
|---|---|---|
| T1 does the loss need them | held loss with R mean-ablated minus intact, against the same for 16 random sets of as many heads from layers 0–2 | "**carry loss**" if above every random set and above 0.01 nats, on ≥ 3 of 4 seeds; "**no more than other heads**" if at or under the random sets' median on ≥ 3; else "mixed" |
| T2 what they write | for each head of R: its direct contribution to the logits (through the final LayerNorm's gain and the unembedding, the mean over the vocabulary removed), read at the tokens it attends to, weighted by attention; the median head | "**suppresses what it attends to**" if < 0 on ≥ 3 of 4 seeds, "**copies it**" if > 0 on ≥ 3, else "mixed" |

Beside, no words: T1 split by target already in the window against new; T2 for layers 0–2; each R-head ablated alone.

**Planted checks (refuse).** T2's function on a constructed contribution of −(unembedding row of the attended token)
reads negative and of + reads positive; ablating no head changes no loss; ablating every head of every layer raises it.

## Unit 2 · does an informative bag prevent them?

`SHUF`'s windows carry their topic as a bag; `IID`'s carry nothing. **Arms `MIXp`,** p = 0.25, 0.5, 0.75, seeds 1–4:
each token of a window is drawn with probability p uniformly from that natural window's own tokens, else from the
unigram law. p = 0 is `IID` and p = 1 is close to `SHUF` (with replacement).

**Counted:** per arm, the median over seeds of the last layer's median-head E2 **without each head's largest
eigenvalue** (`x19t_bulk`'s number). "**The bag prevents the repulsive bulk**" if the five values at p = 0, 0.25,
0.5, 0.75, 1 rise strictly, and the value at 0.75 exceeds 0.25; "**no**" if the value at 0.75 is ≤ 0.25 as `IID`'s;
else "not monotone: no word". Raw E2 and the largest eigenvalue's share beside.

**Leans (placed before any output).** T1 "carry loss" 0.45; T2 "suppresses" 0.35, "copies" 0.35. Unit 2 "the bag
prevents" 0.5.

**Cannot say.** Anything about Pythia (its turn is in every layer; this toy's is not).

## Preflight

`tools.design_preflight` omitted, argued as `design-X19t.md`'s: fixed thresholds on per-run descriptive numbers over
four seeds; no resampling distribution.

## Amendment, 2026-12-28, before any ablation output (`/challenge-pr` on #496, findings 2 and 3)

Written while the arms were training: no `ablate.json` existed. The frozen code (`x19t2.py`) is hashed into the
records and is not edited; its `read` still prints the old T2 word, **which is superseded**. The amended reading is
`x19t2_t2.py`'s.

**T2 had no size floor:** the sign on 3 of 4 seeds returns a word 10 times in 16 when there is nothing. **Amended:**
per run, the statistic is as before (the median R head's score), and its null is the same heads, writes and attention
with the token identities at the attended positions replaced: the held batches' tokens permuted over all positions,
1000 draws (one permutation per draw, shared by the heads). A run reads **suppresses** if its score is below the null's
2.5th percentile, **copies** above the 97.5th, else neither. **Word:** "suppresses what it attends to" or "copies it"
if at least 3 of the 4 runs read it, else "no specific direct effect". Known answer (refuses): the recomputed score
equals `ablate.json`'s within 1e-5. Planted (refuse): the constructed −unembedding and +unembedding writes read
suppresses and copies; the constructed write with the attended identity drawn at random reads neither on at least 3
runs of 4. **Lean** (placed now): suppresses 0.35, copies 0.3, no specific 0.35.

**T1 cannot separate "repulsive" from "last layer":** R is most of the last layer and the random sets come from layers
0–2. **Its word is now about "the last layer's attention"**, not about repulsive heads. **Beside, not counted:** on the
`MIX25` runs (last layer not repulsive), the loss change from ablating as many last-layer heads as R has on the matched
`H8` seed, against 16 random same-size sets from layers 0–2.


## Amendment 2, 2026-12-28: what a failed planted check refuses (after the planted fields, before any reading)

**What happened.** The frozen `read` raised: on all four `BIG` seeds "ablating every head of every layer raises the
loss" failed (−0.0001 to −0.0004 nats; `H8`: +1.15 to +1.18). The constructed T2 contributions and the no-head ablation
passed on all eight. The check assumed the loss uses attention; in `BIG` it does not. **Seen when this was written:**
the eight `planted` fields, the R counts and the training log's raw E2. **Not seen:** any ablation loss difference for R or
the random sets, any T2 score, any "without the largest eigenvalue" value of unit 2.

**Rule (`x19t2_read.py`):** the failed check is the ablation's positive control, so it refuses **T1 on that arm** and
nothing else. T1 on `BIG` is **refused** (with no head mattering, "no more than other heads" would be automatic).
T1 on `H8` and unit 2 are read as frozen; T2 is the first amendment's (`x19t2_t2.py`), whose planted checks are its
own. That every head of `BIG` can be removed at no cost is **reported as what was found**, outside the words.
