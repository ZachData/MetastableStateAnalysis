# B4: particles to function — does the weight overlap carry the induction signal? (proposed)

**Status: proposed 2026-12-30, not frozen. Nothing has run.** The user's pick (12-30, "B4 design draft"). Tier 1,
410m, an exploration rung; nothing registered. Plan row: `docs/ROADMAP.md` §7 B4. Scan: `lit-B4.md`.

## The question in plain words

B2 found, from weights alone, that 11 heads after layer 5 have keys that read the space `L5H2` (the previous-token
head) writes into: **the listed readers** are the heads of `c6_pairs.json`'s `l5h2_readers_all` at ≥ 10× chance
(overlap ≥ 10/64 at r = 16, step 143000): `L8H6`, `L7H1`, `L7H7`, `L8H9`, `L9H0`, `L7H8`, `L8H7`, `L11H14`, `L10H9`,
`L10H0`, `L11H2` (the record lists 16 at ≥ 4×; the next, `L6H3`, is at 9.1×). That is an overlap of two subspaces. It does not show that anything travels along it. B4 asks:
**when `L5H2`'s message changes, do the heads with a large overlap change where they look, and does the change go
through the overlapping part of the message?**

A token here is a particle carrying `L5H2`'s note "the token before me was X". The induction head at a later token
looks for the particle whose note matches.

## Exit condition and budget (the user's to set; proposed)

- **Exit:** F1 has a word, each of the 11 listed readers has F2's word, and F3 is read for those that read
  functionally; or a gate refusal says why not.
- **Budget: 3 units** (harness and gate; F1 and F2; F3 and the close). CPU for attention readouts.

## The harness: change only what one head is told

- **Sequences:** B3's 32 repeated random sequences (`b3_cone.tokens`), so token `t` at `i` has its earlier copy at
  `j` and the induction answer is the token at `j + 1`.
- **Counterfactual:** the same sequence with the token at `j` (the one before the key) replaced by another random
  token. `Δ` is `L5H2`'s output at `j + 1` on the counterfactual minus on the original: a change `L5H2` itself
  makes, so no invented direction is patched in.
- **Path patch:** add `Δ` (or a part of it) to the input of **one reader's keys only** (before its LayerNorm), with
  everything else as in the original run.
- **Readout (primary):** the reader's attention from `i` to `j + 1`, as the change in its log, averaged over `i`
  and sequences: `M(r)`. Attention needs no forward pass past the reader's layer.
- **Beside:** the next-token loss at `i` when `Δ` is patched into all functional readers at once.

## The family

| | statistic | null | word |
|---|---|---|---|
| **F1, the main one** | Spearman ρ, over every head after layer 5 (288), between B2's weight overlap with `L5H2` (row `L5H2` of the full `O16` matrix at step 143000, `data/b2/2026-10-18-table/step143000.npz`; `c6_pairs.json` keeps only the 16 heads at ≥ 4× chance) and `\|M(r)\|` under the full `Δ` (direction-agnostic, as F2: the counterfactual may lower attention to `j + 1`) | the overlaps permuted within layer, 10 000 draws, against the same `\|M(r)\|` | **weights predict the channel** (ρ > 0, one-sided, p ≤ 0.001) / not shown |
| F2, per listed reader (11) | `\|M(r)\|`'s rank among the same layer's heads outside the list | those heads | **reads it** (rank 1 of the layer's non-listed heads) / not shown |
| F3, per reader that reads it | the share `M(P Δ) / M(Δ)`, `P` onto the top-8 directions of `L5H2`'s write space that the reader's `W_K` takes | 200 random 8-dimensional subspaces of the same write space, each part rescaled to `\|P Δ\|` | **carried by the overlap** (share above the 0.95 quantile) / not shown |

F3's subspace is chosen to move the keys, so a larger key change is expected by construction; the word is on
attention, which also needs the query to agree. Report the key change beside so the two are not confused.

**Steps:** 143000 is the family. 512, 1000 and 4000 (formation) are beside, description only.

## The gate (before any reading)

| arm | planted | passes when |
|---|---|---|
| G1 null, harness | the counterfactual equals the original | `Δ = 0` and `M = 0` exactly, every head |
| G2 null, wrong writer | `Δ` from a layer-5 head that is not a previous-token head (lowest overlap with the listed readers), rescaled to `L5H2`'s `\|Δ\|` | F1 reads "not shown" |
| G3 planted effect | one low-overlap head's `W_K` given `L5H2`'s write directions, at the overlap of a listed reader | that head's `M` moves to the listed readers' range and F2 reads it |

Planted null fails if G2 reads "weights predict the channel": then ρ comes from something heads of a layer share,
not from this writer. A `tools.design_preflight` report on F1's permutation null and G3's planted doses is required
before the freeze.

Tried before the freeze: nothing.

## Carried into B4 from earlier units, and what this draft does with them

| carried item | here |
|---|---|
| Split B3's 0.54 and 1.84 into direct path and self-repair | **left out**: a different question (B3's light cone); a fourth unit if wanted |
| Name the heads that add the partner's response (blocks 6–8, 10–11, 16–23) | F2's readers are a first pointer only; left out as a family |
| A nudge site after `L5H2` (block 6) | **replaced**: the patch is at each reader's keys |
| A layer-matched same-type control for B3's L1 | left out; 2 GPU-minutes on B3's cache, after the 160m chain |
| B7's two-cycle cells' heads | left out (a pointer, no test attached) |

## Choices that are yours

1. **The budget and whether B4 opens at all.** B-track is "particles in a known circuit"; this is its one missing
   causal link.
2. **The primary readout:** attention (proposed: cheap, direct, CPU) or the induction loss (what the circuit is for,
   but it mixes every path and needs a full forward per head).
3. **The bar for F1** (p ≤ 0.001 proposed).
4. **Register anything?** Proposed: no; 410m is exploration, and the finding would be re-run on a held-out rung
   first.

## What it cannot show

That the overlap is how training built the channel; anything about queries or values; other writers than `L5H2`;
that a head with no effect here never reads `L5H2` on other text.

## Worth challenging

- The counterfactual changes which token precedes the key, and `L5H2` is not the only head that could carry that.
  `M(r)` under `L5H2`'s `Δ` alone is that head's share, not the whole previous-token signal.
- ρ over all heads is dominated by the many heads with near-zero overlap and near-zero effect; F2 is there so one
  number is not the whole answer.
- Random repeated tokens are the circuit's easiest case.
