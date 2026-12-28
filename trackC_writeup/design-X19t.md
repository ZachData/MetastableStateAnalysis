# X19t: what turns a toy's last-layer heads repulsive (frozen 2026-12-27, before any scored run)

**Opened** on the user's pick "Toy for the OV turn" (15:25, `docs/state_log.md` "Decided 2026-12-27 15:25"); frozen by
Claude, delegated. The X19 thread closed at its budget 12-16; this is one new unit in it. Tier 1, unregistered.
Scan: `lit-X19t.md`. **Exit:** the arms below read. **Budget:** one unit for the arms and a close; one more only for a
follow-up the reading names. **Preflight** (`tools.design_preflight`): argued, not run: the rule is a unanimity of four
seeds against fixed values of a per-run descriptive number, with no resampling or null distribution to test.

## What the pilot showed, and what that limits

Pilot (seed 0, `x19t.py`, not scored): a GPT-NeoX of 4 layers, d 128, on top-8192 Pile tokens (rarer ones dropped),
64 × 128 tokens a step, AdamW (0.95, 0.9, wd 0.01), lr 1e-3 after 100 warmup steps.

| | layer 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 8 heads a layer, median E2 at 768 | 0.70 | 0.86 | 0.32 | **0.06** |
| 4 heads a layer | 0.67 | 0.80 | 0.63 | 0.36 |

**The toy does not reproduce Pythia's turn.** Pythia turns in every layer, the middle ones deepest, and at 70m the
last layer goes attractive (`c10` E2 records); the toy's first layers turn *attractive* and only the last layer turns
repulsive. So nothing here says why Pythia's turn happens. What the toy has is a late layer of repulsive heads, the
object McDougall et al. theorise about (copy suppression), and this unit tests causes of **that**.

## Model, arms and seeds

The pilot's model with 8 heads a layer. Seeds 1–4 per arm (seed 0 was the pilot's). 768 steps. CPU.

| arm | changes | what it tests |
|---|---|---|
| `H8` | nothing | the baseline and the gate |
| `IID` | every token drawn from the unigram law | no context carries news: McDougall's "naive copying" theory (2) predicts no turn |
| `SHUF` | each 128-token window permuted | the bag of the context is informative, its order is not: (2) predicts the turn stays |
| `BIG` | windows of a chain drawn from the corpus's bigram table | only the current token is informative |
| `B0` | β₁ = 0 | X19's H2: the turn is Adam's carried momentum |
| `WD0` | weight decay 0 | the list-sorting toy's hedged cause (arXiv 2501.18666) |

## The reading (frozen)

**Per run:** L = the median over the last layer's 8 heads of E2 (`c9_u2.attractive_fraction` of V O) at step 768.
Init reads 0.44–0.53 by layer; the pilot's last layer read 0.06–0.08 from 384 to 1500.

| word | rule, over an arm's four seeds |
|---|---|
| **kept** | every L ≤ 0.25 |
| **gone** | every L ≥ 0.35 |
| **between** | anything else; the four values are reported |

**Gate (replication).** `H8` must read **kept**; else the pilot's turn was one seed's and no other arm is read as
removing it.

**A guard against "gone" meaning "slower"** (`B0`, `WD0`, same data as `H8`): a "gone" is reported as
**gone-or-slower** unless the arm's median held loss at 768 is at or under `H8`'s median held loss at 384.
**A guard against "gone" meaning "idle"** (the data arms): beside each word, the last layer's ‖V O‖ over its own init,
median head; a "gone" whose heads grew less than a quarter as much as `H8`'s is reported as **gone, heads idle**.

**Planted checks (`gate`, refuse).** The init cores (step 0) read **gone**; the same cores shifted by −c·I with c at
the cores' mean absolute eigenvalue read **kept**; a set half shifted reads **between**.

## Beside (description, no words)

Every layer's median E2 at every checkpoint; the count of last-layer heads with E2 ≤ 0.25; a direct-path copy score of
each last-layer head (the logit it gives its own token through W_U · W_O W_V · W_E, over the 1000 most frequent ids,
against that token's column; negative is suppression; it ignores what the earlier layers add to the residual). After
the arms, if time: one seed of a deeper, wider model (d 256, 6 layers) to see whether layers below the last turn
with size.

## What each result would and would not mean

| result | reading | not |
|---|---|---|
| `IID` gone, `SHUF` kept | the late repulsive heads answer context that predicts repeats; theory (2)'s prediction holds in this toy | not Pythia's all-layer turn; not proof of *naive copying* by earlier heads (that needs an intervention on them) |
| `IID` kept | they form without any context signal: theory (2) is not needed here | |
| `B0` gone | momentum carries it (H2's side) | |
| `WD0` gone | weight decay is needed, against the sorting toy's "spare head pushed down" only if the heads were not spare | |

## Errata (2026-12-27, PR #496's review; no rule changed)

- The betas are (0.9, 0.95), as the code has them, not (0.95, 0.9).
- The gate's "else the pilot's turn was one seed's" says too much: a failed gate means only that the pilot's turn did
  not replicate by this rule.
