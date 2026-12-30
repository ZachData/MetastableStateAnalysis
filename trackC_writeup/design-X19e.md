# X19e: does the OV turn happen outside Pythia? Predictions for a model not yet read (proposed)

**Status: proposed 2026-12-30, not frozen. Nothing is registered and nothing has been read.** The user's pick
(12-30, "X19e predictions draft"). Registering is the user's (`claims/registry.json`).

> **Before deciding, do not open** `data/trackC/c9/2026-11-26-u2a/` (`weights/`, `logs/`) or GPT-2 entries in
> C9's `u2b` / `u3` records. They hold the answer. This draft was written from code, designs and status pages; no
> record under those paths was opened (their folder names were listed).

## Why this target, not Pythia-1b

| target | what a hit would show | cost |
|---|---|---|
| Pythia-1b (the queue's suggestion) | little: the turn is on 70m, 160m and 410m, same recipe. It also spends a reserved rung | download (~2 GB a checkpoint) |
| **Stanford CRFM GPT-2 small, 5 seeds** (proposed) | the turn is not Pythia's recipe: another block (attention then MLP), tied embeddings, learned positions, other data, a logarithmic warmup | **none**: the OV shares were computed from weights on 2026-11-26 and never located |

**How unseen it is, honestly.** C9 U2a computed the OV attractive share of all 144 heads on the five seeds at 35
tags (0 to 16,000), and gated the row; U2b then refused GPT-2's pairs, so no date or turn was read. Its page says
the producer's logs printed each step's median and that they **were seen at the first steps** while checking the
output was populated. Which steps is not recorded. Claude of this session has seen none of them.

Schedule (`lit-C2-unit1.md` §5 and the 3c correction): warmup 4,000 steps, logarithmic, peak 6×10⁻⁴ (half the
peak by step 100), batch 512 × 1024, 400,000 steps. Weight decay not recorded here.

## The predictions

**Statistic.** Per head, the attractive share of the OV core's eigenvalue energy (`c9_u2.attractive_fraction`, 0.5
for a random head); per seed and tag, the median over the 144 heads; "the minimum" is over the tags 10 to 16,000.

| id | statement | h0 | falsifier | prior (Claude's) |
|---|---|---|---|---|
| **P-OV1, the turn** | on at least 4 of the 5 seeds the median share is in [0.4, 0.6] at step 0 and ≤ 0.25 at some tag ≤ 16,000 | the turn is Pythia's recipe: the median stays above 0.25 | fewer than 4 seeds | 0.55 |
| **P-OV2, every depth** | at its minimum tag, on at least 4 of 5 seeds, at least 9 of the 12 layers have a median share ≤ 0.25 | it is a last-layer effect, as in the 4-layer toy | fewer than 4 seeds | 0.6 given P-OV1 |
| **P-OV3, it is partly undone** | on at least 4 of 5 seeds the median at 16,000 exceeds the minimum by ≥ 0.1 | the turn lasts | fewer than 4 seeds | 0.6 given P-OV1 |
| **P-OV4, before induction** | on at least 4 of 5 seeds the tag where the median share first falls halfway from its step-0 value to its minimum is no later than induction's half-rise (top head's score) | the order found on Pythia 410m does not carry | fewer than 4 seeds | 0.65 given P-OV1; **needs forward passes** (CPU) |

A refusal (no record, a code mismatch, a minimum at the grid's last tag for P-OV3) scores nothing.

**Null and gate.** P-OV1–3 are thresholds on a share whose random value is 0.5: each seed's step-0 median is the
null and is part of P-OV1. **The reader exists, unrun on real records:** `trackC_writeup/x19e_read.py` (P-OV1–3),
pushed 2026-12-30 before any GPT-2 record was opened. It refuses unless the registry holds a P-OV entry, and it scores
only those registered. Its tests (`tests/test_x19e_read.py`) plant records: a turn to 0.05 with a 0.2 recovery reads
holds on all three; a flat 0.5 reads does not hold; a turn without recovery fails P-OV3; a minimum at the last tag
refuses P-OV3; two codes refuse. P-OV4 still needs a producer (forward passes). No `tools.design_preflight` report: fixed
thresholds on five seeds, no resampling distribution; say so again at the freeze, with a "Tried before the freeze:"
line.

**What would make it matter.** P-OV1 and P-OV2 failing together would turn "OV maps turn repulsive in training"
into a statement about one training recipe, and X19's next question into which ingredient of the recipe does it
(X19t's toy says data statistics are enough, in a last layer). All four holding would be the project's first
registered prediction about the turn.

## Registry text, ready to paste (the user's edit)

Each entry needs: the statement above verbatim; `h0` and `falsifier` as above; `instrument`
"`c9_u2` weights records on the five CRFM GPT-2 small seeds, `data/trackC/c9/2026-11-26-u2a/weights`, read by
`trackC_writeup/x19e_read.py` (pushed before the records were opened; its sha256 at registration)"; `phase` "X19e";
`gate` "the reader's planted-record tests, and the records' single code hash"; `cost` "CPU minutes (P-OV4: about 1 h)"; `relevance` "whether the OV turn is general".

## Choices that are yours

1. **Register which of the four?** Recommended: P-OV1, P-OV2, P-OV3 (free); P-OV4 only if the forward passes are
   worth an hour.
2. **Accept the partial peek** (first-step medians seen in logs by an earlier session) or hold this target as
   exploratory. A turn that needs hundreds of steps would not show in the first ones, but that is an argument, not a
   record.
3. **Thresholds** (0.25, 4 of 5, 9 of 12, 0.1): placed by Claude from Pythia's values, without any GPT-2 reading.

## What it cannot show

Why the turn happens, or what it is for. GPT-2 small is one other family, not "other models".
