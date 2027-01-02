# X19e: does the OV turn happen outside Pythia? Predictions for a model not yet read (proposed)

**Status: frozen and registered 2027-01-01 (P-OV1–P-OV4), before any GPT-2 record was opened.** The user's picks:
"P-OV1–4, tenth bar" (05:21, the partial peek accepted) and "Floor 0.03 (Rec.)" (19:09), `docs/state_log.md`.
Reader `x19e_read.py` fingerprint `06906e1d3743`; P-OV4's producer `x19e_ind.py` `68c044f6392d`. What changed at the
freeze: P-OV3's bar is max(a tenth of the fall, 0.03) (option A with the floor, below); P-OV4 has a producer and a
rule (below). No `tools.design_preflight` report: fixed thresholds on five seeds, no resampling distribution to
preflight. **Tried before the freeze:** nothing on GPT-2; the bars were placed on Pythia's C10 U1 records
(already read), as tabulated under "Choices that are yours".

**P-OV4's rule, fixed at the freeze.** Induction score: C4's (`c4_read.induction_scores`, 8 random sequences of 64
tokens repeated once, seed 20261109), per head per tag, float32 eager on CPU. Per seed: the OV half-fall tag is the
first tag from 10 whose median share is at most halfway from the step-0 median to the least; induction's half-rise
is the first tag whose top score (the max over the 144 heads, C4's profile) is at least halfway from its step-0
value to its maximum over the 35 tags. The seed holds if it holds P-OV1's cell and the OV tag is no later; equal
tags hold, and on this grid mean "the same tag", not "before". Not calibrated on Pythia with this exact rule (the
410m order it tests was read with C6's plateau rule); say so beside the result.

> **Before deciding, do not open** `data/trackC/c9/2026-11-26-u2a/` (`weights/`, `logs/`) or GPT-2 entries in
> C9's `u2b` / `u3` records. They hold the answer. This draft was written from code, designs and status pages; no
> record under those paths was opened (their folder names were listed).

## Why this target, not Pythia-1b

| target | what a hit would show | cost |
|---|---|---|
| Pythia-1b (the queue's suggestion) | little: the turn is deep on 160m and 410m (least median 0.02–0.03 and 0 on all ten seeds), same recipe. It also spends a reserved rung | download (~2 GB a checkpoint) |
| **Stanford CRFM GPT-2 small, 5 seeds** (proposed) | the turn is not Pythia's recipe: another block (attention then MLP), tied embeddings, learned positions, other data, a logarithmic warmup | **none**: the OV shares were computed from weights on 2026-11-26 and never located |

**How unseen it is, honestly.** C9 U2a computed the OV attractive share of all 144 heads on the five seeds at 35
tags (0 to 16,000), and gated the row; U2b then refused GPT-2's pairs, so no date or turn was read. Its page says
the producer's logs printed each step's median and that they **were seen at the first steps** while checking the
output was populated. Which steps is not recorded. Claude of this session has seen none of them.

**The matched comparator is Pythia-160m** (corrected after `/challenge-pr` on #498, finding 4): it has GPT-2 small's
shape (12 layers × 768, 12 heads a layer). Within Pythia's recipe the turn's depth already depends on size: on
70m the median never reaches 0.25 (least 0.32–0.42 on the ten seeds, `status-C.md` "C10 U1"). So a GPT-2 miss says
"differs from Pythia at the same shape", not "the turn is one recipe's".

Schedule (`lit-C2-unit1.md` §5 and the 3c correction): warmup 4,000 steps, logarithmic, peak 6×10⁻⁴ (half the
peak by step 100), batch 512 × 1024, 400,000 steps. Weight decay not recorded here.

## The predictions

**Statistic.** Per head, the attractive share of the OV core's eigenvalue energy (`c9_u2.attractive_fraction`, 0.5
for a random head); per seed and tag, the median over the 144 heads; "the minimum" is over the tags 10 to 16,000.

| id | statement | h0 | falsifier | prior (Claude's) |
|---|---|---|---|---|
| **P-OV1, the turn** | on at least 4 of the 5 seeds the median share is in [0.4, 0.6] at step 0 and ≤ 0.25 at some tag ≤ 16,000 | GPT-2 small differs from Pythia at the same shape (160m): the median stays above 0.25 | fewer than 4 seeds | 0.55 |
| **P-OV2, every depth** | at its minimum tag, on at least 4 of 5 seeds, at least 9 of the 12 layers have a median share ≤ 0.25 | it is a last-layer effect, as in the 4-layer toy | fewer than 4 seeds | 0.6 given P-OV1 |
| **P-OV3, it is partly undone** | on at least 4 of 5 seeds the median at 16,000 exceeds the minimum by ≥ 0.1 | the turn lasts | fewer than 4 seeds | 0.6 given P-OV1 |
| **P-OV4, before induction** | on at least 4 of 5 seeds the tag where the median share first falls halfway from its step-0 value to its minimum is no later than induction's half-rise (top head's score) | the order found on Pythia 410m does not carry | fewer than 4 seeds | 0.65 given P-OV1; **needs forward passes** (CPU) |

A refusal (no record, records of two codes, a registered entry that does not name the reader's fingerprint) scores
nothing. **A seed still falling at 16,000 does not hold P-OV3**: that is h0, "the turn lasts" (the first draft
refused the entry there, which turned its clearest h0 outcome into no score; `/challenge-pr` on #498, finding 3).
The case is live: CRFM's batch is ≈ 0.5M tokens against Pythia's ≈ 2.1M, so tag 16,000 is about Pythia step 4,000
in tokens, and its warmup is longer (4,000 logarithmic steps against 1,430).

**Null and gate.** P-OV1–3 are thresholds on a share whose random value is 0.5: each seed's step-0 median is the
null and is part of P-OV1. **The reader exists, unrun on real records:** `trackC_writeup/x19e_read.py` (P-OV1–3),
pushed 2026-12-30 before any GPT-2 record was opened. It refuses unless the registry holds an active P-OV entry whose
`instrument` names the reader's fingerprint (`python -m trackC_writeup.x19e_read sha`), and it scores only the
active entries. Its tests (`tests/test_x19e_read.py`) plant records: a turn to 0.05 with a 0.2 recovery reads
holds on all three; a flat 0.5 reads does not hold; a turn without recovery fails P-OV3; a turn still falling at the
last tag holds P-OV1 and does not hold P-OV3; two codes refuse; the registry is parsed for real (no entry, a
withdrawn or superseded entry, another fingerprint). P-OV4 still needs a producer (forward passes). No `tools.design_preflight` report: fixed
thresholds on five seeds, no resampling distribution; say so again at the freeze, with a "Tried before the freeze:"
line.

**What would make it matter.** P-OV1 and P-OV2 failing together would say that "OV maps turn repulsive in training"
is not a property of the shape (GPT-2 small differs from Pythia-160m there), but of the recipe or the data, and X19's next question into which ingredient of the recipe does it
(X19t's toy says data statistics are enough, in a last layer). All four holding would be the project's first
registered prediction about the turn.

## Registry text, ready to paste (the user's edit)

Each entry needs: the statement above verbatim; `h0` and `falsifier` as above; `instrument`
"`c9_u2` weights records on the five CRFM GPT-2 small seeds, `data/trackC/c9/2026-11-26-u2a/weights`, read by
`trackC_writeup/x19e_read.py` (pushed before the records were opened), fingerprint <the output of
`python -m trackC_writeup.x19e_read sha` at registration>" (the reader refuses an entry without it); `phase` "C"
(`tools/check_registry.py` `PHASE_VALUES`); `experiment` "X19e"; `gate` empty (no p-value: thresholds on five
seeds; a `gate` must resolve to `module:function`), with the planted-record tests and the records' single code hash
named in `notes`; `cost` "CPU minutes (P-OV4: about 1 h)"; `relevance` a number (as the other entries', e.g. 0.4),
its reason ("whether the OV turn is general") in `notes`. **`tools/check_registry.py`'s `ID_PATTERN` has no `P-OV`
family yet**: registering extends it in the same commit (after CodeRabbit on #498).

## Choices that are yours

1. **Register which of the four?** Recommended: P-OV1, P-OV2, P-OV3 (free); P-OV4 only if the forward passes are
   worth an hour.
2. **Accept the partial peek** (first-step medians seen in logs by an earlier session) or hold this target as
   exploratory. A turn that needs hundreds of steps would not show in the first ones, but that is an argument, not a
   record.
3. **Thresholds** (0.25, 4 of 5, 9 of 12, 0.1): placed by Claude without any GPT-2 reading. 0.25 is `x19t3`'s
   TURN. What the same rules give on Pythia-160m, read 12-30 from C10 U1's records (already read data, ten seeds;
   its grid, so the least is at 1000 on all):

   | rule | Pythia-160m | margin |
   |---|---|---|
   | P-OV1: start in [0.4, 0.6], least ≤ 0.25 | start 0.49–0.50, least 0.020–0.027: 10 of 10 | wide |
   | P-OV2: ≥ 9 of 12 layers ≤ 0.25 at the least | 10–11 of 12: 10 of 10 | one or two layers |
   | P-OV3: recovery ≥ 0.1, at Pythia 4000 (GPT-2's 16,000 in tokens) | 0.08–0.13: about 7 of 10 (seeds 2, 7, 9 under) | none: the bar sits on 160m's values |
   | P-OV3 at Pythia 8000 | 0.16–0.27: 10 of 10 | |

   So at the token-matched end, P-OV3's 0.1 would be close to a coin flip on 160m itself; matching by steps instead
   (16,000 is past both models' turn) would make it easy. A lower bar, or reading GPT-2 at the tag matched by tokens
   or by steps, is yours to fix before registering.

   **Proposed bar (Claude's, 2026-12-31, on the user's "Propose a fixed bar"; nothing registered, no GPT-2 record
   opened).** The same rule on all three Pythia sizes, ten seeds each, C10 U1's records (already read; median over
   every head; the least is at 1000 on all 30 runs). Recovery = median at the tag minus the least:

   | size | at 4000 (GPT-2's 16,000 in tokens) | as a share of the drop (start − least) | at 16,000 (matched in steps) |
   |---|---|---|---|
   | 70m | 0.061–0.163 | 0.73–1.16 | 0.075–0.223 |
   | 160m | **0.081–0.134** | **0.17–0.28** | 0.248–0.391 |
   | 410m | **0.000–0.003** | **0.00–0.01** | 0.051–0.098 |

   What this shows first: **at the token-matched end, recovery depends on size inside Pythia's recipe** (410m has
   not begun it). So a P-OV3 miss on GPT-2 would say "slower than 160m", not "the turn lasts". Matching by steps does
   not help: 0.1 there sits just above 410m's 0.05–0.10.

   | option | 160m | 410m | 70m | margin on 160m |
   |---|---|---|---|---|
   | as drafted: ≥ 0.1 at 16,000 | 7 of 10 | 0 | 9 of 10 | none |
   | **A (recommended): ≥ 0.1 × (step-0 median − least)** | 10 of 10 | 0 of 10 | 10 of 10 | least 0.17 against 0.1 (1.7×) |
   | B: ≥ 0.05 absolute | 10 of 10 | 0 of 10 | 10 of 10 | least 0.081 against 0.05 (1.6×) |

   (70m fails P-OV1, least 0.32–0.42, so its column shows only where the bar falls.) A and B give the same word on
   all 30 Pythia runs. A is recommended because it scales with the turn's depth: if
   GPT-2's turn is shallower than 160m's (as 70m's is), a fixed 0.05 is a larger share of a smaller drop. Its cost:
   P-OV3 then reads "partly undone, relative to its own depth" (given P-OV1, the drop is ≥ ≈ 0.15, so the bar is
   ≥ ≈ 0.015 absolute; tag-to-tag wobble on 410m's late tags is ≤ 0.003). Either needs one line in
   `x19e_read.py` (`RECOVERY`, line 37 and the comparison at line 99) and its tests, made before registering, so the
   registered fingerprint is the changed reader's. The statement would read: "on at least 4 of 5 seeds the median at
   16,000 exceeds the minimum by at least a tenth of the fall from step 0 to the minimum". The h0 stays "the turn
   lasts"; the page should add that on Pythia-410m it lasts at this token count too.

   **Caveat on both options** (`/challenge-pr` on #498, second pass). The least is a minimum over tags, so on a noisy
   curve it sits low and the recovery reads high by about the noise. On Pythia the late-tag wobble (≤ 0.003) is a
   fifth of A's smallest possible bar (≈ 0.015). GPT-2's wobble is unread and must stay so before registering. Under
   A, a shallow drop gives a small bar that noise alone could cross. Two guards, either one line in the reader: take
   the least as the median of the three lowest tags, or add a floor (A's bar, but never under 0.03). Claude would add
   the floor to A; the choice is yours with the bar.

## What it cannot show

Why the turn happens, or what it is for. GPT-2 small is one other family, not "other models".
