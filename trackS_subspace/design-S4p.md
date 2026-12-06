<!-- trackS_subspace/design-S4p.md -->
# Track S — design: S4′, the toys re-designed

**Proposed 2026-12-05** (U0). Opened on Blocked 223 (a), taken on the user's "keep working"
(theirs to overrule). Row: `docs/ROADMAP.md` §7a S4′. Scan: `trackS_subspace/lit-S4p.md` (adds
to `lit-S4.md`). Math: `tools/math_checks/s4p_shortformer_split.py` (facts 1–3 pass). Tier 1:
S4′ registers nothing and scores nothing. **Not frozen:** the choices in "Decisions" below are
Blocked 224, the user's. Nothing in this file has been read on a trained toy, because none exists.

## Where S4 left the toys (what this starts from)

S4 closed before its exit (`status-S.md` "S4 on one page"). On R2 (`timaeus/L2`, 2 layers, one
seed), V is the count of layer-to-layer transitions where E₁ falls, pooled over transitions. It
cannot be gated at its plateau. Layer 0's transition raises E₁ steeply from init on, so plant B
at dose ≤ 1 never turns it. Layer 1's transition already drops on 56 of 58 units at V's plateau,
so there is nothing left to turn. A pooled count on a 2-layer toy therefore mixes one transition
that is never turnable with one that is saturated. R3–R6 lose held-out loss from about step 2100
(cause unknown), so no released deeper toy is healthy. Tu, Tt and the planted negative sector
were never trained. B7′ (c′) added one question for toys: a self pair kept across depth above the
next head's offset profile, is that content, or two heads sharing a positional preference?

## What S4′ answers (fixed here)

| # | question | from |
|---|---|---|
| Q1′ | **A toy instrument that passes its positive control at the steps it dates.** Per transition t, the drop rate D_t(s) (share of units where E₁ falls across t at step s), gated at the very cells a date rests on. On a depth-4 toy, which transitions rise and fall over training, and when, against induction's rise? | ROADMAP S4′ done-when; S4 U2 Parked 6 |
| Q2′ | **The causal arm, per transition.** With Hapax's mask (copying's gradient removed), does a transition's rise move against the plain arm by more than the seed spread? | S4's Q2; C2's F2 |
| Q5′ | **The tied arm.** One block shared across 4 layers: do Q1′'s transitions rise at all, and does induction form? | S4's Q5 (D3 (a)) |
| Qc′ | **Self pairs: content or position?** On the untied depth-4 toy, B7's partner persistence; for each kept self (and previous-token) pair, does the next head's **positional pattern** alone put its partner at that offset? | B7′ (c′), carried |

Q3 (the warmup) is not asked: the toys have no warmup, so a date there cannot be the warmup's
(S4's fence still holds: that does not separate Pythia's). Q4 (S1's atlas) is D5.

## The arms (D2, D3)

| arm | config | loss | seeds | role |
|---|---|---|---|---|
| **Tu2** | L2's config and recipe exactly (2 layers, d 256, 8 × 32, Shortformer, vocab 5k, ctx 1024), our data | plain | 1 | the harness's known answer against R2 |
| **Tu4** | as Tu2 at depth 4 | plain, Hapax | 3 each | Q1′, Q2′, Qc′ |
| **Tt4** | one attention block (with its LN) applied 4 times; embedding, unembedding, final LN untied | plain | 2 | Q5′ |

Recipe (L2's `training.yaml`, read): AdamW lr 1e-3, wd 0.05, β (0.9, 0.999), clip 1.0, constant,
no warmup, batch 32 × 1024, fp32. Data: `timaeus/dsir-pile-10m` (16.6 GB, public; the L-series'
`pile13m` is private), in `georgeyw/TinyStories-tokenizer-5k`, one shuffled stream per data seed,
the same stream for every arm of a seed. Seeds: model seed s, data seed s, s ∈ {0, 1, 2}. The
Hapax mask is 2511.05743's Eq. 3 (drop the loss at j if some earlier i has
(x_{i−1}, x_i) = (x_{j−1}, x_j)), and its masked share on our tokens is recorded beside the
paper's 31.7 %.

**Stability rule (fixed here, before any training).** R3–R6 lost held-out loss from about 2100 at
this LR. If Tu4 seed 0's held-out loss (the `trackA/a3` val corpus, as S4 U1) rises more than 5 %
above its running minimum before step 20,000, every depth-4 arm is retrained at lr 3e-4 (the only
change), and the first run is kept and labelled as a failure. A second failure stops the trained
arms, and U2 reports it.

**Length and checkpoints.** Each run goes to 75,000 steps if U1's measured θ gives ≤ 2.5 h a run,
else to 40,000 (≥ 2.8 × R2's induction date, 14146). Checkpoints follow the L-series' grid (every
step 1–26, the log grid `s4.LOG_GRID`, every 300), weights only, about 6 GB a run, under
`WDS_500/Mets_hdd_storage` (cap 250 GB, the user's).

## Instruments (reused unless named)

- **E₁ per layer** on unit-normed token states (`s4.toy_forward`'s states), C2's definition. A
  **unit** is one (item, transition). D_t(s) = (units with E₁ falling by more than
  `REL_TOL` = 1e-3 relative across t) / (units read). Transitions of a depth-L toy: t = 0 … L − 1
  (resid_pre of layer t → resid_pre of t + 1; the last into resid_post).
- **Prompts:** the library's `val`, k = 64 (`core.library.load("val", 64)`, `library_hash`
  recorded), retokenized; items over the ¼ single-token share or the 1024 context are beside
  (S4 U2's rule). 58 items read on R2's tokenizer.
- **Plant B and the null** as S4 U2 (`s4.b_units`: token-independent spread on the later state,
  doses 0.01 … 1; the null is 3 fresh inits of the arm's config, seeds 0–2).
- **Induction** (`s4.induction_scores`): prefix-matching on repeated random tokens (max over
  heads), previous-token score and ICL score beside. The scores are small on these toys: R2's
  last step reads 0.08 on random tokens (0.48 on repeated text; `s4.induction_scores`), so roles
  are **relative, not absolute**. At the step read, a head is **previous-token**, **induction** or
  **self** (mean attention at offset 0 on the same probe, added to `_probe`) if its score is the
  top of its layer's 8 heads for that role and above the largest value of that score over the
  3 fresh inits' heads. Each role's top score is recorded beside.
- **B7's partner persistence** (`trackB_circuit/b7_activity.py`): each head against the next
  layer's best-matched head, N0 and the offset-profile null as B7′ (c′)
  (`trackB_circuit/b7pcp_position.py`); the second-sink check first (B7′'s rule, `b7p_sink`).

## The per-transition gate (Q1′; D1)

A cell is (arm, seed, transition t, step s). **Gated** iff all three hold:

1. **open:** at least 20 units not already dropping at s;
2. **seen:** plant B at some dose ≤ 1 turns ≥ 0.4 of the open units;
3. **null:** on the 3 fresh inits, D_t ≤ 0.05.

**The date and where it is gated.** m₃ is D_t's running median of 3 over grid steps (at the ends,
of the 2 there are); P = max m₃. The **rise** is the first grid step with m₃ ≥ P/2; it reads
"no rise" if P < 0.1 or the rise is the first grid step. The **fall** is the first grid step after
argmax m₃ with m₃ < P/2 ("no fall" if none). A rise is **read** only if the cell at the grid step
just before it is gated (a drop planted there would have been seen); a fall only if the cell at the
fall's own step is gated. Otherwise the date is recorded as "refused by its gate" with the failing
condition. Layer 0's transition is expected to refuse on condition 2 (S4 U2); that is a reading,
not a defect.

**Induction's date** is the same rule on the prefix-matching score (no gate; S4's rule). The
reading per arm and transition: rise and fall against induction's rise, in grid steps, per seed,
and their order.

## Q2′'s rule (fixed here)

Per transition, with 3 seeds a side: Hapax's rise **moves** iff all 3 Hapax rises lie on the same
side of all 3 plain rises **and** the gap between the nearest pair exceeds the larger of the two
arms' seed ranges (in grid steps). Otherwise "not moved beyond the seed spread". A transition
needs all 6 rises read; else "not asked" with the count. **First, the precondition:** Q2′ is
asked only if Hapax suppresses induction on our toy: every Hapax seed's prefix-matching plateau
(the median over the last 3 grid steps) is below every plain seed's. If not, Q2′ reads "Hapax does
not suppress induction on this toy", and no transition is compared.

## Qc′, content or position (D4)

On Tu4 (seed 0; seeds 1–2 beside), at four steps fixed by the arm's own induction rise r_ind
(the grid steps nearest r_ind/2, r_ind, 2 r_ind and the last), B7's read on the 64 items, kept
pairs typed by offset (self o = 0, prev o = 1, other) as B7′ (c). For each kept pair (i, k at
l, k′ at l + 1 with o′ = o), the next head's **positional pattern** A^P_{l+1} = softmax_j over the
causal row of P_ij = p_i M p_jᵀ + b_Q W_Kᵀ p_jᵀ (math check fact 2; it does not depend on the input,
fact 3). The pair is **positional** if argmax_j A^P_{l+1}(i, ·) = k′, else **content-moved**. Per
class and step: the positional share, with the delete-one-item jackknife interval.

Reading: "self's persistence is positional" when the positional share's interval is above 0.8;
"content-moved" when below 0.5; else "mixed". The same for prev. **Gate (before the read):** on
the fresh inits (no learned position) and on a toy with one head's W_Q, W_K replaced by a pure
offset-0 positional head (planted: Q, K act on p only), the share reads ≥ 0.95 on the planted head's
pairs and the fresh inits' kept pairs are reported (no pass bar: B7's instrument may keep few).

What this cannot say (fence): argmax agreement is not a decomposition of the pattern (softmax is not
additive, math check "does not show"); the cross term X is reported apart and not called either.

## Q5′ on Tt4

Q1′'s rule on Tt4's transitions (the same block 4 times); induction's date; Hapax not run on the
tied arm. If induction never forms (on both seeds the prefix-matching score's rule reads "no
rise", or its plateau stays below twice the fresh inits' largest head), that is the reading
(2601.09588 names the risk). The planted negative sector (S4's Q5) is D6.

## Units and budget (D6)

| unit | what | done when |
|---|---|---|
| **U0** (this) | scan, design, math check | Blocked 224 decided |
| **U1**, the harness | the trainer (`trackS_subspace/s4p_train.py`, through `core/train_guard.py`); data streamed and tokenized, token count recorded; θ on Tu4 (50 timed steps after 10 discarded); **Tu2's known answer against R2**: induction rises within a factor 2 of R2's 14146, and the held-out loss at 14146 within 5 % of R2's (the `a3` val corpus); **the gate's dry run on R2** at every grid step (post hoc on R2: its V was read in S4; labelled so, dates not quoted as findings) | the known answer passes, or the miss is reported and the trained arms stop |
| **U2**, the arms | Tu4 (plain, Hapax) × 3 seeds, Tt4 × 2; Q1′, Q2′, Q5′ read; the previous-token / self / induction order on the dense grid beside (`lit-S4p.md` Parked 1) | each arm and transition carries a read date or a refusal |
| **U3**, Qc′ | the sink check, B7's read on Tu4, the positional split and its gate | Qc′'s reading per class and step, or its gate's refusal |
| close-out | writing | one page |

**Budget: 4 units** (U1, U2, U3, close-out) after U0, **plus one reserve** for a failed gate or
known answer, spent only on the record. GPU: about 10 runs; U1 measures θ before U2 starts
(rough guess, not measured: 1–2 h a run on the 3080, so 10–20 GPU-h). At the budget S4′ closes at
what it has.

**Exit:** every Tu4 and Tt4 transition carries a rise and a fall that are each read or refused by
the gate, with induction's rise beside; Q2′ read under its rule or "not asked" with the reason;
Qc′ read, or refused by its gate; or, for each, a recorded reason it cannot be read. The ROADMAP
done-when ("a toy instrument whose positive control passes at the steps it dates, or a recorded
reason none can on toys") is met by Q1′ alone.

## Fences (written before any output)

- **A toy's answer.** Attention-only, Shortformer, vocab 5k, constant LR, our data: a date here
  says what such a model does, not what Pythia does. Shortformer keeps position out of the residual
  stream, which 410m (rotary) does not, so Qc′'s answer is about a toy whose position enters only
  through Q and K.
- **Tu2 is not R2.** Different data (`dsir-pile-10m` against private `pile13m`). The known answer
  checks the harness, not a replication.
- **Hapax weakens induction, it does not remove it** (2511.05743). Q2′'s precondition reads this.
- **R2 is read again only as the gate's dry run.** Its counts were seen in S4 (U1b, U2), so any S4′
  number on R2 is post hoc.
- **Roles are patterns.** A head named previous-token by its score may not carry the function
  (2606.09607); no ablation is run.
- **Three seeds are a spread, not a noise model.** Q2′'s rule says "beyond the seed range", not a
  test.

## Decisions (Blocked 224, the user's)

| | options | recommended |
|---|---|---|
| D1 the instrument | (a) the per-transition drop rate, gated at the cells its dates rest on (above); (b) (a) plus the per-transition centred count (needs a τ per cell, as C2's); (c) a continuous statistic (each transition's median relative ΔE₁ with an interval), no count | **(a)**: it is S4 U2's own diagnosis turned into the instrument, and the gate sits exactly where a date is read; (b) doubles the gate work for a count C2 gated only on 410m; (c) has no saturation problem but no planted control fixed yet |
| D2 the arms | (a) Tu2 ×1, Tu4 plain and Hapax ×3, Tt4 ×2 (10 runs); (b) as (a) at depth 6 (more middle transitions, R6's degeneration risk); (c) (a) without Tt4 (Q5′ carried) | **(a)**: depth 4 gives two middle transitions and B7's ≥ 3 layers; 3 seeds a side is the least that gives Q2′ a range |
| D3 recipe and data | (a) L2's recipe on `dsir-pile-10m`, the stability rule above; (b) lr 3e-4 from the start; (c) a cosine schedule (Pythia-like) | **(a)**: Tu2 can then be checked against R2, and the rule handles R3–R6's failure mode if it recurs |
| D4 Qc′ | (a) the positional-pattern split (above); (b) random-token inputs instead of text (keeps identity matches, removes content regularity); (c) both | **(a)**: exact on Shortformer (math check), one forward pass per checkpoint; (b) does not separate a token attending to itself by identity from by position |
| D5 S1's atlas on the toys (the user's 2026-10-18 direction: forces on shared subspaces) | (a) carried, not in S4′; (b) in U3 as description (S1's mean projector and R1′ on Tu4 at the four Qc′ steps; whether the previous-token head's write space sits in the induction head's key space beyond Haar) | **(b)**: weights only, CPU minutes, and it is the direction's question on a known circuit; no gate claimed (S1's effect side was uncalibrated on 410m) |
| D6 the planted negative sector (S4 Q5) | (a) carried; (b) in U3 on Tt4 | **(a)**: Q5′ first has to show Tt4 forms induction at all |
| D7 budget | (a) 4 units after U0 + 1 reserve; (b) 3 units (U2 and U3 merged) | **(a)** |

## Worth challenging

- **Training at all.** S4's design leaned on released toys to avoid training; S4′ trains 10 runs
  because no released depth ≥ 3 toy is healthy. The alternative is the per-transition rule on R2
  alone (post hoc, one seed, 2 transitions, one of them never turnable).
- **The gate at the step before a rise.** It asks whether a drop would have been seen just before
  D_t rose; it does not ask whether the rise's own size is beyond the null at the rise. A rise from
  0 to P on a gated cell is read; the fresh inits' D_t ≤ 0.05 is the only null.
- **Q2′'s rule with 3 seeds.** "All three on one side and a gap above both ranges" is strict; a real
  move of one grid step would read "not moved". The alternative, a permutation over 6 seeds, has 20
  orderings and its smallest p is 0.1.
- **Roles by rank against the fresh inits.** The first draft used an absolute 0.5, which would have
  named no induction head on R2 (0.08 at its last step). The relative rule names one head per layer
  and role whenever any head beats the inits, so it can name a weak head; its score is beside.
- **"No rise" when P < 0.1.** A transition whose drop rate never reaches 0.1 is "no rise". The bar
  is fixed without data; on R2 layer 1's rate went from 0 to about 1 (S4 U2).
- **Hapax on a 5k vocabulary.** The bigram mask's share will differ from 31.7 %; the precondition
  catches a mask that does not suppress, not one that masks too much.
