<!-- trackS_subspace/design-S4p.md -->
# Track S — design: S4′, the toys re-designed

**Proposed 2026-12-05** (U0). Opened on Blocked 223 (a), taken on the user's "keep working"
(theirs to overrule). Row: `docs/ROADMAP.md` §7a S4′. Scan: `trackS_subspace/lit-S4p.md` (adds
to `lit-S4.md`). Math: `tools/math_checks/s4p_shortformer_split.py` (facts 1–3 pass). Tier 1:
S4′ registers nothing and scores nothing. **Frozen 2026-12-10 05:15 (Blocked 224, the user's):**
D1–D4 (a), D5 (b), D6–D7 (a), and U1's (i) read against 8.84 (not 8.52), with "Before the freeze"'s
proposals (v), the run's own grid and the smallest seen dose taken as written. Nothing in this file had been read on a trained toy at the freeze.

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
| **Tu4** | as Tu2 at depth 4 | plain, Hapax, random mask | 3 each | Q1′, Q2′, Qc′ |
| **Tt4** | one attention block (with its LN) applied 4 times; embedding, unembedding, final LN untied | plain | 2 | Q5′ |

Recipe (L2's `training.yaml`, read): AdamW lr 1e-3, wd 0.05, β (0.9, 0.999), clip 1.0, constant,
no warmup, batch 32 × 1024, fp32. Data: `timaeus/dsir-pile-10m` (16.6 GB, public; the L-series'
`pile13m` is private), in `georgeyw/TinyStories-tokenizer-5k`, one shuffled stream per data seed,
the same stream for every arm of a seed. Seeds: model seed s, data seed s, s ∈ {0, 1, 2}. The
Hapax mask is 2511.05743's Eq. 3 (drop the loss at j if some earlier i has
(x_{i−1}, x_i) = (x_{j−1}, x_j)), and its masked share on our tokens is recorded beside the
paper's 31.7 %. **The random mask** (added after `/challenge-pr` on #465, finding 2) drops the loss
at each position independently with probability equal to Hapax's measured share on the same
stream (seed s), so it removes as much training signal as Hapax does, but not copying's in
particular. It keeps Q2′ from crediting a move that only less gradient would cause.

**Stability rule (fixed here, before any training; on every run since #465, finding 5).** R3–R6
lost held-out loss from about 2100 at this LR. Every run's held-out loss (the `trackA/a3` val
corpus, as S4 U1) is logged at each checkpoint. A run whose loss rises more than 5 % above its
running minimum before step 20,000 is **unstable**: it is kept, labelled, and read as
description only, and it does not enter Q2′. If 2 or more of one arm's seeds are unstable, that
arm is retrained once at lr 3e-4 (the only change; Tu4's three losses together, so they stay
comparable), from the reserve, on the record. A second failure stops that arm, and U2 reports it.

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
  last step reads 0.08 on random tokens (0.458 on repeated text; peak 0.193 on random tokens),
  so roles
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

**Grid steps** are positions on the run's own checkpoint grid (the L-series grid: every step 1–26,
`s4.LOG_GRID`, every 300); a gap "in grid steps" is a difference of positions, and the training
step of each date is recorded beside (#465, finding 7).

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

**Separated** (arms X, Y; per transition; 3 seeds a side): all 3 of X's rises lie on the same side
of all 3 of Y's, **and** the gap between the nearest pair exceeds the larger of the two arms' seed
ranges (in grid steps). Hapax's rise **moves because copying's gradient is gone** iff Hapax is
separated from plain **and** from the random mask, on the same side of both. If Hapax is separated
from plain but not from the random mask, the reading is "moved, not beyond less signal". The
random mask against plain is reported beside. Otherwise the reading is "not moved beyond the seed
spread". A transition needs all 9 rises read (stable runs only), or it is "not asked", with the
count. Transition 0 is expected to refuse its gate (S4 U2), so on depth 4 the askable
transitions are at most 1–3. If none is askable, Q2′ reads "not asked", and that reason meets the
exit.

**First, the precondition** (revised after #465, finding 3; a peak, not a tail): Q2′ is asked only
if Hapax suppresses induction on our toy. On R2 the prefix score peaks at 0.193 and has decayed to
about 0.08 by the last step, so the last steps measure decay and depend on run length. The
statistic is therefore each seed's **peak** P_ind = max m₃ of the prefix-matching score, and the
precondition is that every Hapax seed's P_ind is below every plain seed's and below every random
mask seed's. If not, Q2′ reads "Hapax does not suppress induction on this toy", and no
transition is compared.

## Qc′, content or position (D4)

On Tu4 (seed 0; seeds 1–2 beside), at four steps fixed by the arm's own induction rise r_ind
(the grid steps nearest r_ind/2, r_ind, 2 r_ind and the last), B7's read on the 64 items, kept
pairs typed by offset (self o = 0, prev o = 1, other) as B7′ (c). For each kept pair (i, k at
l, k′ at l + 1 with o′ = o), the next head's **positional pattern** A^P_{l+1} = softmax_j over the
causal row of P_ij = p_i M p_jᵀ + b_Q W_Kᵀ p_jᵀ (math check fact 2; it does not depend on the input,
fact 3), and its **content pattern** A^C_{l+1} = softmax_j of C_ij = h_i M h_jᵀ + b_Q W_Kᵀ h_jᵀ
(input-dependent). Each kept pair falls in one cell of a **2 × 2 table**: P picks k′ (argmax_j
A^P = k′) or not, and C picks k′ or not, giving **position only**, **content only**, **both**,
**neither** (revised after `/challenge-pr` on #465, finding 1).

**Why the table and not P alone.** One M acts on both h and p, so a head that matches tokens by
identity also prefers itself through position. The reviewer checked this on R2's W_pos at 75000:
a pure content-identity M's positional pattern peaks at self on 63 % of rows, against under 1 %
by chance. "P picks k′" alone would therefore lean toward "positional".

**Reading, per class and step:** over the **separable** pairs (position only + content only),
the positional fraction f_P, with the delete-one-item jackknife interval. The class is
"positional" when the interval is above 0.8, "content" when it is below 0.2, and "mixed"
otherwise. All four cells' shares are reported beside. **If fewer than 50 pairs are separable,
or "both" holds more than ½ of the class's pairs, the class reads "not separable on this toy"**:
P and C agree on most kept partners, so this instrument cannot tell content from position there.
That is a recorded reason, and it meets the exit.

**Gate (before the read), with two plants.** Each replaces one Tu4 head's score at layer l + 1 in
the forward pass, and both run at the last step:
(i) **positional**: s_ij = P_ij only, from that head's own M. Its kept pairs must read
position-only or both on ≥ 0.95, and position-only on ≥ 0.5 of the separable pairs.
(ii) **content**: s_ij = C_ij only. Its kept pairs must read content-only or both on ≥ 0.95, and
content-only on ≥ 0.5 of the separable pairs.
Both must pass. The fresh inits' table is reported beside, with no bar.

What this cannot say (fence): argmax agreement is not a decomposition of the pattern (softmax is not
additive, math check "does not show"); the cross term X is reported apart and not called either.

## Q5′ on Tt4

Q1′'s rule on Tt4's transitions (the same block 4 times); induction's date; Hapax not run on the
tied arm. If induction never forms (on both seeds the prefix-matching score's rule reads "no
rise", or its peak P_ind stays below twice the fresh inits' largest head), that is the reading
(2601.09588 names the risk). The planted negative sector (S4's Q5) is D6.

## Units and budget (D6)

| unit | what | done when |
|---|---|---|
| **U0** (this) | scan, design, math check | Blocked 224 decided |
| **U1**, the harness | the trainer (`trackS_subspace/s4p_train.py`, through `core/train_guard.py`); data streamed and tokenized, token count recorded; θ on Tu4 (50 timed steps after 10 discarded); **the harness's known answer** (data-independent since #465, finding 6): (i) a fresh init's step-0 loss within 2 % of ln 5000 + 0.8²/2 = 8.84 (corrected 2026-12-06, before the freeze: the init's logits have std 0.8, `tools/math_checks/s4p_init_loss.py`); (ii) the init law matches `s4.toy_init` (per-tensor std within 5 %); (iii) 100 steps re-run from the same seed reproduce the losses to 1e-5; (iv) Tu2's induction rises within a factor 2 of R2's 14146. Tu2's held-out loss against R2's is **beside**, not a stop, since the data differ; **the gate's dry run on R2** at every grid step (post hoc: R2's V was read in S4; labelled so, dates not quoted as findings), **a go / no-go** (#465, finding 4): go iff R2's transition-1 rise is *read*, i.e. its gate passes at the step before the rise. Otherwise the per-transition instrument has not worked end to end on any toy, and training does not start | (i)–(iv) pass and the dry run goes; or the miss is reported and the trained arms stop |
| **U2**, the arms | Tu4 (plain, Hapax, random mask) × 3 seeds, Tt4 × 2; Q1′, Q2′, Q5′ read; the previous-token / self / induction order on the dense grid beside (`lit-S4p.md` Parked 1) | each arm and transition carries a read date or a refusal |
| **U3**, Qc′ | the sink check, B7's read on Tu4, the positional split and its gate | Qc′'s reading per class and step, or its gate's refusal |
| close-out | writing | one page |

**Budget: 4 units** (U1, U2, U3, close-out) after U0, **plus one reserve** for a failed gate or
known answer, spent only on the record. GPU: 12 runs (Tu2 1, Tu4 9, Tt4 2). U1 measures θ before
U2 starts (a rough guess, not measured: 1–2 h a run on the 3080, so 12–24 GPU-h). At the budget
S4′ closes at what it has. **If U3 runs over, D5's atlas is dropped first and carried**: it is
the only part of U3 no question here needs (#465, open question 3).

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

## Decisions (Blocked 224, the user's; decided 2026-12-10: every row as recommended)

| | options | recommended |
|---|---|---|
| D1 the instrument | (a) the per-transition drop rate, gated at the cells its dates rest on (above); (b) (a) plus the per-transition centred count (needs a τ per cell, as C2's); (c) a continuous statistic (each transition's median relative ΔE₁ with an interval), no count | **(a)**: it is S4 U2's own diagnosis turned into the instrument, and the gate sits exactly where a date is read; (b) doubles the gate work for a count C2 gated only on 410m; (c) has no saturation problem but no planted control fixed yet |
| D2 the arms | (a) Tu2 ×1; Tu4 plain, Hapax and random mask, ×3 each; Tt4 ×2 (12 runs); (a′) as (a) without the random mask (9 runs; Q2′ could not then tell copying's gradient from less signal); (b) as (a) at depth 6 (more middle transitions, R6's degeneration risk); (c) (a) without Tt4 (Q5′ carried) | **(a)**: depth 4 gives two middle transitions and B7's ≥ 3 layers; 3 seeds a side is the least that gives Q2′ a range; the random mask is what lets a move be credited to copying |
| D3 recipe and data | (a) L2's recipe on `dsir-pile-10m`, the stability rule above; (b) lr 3e-4 from the start; (c) a cosine schedule (Pythia-like) | **(a)**: Tu2 can then be checked against R2, and the rule handles R3–R6's failure mode if it recurs |
| D4 Qc′ | (a) the positional-pattern split (above); (b) random-token inputs instead of text (keeps identity matches, removes content regularity); (c) both | **(a)**: exact on Shortformer (math check), one forward pass per checkpoint; (b) does not separate a token attending to itself by identity from by position |
| D5 S1's atlas on the toys (the user's 2026-10-18 direction: forces on shared subspaces) | (a) carried, not in S4′; (b) in U3 as description (S1's mean projector and R1′ on Tu4 at the four Qc′ steps; whether the previous-token head's write space sits in the induction head's key space beyond Haar) | **(b)**: weights only, CPU minutes, and it is the direction's question on a known circuit; no gate claimed (S1's effect side was uncalibrated on 410m) |
| D6 the planted negative sector (S4 Q5) | (a) carried; (b) in U3 on Tt4 | **(a)**: Q5′ first has to show Tt4 forms induction at all |
| D7 budget | (a) 4 units after U0 + 1 reserve; (b) 3 units (U2 and U3 merged) | **(a)** |

## Worth challenging

- **Training at all.** S4's design leaned on released toys to avoid training; S4′ trains 12 runs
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

## Revised after #465

`/challenge-pr` on #465: accept with changes. All seven findings were taken before the freeze
(Blocked 224); the replies are on the PR.

1. Qc′ by P alone leaned toward "positional": one M acts on content and position, so an identity
   head also prefers itself through position (63 % self on R2's W_pos, against under 1 %). Now a
   2 × 2 table (P, C), read over the separable pairs, with "not separable" when "both" holds more
   than half the pairs; the gate gains a planted content head.
2. Q2′ could credit less training signal to copying. A random-mask arm is added at Hapax's
   measured share (3 runs; 12 in all).
3. The precondition's "plateau" was a decayed tail (R2: peak 0.193, last 0.08). It is now each
   seed's peak; the same for Q5′.
4. The R2 dry run decided nothing. It is now a go / no-go before any training.
5. The stability rule watched one run. It now watches every run; an unstable run is description
   only.
6. The known answer could stop training for a data reason (held-out loss within 5 % of R2's on
   other data). It is now data-independent (init loss, init law, reproducibility, induction within
   2×), with the held-out loss beside.
7. Nit: R2's repeated-text score is 0.458, not 0.48. "Grid steps" is now defined.

Open questions answered in the text: Q2′'s askable transitions are at most 1–3 (transition 0 is
expected to refuse), and none askable is a recorded "not asked". A class with mostly "both" reads
"not separable on this toy". If U3 runs over, D5's atlas goes first.

## Before the freeze: U1's harness built, one correction (2026-12-06)

Still **not frozen**: Blocked 224 is the user's. On "continue from state, work for 3hrs" Claude
built U1's harness pieces that train nothing (`s4p.py` the per-transition gate and R2's dry run,
`s4p_data.py` the token pool, `s4p_train.py` the trainer), so that the go / no-go and the
known answers (i)–(iii) can be read before the decision; no arm is trained until 224 is decided.

**One correction proposed for the freeze, measured, no trained toy read.** U1's (i) said a fresh init's
loss is within 2 % of ln 5000 = 8.52. `s4.toy_init` reads 8.82–8.83 (seeds 0–2, depths 2 and 4),
and R2's own step-1 checkpoint 8.833: the final LN gives unit mean-square rows and W_U's columns
have std 0.8/√d, so the logits have std 0.8 and the expected loss is ln V + σ²/2 = 8.84
(`tools/math_checks/s4p_init_loss.py`). Proposed: (i) reads against 8.84 (edited in U1's row above), the 2 % band unchanged; the user's to reject at 224.

**Read from R2's files** (fixing what "L2's recipe" means in code, `s4p_train.py`):
one AdamW group over all 26 parameters with weight decay 0.05 (R2's stored optimizer), eps 1e-8;
L2's tokenizer equals `georgeyw/TinyStories-tokenizer-5k` (vocab and merges equal; the files
differ only in an explicit `ignore_merges: false`). The data file's text field is `contents`.

**After `/challenge-pr` on #466 (accept with changes), for 224.** Proposed, not frozen:
(v) a known answer that exercises the training path before any arm is trained (R2's trained
weights through `fwd_train` and its backward against `s4.toy_forward`; it passes,
`status-S.md` "S4′ unit 1a"); the go / no-go is read on the run's own checkpoint grid, as
"grid steps" are defined above, not on S4's thinned grid; each read date carries its smallest seen
dose beside the layer's own displacement (plant B's dose unit). **For D1:** on R2's transition 1
plant B at dose 1 turns 0.79–1.00 of the open units wherever any are open, and on transition 0 at
most 0.017. So per transition the positive control is either always seen or never, and on a
turnable transition the gate reduces to "≥ 20 units open" and the null. It does not say whether a
drop the size of the real rise would have been seen.

## Amended 2026-12-17, post hoc (Blocked 234 (b), 235 (b), 236 (c), the user's; written before S4′ U3)

Post hoc: each change below was chosen after seeing Tu4's U2 runs (`status-S.md`). Decisions verbatim in
`docs/state_log.md` "Decided 2026-12-17 09:33"; written here after #487's review (finding 3), so a U3 session reads
them in the design.

- **Induction's "no rise" floor (234 (b)).** Induction's date (the prefix-matching score, Q5′ and Qc′) reads "no
  rise" if P_ind < **2 × the fresh inits' largest head** on that score (≈ 0.011 on Tu4; Q5′'s other clause), not
  0.1. The transitions' drop-rate floor (Q1′, "P < 0.1") is unchanged. **Every reading is reported under both
  floors**: the new floor's is the reading, and 0.1's sits beside it (the user's 12-17, on #487's review). On the U2 runs the
  new floor turns plain s0 (0.066), random s0 (0.072) and random s1 (0.068) into rises; Hapax (0.0066–0.0069)
  stays "no rise", so Q2′'s precondition is unchanged.
- **Stability on each arm's own objective (235 (b)).** A run is stable or not on its own training objective: Hapax
  on its kept targets, plain and the random mask on plain held-out loss. On U2, Hapax s0 is unstable (7.1 %) and s1
  stable (2.4 %); s2 is not yet read on its own objective (`s4p_u2_heldout.py --all`, CPU minutes), and U3 reads it
  first.
- **Q2′ as description on the read rises (236 (c)).** The frozen rule's reading, "not asked" on every transition,
  stays on the record. Beside it, Q2′'s comparison is described on the rises that were read. A run with "no rise" is
  reported both ways, side by side: as **missing** (the pair dropped) and as **censored later than all** (placed
  after every read rise). Nothing here is a registered or frozen reading.

## Amended 2026-12-18 06:35, post hoc twice (Blocked 245 (b), the user's): U3b, the gate's positional plant sharpened

**Why.** U3's gate refused on all three seeds because plant (i), a head scored by its positional part P alone, never
forms a B7 partner: P's softmax rows top out at 0.13–0.25 (B7 condenses a row above 0.5), so the plant has no kept pairs
to type (`status-S.md` "S4′ unit 3"). Post hoc twice: after U3's gate refusal, and after U3's QUICK check and tables
printed every class "content". Spent from S4′'s reserve unit, on the user's record (245 (b)).

**The change (plant (i) only).** The planted head's score is τ · P / √e instead of P / √e. Plant (ii), the bars
(cover 0.95, main 0.5), MIN_SEP 50, the planted layers 1–3, the items, B7 and B7′'s sink rule are unchanged; plant (ii)'s
checks are U3's, read from its `gate.json` (same code, `501366e68a7d`). **τ is fixed per planted head from the weights
alone**, before any planted pass: P depends on positions only (math check fact 3), so τ cannot see the data. τ is the
smallest of 1, 2, 4, …, 4096 at which the median over rows i = 16 … n − 1 (B7's ROW_FROM) of the row's top softmax
weight of τ · P_i,≤i / √e is ≥ **0.8** (placed: well clear of B7's 0.5, so the plant condenses on most rows), with n the
run's longest item. A head that does not reach 0.8 at 4096 is "not condensable" and not evaluable. The argmax of a row,
which types the table, does not depend on τ > 0, so the plant still asks the frozen question: does the pipeline type a
head that is positional by construction as "position only or both".

**What it can and cannot say.** If every seed's sharpened plant passes, U3's tables (already seen: every class
"content" on every seed and step) become Qc′'s reading, with this amendment and both post hoc steps named beside it. A
sharp positional head may send most rows to one key (position 0 or self) and trip B7′'s sink rule; then it has no pairs
and the gate refuses again, which is the recorded answer. **Known answers:** K2 (the planted pattern equals softmax of
τ · P / √e, 1e-12) and the τ rule's own check (the recorded median top at the chosen τ ≥ 0.8, at τ / 2 < 0.8).
Code `trackS_subspace/s4p_u3b.py` (imports `s4p_u3.py` unchanged); output `Mets_hdd_storage/s4p/u3/2026-12-18/<run>/gate_tau.json`.

**Lean (before output).** The sharpened plant passes on all three seeds 60 %; refuses on sinks 25 %; refuses on the
bars 15 %.

**Preflight (argued, not run).** No `tools.design_preflight` report: the gate has no null band. Its effect side is the
plant itself, and τ is set so that the plant cannot be invisible for flatness, the failure U3 met. What is not
covered is the sink rule (above); it is reported per head.

**Note 07:00 (2026-12-18, after U3b's output; `/challenge-pr` round 2 on #488, finding 1).** The Qc′ gate, as frozen
on 12-10 and kept here, cannot fail once a plant is evaluable: a planted head's kept partner is its own score's argmax,
so a P plant has no content-only pairs and a C plant no position-only pairs (35 of 35 scored P plants, cover and share
1.0). The gate tests that the pipeline finds partners, not that the table separates position from content. Blocked 247.

## U3c, proposed 2026-12-18 08:07 (Blocked 247 (c), the user's: "a graded plant, new unit"; not frozen)

**A graded plant cannot fail either, so it is not proposed as asked.** The table types a kept partner k′ by whether
argmax P and argmax C equal it. A planted head scored by P + c·C has partner argmax(P + c·C), so its table is a
deterministic function of the same two argmaxes: as c grows, f_P falls from 1 to 0 by construction, and no setting of c
can make the gate disagree with the plant. Like the pure plants, it would check the code (no swapped labels, a sound
causal mask and sink rule), which the pure plants already do.

**What can fail, and answers the open confound** (`/challenge-pr` round 2, finding 3: "content" is the residual-stream
term, which may carry earlier heads' positional choices). On this attention-only toy the next head's key-side input is
h_j = LN(x_j), with x_j = the token's embedding e_j plus the earlier attention layers' writes a_j. Split the content
term on the key side by source, C_ij = h_i M (s_j e_j)ᵀ + h_i M (s_j a_j)ᵀ (s_j the LN scale, centring folded in; LN's
bias β gives a row-constant part, which no argmax sees; an exact identity checked to 1e-10): **C_emb** (token identity) and **C_wr** (what earlier heads wrote). For each kept
pair the content picks of U3's table are re-typed by which part's argmax picks k′.

| decision | options | recommend |
|---|---|---|
| U3c | (a) none: record Qc′ as described (247 (a)); (b) **the source split** above, as description on U3's steps and seeds (≈ 15 GPU-min; a planted check that can fail: a head scored by C_emb alone must read "embedding" on ≥ 0.95, and one scored by C_wr alone must read "written" on ≥ 0.95, **and on unplanted heads the two parts must disagree on ≥ 10 % of content pairs**, or the split cannot separate them and refuses); (c) the graded plant as asked (a code check only) | **(b)** |

If (b): "previous-token pairs picked by content" splits into "by token identity" and "by what an earlier head wrote", and
the second is where an earlier head's positional choice would sit.

**Frozen 2026-12-18 09:13 by the user (Blocked 249 (b), "Source split of C", in session).** Fixed before any U3c
output, at 09:15; nothing below changes what (b) computes:

- *Correction to the proposal's table.* A head scored by C_emb alone has its partner at argmax C_emb by construction,
  so "reads embedding on ≥ 0.95" **cannot fail either** (the 247 / 249 argument). The plants run as a **code check**
  (labels not swapped, the split wired to the right head): every head of layers 1–3, both kinds, seed 0's last step;
  a planted head with ≥ 50 kept pairs must have its own part pick k on ≥ 0.95 of them, and an evaluable failure
  refuses (a bug). **The check that can fail is the disagreement rule** (below).
- *Split.* h = LN(x), x = e + a (e the token's embedding row, a = x − e every earlier layer's write, b_O included):
  h = w⊙(e − ē)/σ + w⊙(a − ā)/σ + β, σ the full stream's. C_emb_ij = h_i M h_E,jᵀ + u·h_E,j, C_wr likewise with h_W
  (u = W_K b_Q); C − C_emb − C_wr is constant along each row (**K3**: its spread along j ≤ 1e-9 × C's scale, every
  item, head and step, else refuse).
- *Pairs.* U3's kept pairs (entering heads, h*, sinks, rows), unchanged; **K4**: the pass reproduces U3's recorded
  per-item P/C table at every step exactly, else refuse. Typed: the pairs whose C picks k (U3's con_only + both),
  by whether C_emb's and C_wr's argmaxes (U3's allowed keys) equal k: emb_only, wr_only, both, neither.
- *Reading* per class (self, prev, other), pooled over layer pairs, per step, U3's machinery: f_W = wr_only /
  (emb_only + wr_only), delete-one-item jackknife; **"written"** if the interval's lower edge > 0.8, **"embedding"** if
  its upper edge < 0.2, "mixed" otherwise; "not separable" under U3's rules (< 50 separable, both > ½).
- *Disagreement rule (can refuse).* Per run and step, pooled over classes and layer pairs: (emb_only + wr_only) ≥ 0.10
  of the content pairs, else every class at that step reads **"not separable by source"**.
- *Where.* Tu4 plain s0 (the reading), s1 and s2 beside, at U3's amended-floor steps (`steps.json`), U3's 64 val
  items. Description, tier 1; Qc′ stays description (247). GPU, float64, alone on the card (LESSONS 3).
- *Lean, before output:* self "embedding" (55 %); prev "written" (50 %); other "mixed" (45 %); the disagreement rule
  passes at every step (70 %).
- *Preflight* (`design_preflight`, argued): the instrument is U3's (tested, recorded); the new parts are the split
  (K3, an identity) and the typing (pure tests on planted matrices), and K4 ties the pass to U3's records.
