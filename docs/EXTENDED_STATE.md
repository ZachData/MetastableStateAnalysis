# Extended state: the queue behind `STATE.md`

**Created 2026-12-12 at the user's request.** No length cap (`STATE.md` has one, 8800 bytes; this file has none).
`STATE.md` says what is true now and what is next *this week*. This file is everything after that: the things
that matter but are third or fourth in line, the ideas that need planning before they are work, and the old
decisions that are waiting on the user and no longer need to sit in `STATE.md`'s first screen.

## How the files divide the work

| File | Holds | Rule |
|---|---|---|
| `STATE.md` | what is true now; what is being worked on or will be within about a week | capped; overwritten, never appended |
| **this file** | the queue beyond that week; planning notes; old waiting decisions; parked discoveries worth keeping | uncapped; add and reorder freely |
| `docs/ROADMAP.md` | the plan: tracks, why each exists, §10 decisions | the *why*; this file is the *when and in what order* |
| `docs/state_log.md` | `STATE.md`'s old text, verbatim | history; grep, never read whole |
| `LESSONS.md` | what went wrong and why a rule exists | |
| `<thread>/status-N.md`, `handoff-N.md` | a thread's numbers and its own Parked items | an item that outlives its thread gets a row here |

**Promotion.** An item moves up to `STATE.md`'s "Next" when it will start within about a week, and its row here
becomes a pointer ("in STATE"). When a unit closes, its Parked items come back here, one row each, with the
three things `CLAUDE.md` asks (why, cost, which decision it could change). An item leaves STATE for here when
it stops being this week's.

**Row shape.** `ID` · what · the decision it could change · cost · blocked on · where the detail is. A row that
cannot say which decision it could change is a note, and goes in §6.

**Order inside a tier is the proposed order**, cheapest-and-most-decisive first. The user reorders; Claude
proposes and does not freeze a design that a Blocked item reserves (`LESSONS.md`, the delegation rule).

## 1 · Next, once something frees up (candidates for STATE's "Next")

**Order.** X4 and X5 come first once their Blocked decisions (234, 233) are made, as STATE's "Next" says; X2 and X3 are what can start without a decision, so they run while those wait.

| ID | What | Decision it could change | Cost | Blocked on | Where |
|---|---|---|---|---|---|
| X1 | **Done 2026-12-13: C8′ (s3f)** "graded" (items only; one foreign state; the loss overshoot stays ≈ 0.9 of E's): a foreign state of A0's own age lets 0.19 of E's excess through (XA's 0.09) | | | | `trackC_writeup/status-C.md` "C8′ (s3f)" |
| X1b | **Done 2026-12-14: C8′ (s3g)** (taken on `continue`, the user to confirm): a second matched foreign state (SEED_F 4) reads **"keeps"**, S 2.93 = 0.59 of E's (XF 0.19, XA 0.09); XG − XF +1.96 [1.76, 2.18]; the loss overshoot is the same in both; so "any foreign state removes ≈ 80 %" is false | | | | `trackC_writeup/status-C.md` "C8′ (s3g)" |
| X1c | **Done 2026-12-18: C8′ (s3h)** (250, frozen by the user): a third rebuilt state (order seed 5) reads **"keeps"**, S 3.17 = 0.63 of E's (robust); its carried-direction cosine (0.37, written before the arms) predicted [0.46, 0.97]: **"rank broken"**. Neither closeness measure orders the four states; Parked (i) m against v on H, (ii) a fifth state, both the user's | | | | `status-C.md` "C8′ (s3h)" |
| X1d | **Done 2026-12-20: C8′ (s3w)** ((s3h) Parked (i), 251 (b)): F/H's spread is **"mostly in their first moment"**, share_m 0.86 [0.82, 0.90] (F/G's 0.72); I −0.80, not additive; with H's m in place its v adds ≈ 0 (−0.09 [−0.25, +0.06]). (s3h) Parked (ii) runs as **C8′ (s3i)** (251 (c), 12-20) | | | | `status-C.md` "C8′ (s3w)" |
| X1e | **Done 2026-12-20: C8′ (s3i)** ((s3h) Parked (ii), 251 (c)): a fourth rebuilt state reads **"graded"** (S_I 1.64 = 0.33 of E's, robust), so the four states **"split"** (0.19, 0.33, 0.59, 0.63: two low, two high); neither closeness measure orders them. **Parked, the user's:** what in m sets the amount (a design first). **Carried to X1f** (run as C8′ (s3x) Stage 1, "none orders", 12-20 16:46); picked again in the 20:35 queue from this row's stale text; **nothing to run 12-21** (any new candidate needs held-out rebuilds, which 257 (a) rules out; `LESSONS.md` 1) | | | | `status-C.md` "C8′ (s3i)" |
| X1f | **Done 2026-12-20: C8′ (s3x) Stage 1** (255 (b), frozen with \|ρ\| ≥ 0.9): **"none orders"** (largest \|ρ\| over six 0.49, K2; K1, K3 +0.26; the v-only λmax(D_X H) −0.26). Stage 2 not proposed; **the C8′ foreign-state line closes at "a spread nothing measured predicts"**. Beside: 0.94–0.96 of every carried step's ‖d‖² is in embeddings/unembedding/LayerNorms | | | | `status-C.md` "C8′ (s3x)" |
| X2 | **Done 2026-12-13: C5 M1x**: "β = 1 only" on all ten seeds (k = 1 share 0.38–0.47 at β 3.5, 0.79–0.83 at β 1); break 512 on all ten at β 3.5 and 5; LN1 = raw; the centred cloud's drops are k ≥ 3 terms | | | | `trackC_writeup/status-C.md` "C5 M1x on one page" |
| X3 | **Done 2026-12-13: C5 M1n**: raw "second order" (3 of 3 seeds), centred "beyond second order" (3 of 3) | | | | `trackC_writeup/status-C.md` "C5 M1n" |
| X3b | **Done 2026-12-13: C5 M1l**: the centred cloud's k ≥ 3 *drop* is carried by pairs of tokens with the same id (share 1.02–1.04; null 0.02); this is a split of one cloud's drop, not of the Gaussian-matched excess (X3d reads that) | | | | `status-C.md` "C5 M1l" |
| X3c | **Done 2026-12-13: C5 M1d**: the raw break survives one token per id (19 of 20 date readings); the centred count's date and most of its excess do not (β 1: V → 0; centred 1000 E_D 0.82–0.91 → 0.12–0.18) | | | | `status-C.md` "C5 M1d" |
| X3d | **Done 2026-12-13: C5 M1r**: with the same-id pairs masked out of the full cloud's moments (and null) the centred excess is gone (E_D −0.04 … +0.01 at 1000) | | | | `status-C.md` "C5 M1r" |
| X3e | **Done 2026-12-13: C5 M1e**: the dedup residual falls to 0.06–0.07 when the full cloud's centring is kept; size and position controls keep 0.80–0.91 (placed bar, no interval: "not separated" from other effects of centring) | | | | `status-C.md` "C5 M1e" |
| X3h | **Done 2026-12-13: C5 M1t**: M1l's pair split on 70m and 160m: "repeated tokens" on every cell (same-id share 0.84–1.02 on 70m raw, 1.04–1.07 centred, 0.53 on 160m raw) | | | | `status-C.md` "C5 M1t" |
| X3i | **Done 2026-12-13: C5 M1u**: identical tokens part, measured: the centred same-id cosine falls 1 → 0.4–0.85 in the first ≈ 6 layers, more by step 4000; farther pairs and more frequent tokens part more. **Parked:** which sublayer carries the fall (attention or MLP) | | | | `status-C.md` "C5 M1u" |
| X3j | **Done 2026-12-13: C5 M1v**: attention starts the separation of identical tokens (0.73–0.93 at t = 6), the MLPs of layers 6–22 write 0.74–0.85 of the last pre-norm separation at steps ≤ 1000 ("both" at 4000, 143000); an accounting. **Parked:** a causal version (patch the pair's attention outputs at layers 3–5) | | | | `status-C.md` "C5 M1v" |
| X3k | **Done 2026-12-13: C5 M1w**: a group-mean patch: forcing same-id tokens' attention outputs equal (a group mean over all members: acausal) at layers 0–5 removes 0.74–0.91 of the parting at steps 512–1000 (0.46–0.48 at 4000), at layers 0–2 only 0.07–0.28 (prefix patches); MLP outputs forced equal before layer 12 do little. **Parked → X3l (C5 M1y): the causal, windowed version** | | | | `status-C.md` "C5 M1w" |
| X3r | **Done 2026-12-13: C5 M1ae**: the raw drops at 1000 are MLP-written (0-indexed layers 6–11 mostly); at 512 attention and MLP each ≈ the whole fall and cancel in part; the centred drops are early and attention-written; the open scan is row X3s | | | | `status-C.md` "C5 M1ae" |
| X3q | **Done 2026-12-13: C5 M1ad**: the same-id patches remove most of the *centred* cloud's falling (summed size 0.83–0.92 at 512, placebo 0.13–0.19; the count of drops falls at 512, not at 1000 β 3.5) and not the *raw* cloud's (counts unchanged): the raw break is not carried mainly by identical tokens at the steps and windows tested; open items are rows X3s and X3t | | | | `status-C.md` "C5 M1ad" |
| X3p | **Done 2026-12-13: C5 M1ac**: still unparted at step 256 (centred 0.986–0.990), parted at 512; "with or after the break" (F 0.065–0.088); done as X3q (C5 M1ad: M1y's patch at 512 against the energy break's drops) | | | | `status-C.md` "C5 M1ac" |
| X3o | **Done 2026-12-13: C5 M1ab**: identical tokens do not part at init or through step 128 (centred G^24 0.987–0.993), the fall (0.82–0.85) is between 128 and 512; "mostly learned"; not X3g; parked: the onset's date (taken as X3p) | | | | `status-C.md` "C5 M1ab" |
| X3n | **Done 2026-12-13: C5 M1aa**: eight placebo draws and the edit size; step-4000 attention placebo 0.10–0.21 (not a lucky draw), edits 1.25–1.44× the real's on half the tokens; parked: an edit-and-count-matched placebo (≈ 3 GPU-min) | | | | `status-C.md` "C5 M1aa" |
| X3m | **Done 2026-12-13: C5 M1z**: a placebo for M1y's patch; attention windows not local at step 4000 (placebo 0.14–0.31), local at 512–1000; M [6, 24) local everywhere; parked: a placebo for M1y's other windows | | | | `status-C.md` "C5 M1z" |
| X3l | **Done 2026-12-13: C5 M1y**: a causal windowed patch: attention differences at layers 3–5 alone are needed for 0.71–0.83 of the parting (steps 512–1000), MLP differences at layers 6–23 for 0.72–0.88; a chain; the C5 mechanism chain closes (`status-C.md` "C5 on one page"), X3g carried to the user | | | | `status-C.md` "C5 M1y" |
| X3s | **Done 2026-12-20: C5 M1af**: "does not remove them" on every MLP window at 1000 (raw); beside, all-token mean ablation of MLPs 6–11 moves falling deeper at 1000 (net 0.08–0.35) (`status-C.md` "C5 M1af on one page"). Was: **A window scan of C5 M1y's patch on the *raw* drops, 0-indexed layers 6–23** (from C5 M1ae's Parked): do the MLPs of 0-indexed layers 6–11 cause the raw break at 1000? | whether the raw energy break (the paper's statement) is MLP-caused, which C5 M1ae only describes | ≈ 5 GPU-min | the user's: the C5 chain is closed with a written stop (`status-C.md` "C5 on one page"; `/challenge-pr` rounds 5–6) | `status-C.md` "C5 M1ae" |
| X3t | **Done 2026-12-20: C5 M1ag**: "draw-dependent", the matched placebo gives 0.24–0.52 of R at 4000 (`status-C.md` "C5 M1ag on one page"). Was: **An edit-and-count-matched placebo for C5 M1y's step-4000 attention windows** (from C5 M1aa's Parked) | whether M1y's step-4000 attention rows are the same-id tokens' difference or collateral | ≈ 3 GPU-min | the user's: same stop | `status-C.md` "C5 M1aa" |
| X3g | **Done 2026-12-18: C5 X3g**: "less than baseline" on all six read cells (centred R_24 0.24–0.28 at 512, 0.64–0.65 at 4000); step 0 reads 0.07, so the parting grows toward an unrelated context's and stays below it: not more than generic context dependence; no arm reaches 1.25 | | | | `status-C.md` "C5 X3g on one page" |
| X3f | **Done 2026-12-13: C5 M1s**: the chain on 160m and 70m: the centred readings carry over; 70m's raw date moves under dedup (5–6 of 10 seeds) and its raw excess (0.28–0.72) is masked to below the null; one pair-class split (C5 M1l on 70m raw) parked | | | | `status-C.md` "C5 M1s" |
| X4 | **Done 2026-12-18: S4′ U3, U3b and close-out (S4′ closed at its exit)**: U3's gate refused (the positional plant never condensed); U3b (245 (b)) sharpened it by τ from the weights and it passes on all 3 seeds, so the rule outputs "content" for every class, step and seed (post hoc twice), but the gate cannot fail once a plant is evaluable, so it is description (247); **U3c (249 (b)): the content pick is the written term** (f_W ≥ 0.991; C_emb ≤ 0.18 of C's row range). Floors, Q2′ described (nothing beyond seed spread), D5 (K-composition in weights) | | | | `trackS_subspace/status-S.md` "S4′ on one page" |
| X5 | **Done 2026-12-15: C10 U3** (233 frozen by the user): the all-heads flip breaks the model (v1 NLL +4.2–6.1 nats), so copying "lost" and V "lower" are not specific; the four members' flip lowers copying by 1.0–1.9 %; 143000 refused (hook wiring 5.15e-4) | | | | `trackC_writeup/status-C.md` "C10 U3 on one page" |
| X5b | **Done 2026-12-15: C10 X5b**: the hook is wired right at 143000 (float64 1.5e-12; the refusal was float32 rounding); there the all-heads flip is no worse than size-matched random edits, and the members' flip "survives" (G −0.1 %) | | | | `status-C.md` "C10 X5b" |
| X5c | **Done 2026-12-15 as C10 U4**: the flip costs copying beyond its controls, the mirror does not beyond its own (no direct sign contrast; the flip specific in 13 / 9 / 12 of 24 layers at 1000 / 4000 / 143000, the mirror at chance); X19c's replacement goes in layers 7–12 early, 1–9 at 143000 | | | | `status-C.md` "C10 U4" |
| X5d | **Done 2026-12-15 by X5b**: S2's 143000 cells stand as wired (the gap is float32 rounding, 4.8e-6 on G) | | | | `trackS_subspace/status-S.md` "Corrections received" |

**X19 · Why the OV turn happens** (the user's question, 2026-12-15 evening: "why are these negative eigenvalues being implemented, and what is the optimizer trying to do?"). Lead hypothesis H1, "subtracting the context", and its rivals: §6 below. Order: X19a first (CPU, files on disk); X19b when the GPU is free; X19c after U4's read; X19d and X19e are larger and the user's to open. Each row is tier 1 until X19e registers something. **Thread closed at its 5-unit budget 2026-12-16** (`status-C.md` "X19 on one page"); the open rows below need the user to open a unit or a budget.

| ID | What | Decision it could change | Cost | Blocked on | Where |
|---|---|---|---|---|---|
| X19a | **Done 2026-12-16**: H1 as written gets 1 of 3 (shape "partial", ρ −0.30; the token mean "no more than a random direction"; recovery "not tracked", within-layer r −0.20), so it is not X19c's lead; post hoc, the turned heads map the cloud's **top principal direction** against itself (p 0.0–0.015 at 512–1000, both sizes), possibly generic to any learned repulsion (#485 review 1) | | | | `status-C.md` "X19a on one page" |
| X19a′ | **Done 2026-12-17 (X19′)**: "a data subspace, as variance alone gives" (the qualifier compares labels only; beside, D −0.003 looks like a flat span, not variance's −0.078): on 410m at 1000 PCs 1–10 and single tokens are targeted alike, PC 1 not special; at 512 PC 1 leads slightly; nothing targeted at 2000 | | | | `status-C.md` "X19a′ on one page" |
| X19a″ | **Done 2026-12-17 (X19′)**: "a repulsive field": E2_sym 0.21 [0.20, 0.22] at 1000 (init 0.50); η 0.875, below the init's 0.97 (inherited, not built) | | | | `status-C.md` "X19a″ on one page" |
| X19a‴ | **Done 2026-12-18 (opened by the user, 250's answer): "uniform span"** on 10 of 10 seeds of 410m at 1000 (λ 0.00–0.09 of the way from a span plant to the variance plant, by cosine; gate 10 of 10; beside, post hoc, the against-strength 0.09–0.22, a ≈ 10 % tilt). X19c: nearer a uniform projection on the data's span, not exactly flat. Parked: how far the span reaches (PCs 11–50), the user's | | | | `status-C.md` "X19a‴ on one page" |
| X19a⁗ | **Done 2026-12-19 (the user's 15:46 pick, Blocked 251 (a)): "reaches 50"** on 10 of 10 seeds at 1000, fading on per-prompt PCs (0.90, 0.79, 0.67, 0.60 over PCs 11–50; ≈ 0.5 by 51–100), above a sharp rank-50 edge planted in a shared basis (round 4: "no edge" withdrawn, a fade is what any edge looks like here). For X19c the weighting decides k: variance-weighted, PCs 1–10 carry 50 %, 1–50 carry 88 % | | | | `status-C.md` "X19a⁗ on one page" |
| X19b | **Done 2026-12-16: "H1's sign", which every hypothesis predicts at 512–1000 (#485 review 2)** (the difference of a pair's attention writes at layers 3–6 leans slightly against the difference of their contexts at 256–4000, 3 of 3 seeds, median pair cosine ≈ −0.05; the pair's accumulated states still lean toward their own contexts), **not specific to identical tokens** (a different-id pair reads −0.04), fades rather than flips by 143000 | | | | `status-C.md` "X19b on one page" |
| X19c | **Done 2026-12-21: refused at its gate** (random-span nulls of the same rank and strength return 0.84–0.86 of the flip's NLL, beyond the planted half-undo's 0.79); as computed without it "replaced" (the data's top-50 span returns 0.915 at 1000, beyond all nulls; 0.67 within them at 4000); the nulls share ≈ 39 % of the span; at k = 10 the span beats every null (0.41 against ≤ 0.28); the attractive sign −0.23: **at k = 50 the sign carries most of the return, the span shows at k = 10**. **Parked:** nulls outside the span matched on data energy, an isotropic arm, a dose curve (Blocked 258, the user's). Below, the row as it was: **Design frozen by the user 2026-12-20 16:15 as recommended (`design-X19c.md`, Blocked 254): next after (s3x) Stage 1.** **(2026-12-16: X19a does not carry H1's prefix-mean subtraction as the lead; a top-PC subtraction only if X19a′ shows PC 1 beats PCs 2–k)** **Undo by replacement, not deletion**: flip the repulsive eigenvalues *and* add back a parameter-free replacement of matched strength (which family: **the user's design; after X19a′ (2026-12-17, "a data subspace") the frozen map says a top-k whitening, the post hoc profile a uniform span projection (X19a‴ would read it)**; not the prefix-mean subtraction X19a rejected: CodeRabbit on #485 round 3), in the layers U4 finds carry the damage; the share of the flip's NLL loss that comes back is how much of the turn H1 explains (the user's "undo it completely to prove nothing else is going on") | whether the turn is understood (residual loss = what is not) | a design, ≈ 1–2 GPU-h | after U4's read | `status-C.md` "C10 U3", "C10 X5b" |
| X19d | **Opened 2026-12-23, the 70m pilot running (in STATE)** (`trackC_writeup/design-X19d.md`; ROADMAP §8 C11; 160m still yours, ≈ 5 GPU-days). **The training counterfactual**: 160m (70m's turn is shallow) trained with OV kept non-repulsive (PSD symmetric part, or a penalty on negative real eigenvalues); what the optimizer builds instead (MLP centring? embedding isotropy?), whether induction forms, the loss cost | what the turn is *for* (the goal, read off its substitute) | GPU-days; a phase-sized design | the user (a ROADMAP candidate first) | ROADMAP §8 when promoted |
| X19e | **Predictive power off the exploration rungs**: freeze X19a–b's predictions and register them before looking at an unseen model (Pythia-1b, or another family with public checkpoints) | whether the account predicts, not only describes | a design + forward passes | the user (registry) | `claims/registry.json` when registered |
| X19f | **Done 2026-12-17 as read on 240 (a): "not linked at 256"**: every state's step pushes toward the turn ((f1), and (f2) r 0.74 with where heads turn), but 288's excess-removing m pushes further than A0's own ((f3) "the other way") | whether the optimizer-artifact rival (H2) and the turn are one event | CPU, minutes | — | `status-C.md` "X19f" |
| X19g | **Done 2026-12-16: "after"**: the members' specific share of copying peaks at 8000 (−2.9 %, three of four members above E2 0.5) and is gone by 16000 ("survives"), after their median E2 passed 0.25 at 4000 | | | | `status-C.md` "X19g on one page" |
| X19g′ | **Done 2026-12-17 (X19′)**: "one head's": the 8000 share is `L7H8`'s (−3.2 %, joint −2.9 %; the four add up), the member that never turns back; `L8H6` adds at 4000 | | | | `status-C.md` "X19g′ on one page" |
| X19g″ | **Done 2026-12-19: "neither (attends: dup)"**: `L7H8` is a **repeated-bigram head** (probe attention to i − 96 0.92–0.95 from 4000, 0.38 at 2000, 0.02 at 1000; a shuffled probe and the text split show it matches the token with its predecessor, not the token alone: #489 round 1), its direct write neutral on its token's own logit (S± ≤ 0.002, median rank near chance); the positive control `L12H12` grows suppressive (S− 0.084) but under the placed bar | | | | `status-C.md` "X19g″ on one page" |
| X19g‴ | **done 2026-12-19: "not `L7H8`'s"** (the user's 15:46 pick; `design-X19g3.md`): a first-member copy of `L7H8`'s output leaves C5's same-id parting where it was (R ≤ 0.006 at 2000–8000); layer 7 carries 0.06–0.09, led by `L7H2` | C5's parting has no `L7H8` writer | 1 GPU-min | — | `status-C.md` "X19g‴ on one page" |
| X19h | **Done 2026-12-19: "same window"** (by the frozen earliest tie; "apart" by the latest, #489 round 2): the IOI floor (0.42 [0.37, 0.47] at 1000, below chance; arXiv 2610.04119's replicated on our set) lies inside the OV turn's plateau (median E2 0.0 at 1000–3000); E2 is not copying, so a co-location only; beside, the 17 copying heads turn back first (less repulsive than random sets from 3000, p ≤ 0.006) as IOI recovers (0.72 → 0.92 at 3000–5000), the suppressor `L12H12` stays at E2 0 | | | | `status-C.md` "X19h on one page" |
| X19h′ | **done 2026-12-19: "inside" for both sets** (the user's pick of 15:43; `design-X19hp.md`): the copying heads' (and 17 floor-selected heads') OV flipped fully attractive at 3000–5000 moves IOI no more than same-size random edits or the flip on other same-layer heads (N2 edits 1.4–2× more; post hoc, size-matched, the floor set at 4000 lowers IOI) | H4 stays a co-location at recovery | 7 GPU-min | — | `status-C.md` "X19h′ on one page" |
| X19h order | **done 2026-12-19 (the user's 15:46 pick; beside, description):** both orders share the floor (shared mean ld −0.23 at 1000, −0.20 at 2000); at 2000 a first-name preference (+0.35) is added, splitting accuracy 0.54 / 0.35, and it flips to a second-name preference at 3000–7000 (round 4 rewrite) | two effects in the floor window | CPU s | — | `status-C.md` "X19h on one page", order beside |
| X19h″ | **Done 2026-12-20: "not shown"** (all 8 cells inside; beside, post hoc: above all 40 size-matched other-head draws in 7 of 8 cells, mid same-head draws; `status-C.md` "X19h″ on one page"). Was: **After X19h′** (Parked): the flip at the floor itself (1000, 2000) against a size-matched N2 (round 3); a turn-sized edit (the turn undone at its own size, or one part of the spectrum) on IOI; a set selected by the paper's ablation criterion; seed 1 | whether any OV-sign edit reaches IOI | ≈ 15 GPU-min | the user's (a further causal arm; X19h′ read "inside") | `status-C.md` "X19h′ on one page" |

**X20 · The rotational (antisymmetric) part of OV** (the user's 2026-12-17 question, added on their word: "test them whenever we're free next"). Per head M = O_h V_h = S + A, with S = (M + Mᵀ)/2 and A = (M − Mᵀ)/2. Every Track C statistic reads S. E2 classes eigenvalues by the sign of Re λ (|Im λ| is only a weight); E2_sym is S's; ρ's numerator is tr S, with A only in the norm; X19f's g = dρ is likewise; C10 U3's flip holds |Im λ| fixed. Phase 2b's one rotation test was withdrawn as a Gram-invariance identity (`p2b_imaginary/math-2b.md` §3); its §3.4 tests never ran; Phase 7 writes `rotational_channel: "absent"` (P6-R2 waits on `p7_io.rotational_channel_from_blocks`); the φ question (`p6_subspace/lit-6.md` §4.1, `p8_scale_ladder/design-8.md`) is unanswered. **Order: X20a first (CPU, weights only; it can run beside a GPU unit), then X20b–c, X20d once the GPU is free; X20e needs X20a's sympy check.** It opens as a thread with a design page (design-X20, not yet written: an exit condition, a unit budget, a calibration gate on a planted rotation and a planted null) before any output.

| ID | What | Decision it could change | Cost | Blocked on | Where |
|---|---|---|---|---|---|
| X20a | **Done 2026-12-17: "the antisymmetric part is not rotation; it is transport between subspaces, built toward re-read"** (410m, turned heads at 1000): the spectrum's rotation share 0.064 (init 0.48); 84 % of a head's write lands outside the subspace it reads (ω 0.156, chance 0.0625, +0.095 from init). Post hoc: inside its read block the map becomes nearly normal (η_in 0.51 → 0.20). The identity 1 − 2φ = (1 − η)(1 − 2ρ) makes ‖A‖/‖M‖ a function of η and ρ | | | | `status-C.md` "X20a on one page"; `design-X20.md`; page https://claude.ai/artifact/N6bz8YP1robXBBFPwQ7AHh |
| X20b | **Dropped 2026-12-17 (identity)**: ‖S‖² ± ‖A‖² = ‖M‖², Re Σλ², so the update's S/A energy split is the norm's and the spectrum's dynamics, already traced by C10 U1, X19a and X19a″ | | | | `status-C.md` "X20a on one page" |
| X20c | **Not opened (X20a's rule)**: the rotation share is "small" (0.064), so few rotation planes carry energy | | | | `design-X20.md` |
| X20d | **Done 2026-12-17: "both"** at 1000 and 4000, unequal: dropping the transport block costs the four 7d members' copying 49 % / 65 % (damage-matched, moved less than controls); dropping the re-read block (every eigenvalue) 0.6 % / 1.0 % (size-matched controls that moved less) | which block the forward pass needs for copying | ≈ 5 GPU-min | X20 closes at its close-out (3rd unit) | `status-C.md` "X20d on one page"; `design-X20.md` |
| X20e | **Done 2026-12-18 (X21): "comparable"** at 1000 (A's part of the linearised pair rate 0.69 of S's on the four 7d members; 410m seed 0, 7 v1 prompts), but generic: 0.59 at step 0, the layers' other heads 0.56–0.79. Beside (post hoc, after `/challenge-pr` on #488): on same-id pairs' distance rate A moves them apart from 512 on (≈ 0 at step 0), S closes them at 512–1000 | | | | `status-C.md` "X21 X20e on one page"; `design-X21.md` |
| X20f | **Done 2026-12-18 (X21): refused, its rule mixes units** (246 D5 (b), the user's; the rule's output "mixed" at 1000 and 4000): keys/queries receive more than a random write, values not more, at 1000, as the layers' other heads' transport does (not specific; L5H2's keys excepted). Parked (i): a causal key-read ablation, waits with X20g | | | | `status-C.md` "X21 X20f on one page"; `design-X21.md` |
| X20g | **Done 2026-12-18 (X21; frozen by the user, 246): the rule outputs "both"** at 1000 (V below matched controls for either block), **refused on V (248 (a): its gate's V null bar failed, 3 of 5; 20 extra draws later read it as chance)**; on the parting (null passes) the transport block's removal lowers it at 512–4000; V and G replicate X20d's records exactly | | | | `status-C.md` "X21 X20g on one page", "X21 on one page" |

## 2 · Two to four weeks out, cheapest first

| ID | What | Decision it could change | Cost | Blocked on | Where |
|---|---|---|---|---|---|
| X6e | **Done 2026-12-16 12:58 as C8′ (s3r)**: the flip keeps and doubles E's excess (1.98×), F256's m "graded" (0.11); the spike check holds at the point and XMF fails at the upper corner (241); the flip nearly mirrors the swap (linear along that line); Parked: the flip on BK_3, a window-only intervention (the user's call: X6 at six units). **F256's m on the MLPs alone, and the sign-flipped MLP swap m = o − (f − o)** ((s3q) Parked (i); the flip from `/challenge-pr` on #485 round 3): a real m of 256's age from another order; the swap's exact magnitudes with the opposite alignment | whether the C8′ chain's "in the first moment" names a property of 256's m or of how much the window's loss spikes (across every C8′ arm the kept share follows the window's loss rise, ρ 0.88, post hoc; F256 alone likely cannot separate the two) | ≈ 45 GPU-min an arm | none | `status-C.md` "C8′ (s3q)" |
| X6d | **Done 2026-12-16 as C8′ (s3q)**: a random change of the MLP swap's size keeps all of E's excess (1.09 [1.06, 1.12]), T288_3's m on "other" alone too (1.08). So a real m on the attention weights or the MLPs removes it, and a random change of the same size, or the "other" swap, does not: content, not size | whether "needs 256's m" locates the overshoot's cause or only says any change of m this large breaks it | ≈ 1.5 GPU-h a pair of arms | — | `status-C.md` "C8′ (s3q)" |
| X6b | **Done 2026-12-16 as C8′ (s3p)**: "graded", on the edge of "either": T288_3's m on the attention weights alone leaves 0.11 of E's excess, on the MLPs alone 0.03: either group's swap alone removes ≥ 89 % | whether the carried direction is an MLP or an attention property | ≈ 2.9 GPU-h | — | `status-C.md` "C8′ (s3p)" |
| X6c | **Done 2026-12-17 as C8′ (s3t)**: "mostly in their first moment", share_m 0.72 [0.67, 0.76]; not additive (I −0.73 [−0.94, −0.52]); the diagonal re-run differs by −0.094 per item (CI excludes 0), a noise floor for C8′'s counts | whether (s3f)/(s3g)'s 0.19 against 0.59 is their m's | 2.9 + 1.4 GPU-h | **X6 closed at its 7th unit (241)**; one page: `status-C.md` "X6 on one page" | `status-C.md` "C8′ (s3t)" |
| X6 | **Done 2026-12-15 as C8′ (s3m)**: "the pairing is in the first moment" (S_M 0.06, S_V 0.86 of E's); its Parked (which part of m; F256 / G256 by m and v) in `status-C.md` "C8′ (s3m)" | which part of Adam's state pairs with the weights | ≈ 2.9 GPU-h | — | `trackC_writeup/design-C8ps3m.md` |
| X7 | **Done 2026-11-30, a stale row removed 2026-12-13: C8′ unit 2 (b), the collapse's depth** (`c8p.py`, P-SCH11 "does not hold": B_K↑ has a transient with KU_min 1.095 above θ 0.648; the six other arms sort as U4's). The row was copied from ROADMAP §8 C8′'s first cell, whose text still reads "none scheduled" | | | | `trackC_writeup/status-C.md` "C8′ unit 2, (b)" (2026-11-30) |
| X8 | **Done 2026-11-30, a stale row removed 2026-12-13: C8′ unit 1 (a), the late-overshoot control** (R_late "early", tier 1: BKL has no transient at any gated τ at 77–92 % of B_K↑'s increment; late against a little smaller not separated). Carried on as (h)–(p⁗) | | | | `trackC_writeup/status-C.md` "C8′ (a)+(b) on one page" |
| X9 | **Done 2026-12-19 as C8′ (c)**: Q1 "curvature" at the frozen floor, but F2's 156× sits on the embedding rows of tokens concentrated in one sequence (beside; another 32 rows give 113×); BP2's 523× is attention/MLP, the same on every batch; Q2 "minibatch-inflated" (settled 1.6–1.9× on 64 rows, 2.5–3.7× across two 32-row batches); re-asking (ii) is Blocked 252 | | 25 GPU-min | — | `status-C.md` "C8′ (c) on one page" |
| X10 | **C10 residuals**: (b) L3 under another readability rule; (e) F½'s dip at 384 | | small | both post hoc | Blocked 231 (STATE) |
| X11 | **Done 2026-12-13: Library L′ (a)**: the library's lower fall against the 7 is **text, not prefix length** (−1 to 8 % of the gap at the 7's lengths); the span Dodecahedron's 512 tokens cover moves the Pythia-tokenised models' Δ by ≤ 0.0044 | | | | `prompt_library/status-L.md` "L′ (a)" |
| X11b | **Done 2026-12-13: which kinds of text carry the library's gap against the 7** (CPU, no rule): the library's prose subsets sit 0.02–0.21 below the 7, Github and DM Mathematics within ≈ 0.1; the 7 are above the library's median in 6–7 of 7 on every trajectory; no stand-in subset | | | | `prompt_library/status-L.md` "X11b" |
| X12 | **Registry outcome column**: an `outcome` field (held / does not hold / falsifier met) and a column in `claims/EXPERIMENTS.md` | how the paper and a reader cite the 52 registered entries | small; a schema change | the user's schema decision; before the paper cites the entries | ROADMAP §5 "Registry outcome column" |

## 3 · Later, unscheduled

| ID | What | Where |
|---|---|---|
| X13 | **(d) done 2026-12-23** (`status-C.md` "C8′ (d) on one page"). **Parked from (d):** the later runs at the last transition (from 1768 or 2000 by τ), against F and A0 at the same records (CPU; could change which transition (f) splits). **(e)** the (i) gate re-run on a trend-relative baseline; **(f)** what the transient does (attention against MLP split; previous-token heads' date); **(g)** (iv)'s other arms | ROADMAP §8 C8′ |
| X14 | **C4′'s seven candidates** (none scheduled; each one design with its rule fixed before its output) | ROADMAP §8 C4′, §10 item 17 |
| X15 | **Library L′ (b)**: near-duplicates of `val` and `test` against the Pile's train split (CPU hours, 335 GB streamed), before a registry entry names `test` | ROADMAP §5 "Library L′" |
| X16 | **Training symmetry**: 11 analytic questions and 5 weights-only tests (`MATH_TRAINING_SYMMETRY.md`); what the step-0 nulls of Tracks A/B/S are | ROADMAP §5 "Training symmetry"; Blocked 158, 163–165 (§5 below) |
| X17 | **C1** (a null-model audit of "what counts as a token cluster?"), **C3** (after B4), **C6**, **C7**, **C9** U0/U1 | ROADMAP §8 rows |
| X18 | **Done 2026-12-21** (`design-X18.md`, frozen by Claude, delegated): the joint timeline after A3, every row re-read from its record (`status-C.md` "X18 on one page"; page https://claude.ai/artifact/PWEYoSUwn37xTZzAF9Afh8); B5 tracked by B1 and A3's E3 (`L5H2`: 512 by B1's on/off rule, 1000 by A3's half-point); **B4 still open** (phase-sized, its own design). Was: **B4, B5, A3** (the joint timeline of the energy break, the induction set's formation and the OV turn, which nobody has put on one axis) | ROADMAP §2 "Where A and B meet", §9 |

## 4 · Writing and pages (not experiments)

| ID | What | Owner |
|---|---|---|
| W1 | `trackC_writeup/paper/` §4.1: "the mean's term carries the drops" should say "at β = 1" until X2 reads other seeds | the user's (the paper is theirs; C5 M1 did not edit it) |
| W2 | The Overleaf zip into the main tree (Blocked 215) | the user |
| W3 | Post the HDBSCAN reports (`docs/upstream/hdbscan_ties.md`, Blocked 12); outreach and the PhD list (memory notes, ROADMAP C7 (i)) | the user |
| W4 | **Done 2026-12-12.** Explainer page "How eigenvalues move tokens" (https://claude.ai/artifact/BQxeEwHjLV5cHWKNGKE5pC): section 0's series figure now says it is a toy, not data, and which numbers are real. **Re-edited 2026-12-13** (X2, C5 M1x read the ten seeds: the shares and the "β = 1 only" reading are on the page now; https://claude.ai/artifact/BQxeEwHjLV5cHWKNGKE5pC) | Claude |
| W5 | **Pages moved here from STATE 2026-12-17 (its cap):** Overview page (warmup thread): https://claude.ai/artifact/TA1LKXPqxiK8aBTPTYazuJ; The two "repulsive phases" defined (12-11): https://claude.ai/artifact/3g4FFjpQAiZCVrYTCWpKSu; The C5 chain (12-13): https://claude.ai/artifact/SksUL1X24Kk5dADJqbaTtA; Prompt library, length or text (12-13): https://claude.ai/artifact/1wo9GNYkUEPq8mRjiku4eV; C10 U3, undoing the OV turn (12-15): https://claude.ai/artifact/NgMDFwy67HaTc3fr7XzpSs ; C8′, Adam state and the overshoot (12-16, moved from STATE 12-19): https://claude.ai/artifact/3Hfnfc4KfhKyzLB6nURbge; X19g″ and X19h (12-19): https://claude.ai/artifact/5Xq7k6zewBK8ndJfdpbwrM; C8′ (c), early sharpness and batch size (12-19): https://claude.ai/artifact/LYURYBvERpXmMmRb5NL3oJ | Claude |
| W6 | **Done 2026-12-20.** "Foreign Adam states" ((s3f)–(s3i), (s3t), (s3w) on one page: S per state with CIs, the two m/v 2 × 2s, the closeness table): https://claude.ai/artifact/4RQxway9og1DLL2vq349JP | Claude |

## 5 · Waiting on the user (older open decisions, moved out of `STATE.md` 2026-12-12, verbatim)

*Numbers are stable; full texts of decided items are in `docs/state_log.md`. Items 231–236 are this week's
and stay in `STATE.md`.*

- 2. P-I1's 12 prompts (`tools/run/behavioural.py` refuses them until you decide). *(P-I5 on `L0H3`: (c) none, yours 12-10.)*
- 5. **Still open:** whether `model` fits Pythia before P6-R4 runs (`docs/PHASE_REVIEW.md` Parked 6).
- 6. **Still open:** which runs P-T1 / P-M1 are scored on; the 10 `data/analysis/` scripts' default tree.
- 7. Which rung for P-I7 and the first Phase 8 registration (`status-8.md` card). *(P-ST1: (a) dropped, yours 12-10.)*
- 9. P-S1's matched-k rule (`docs/PHASE_SYNTHESIS.md` §3.2); CLAIM-C's scorer: pin or recalibrate.
- 11, 19. 1d: unit 2's trained readings, whether the next unit reads L0, (b)'s specificity (`status-1d.md`).
- 12. **Still open:** you post the HDBSCAN reports (`docs/upstream/hdbscan_ties.md`).
- 40. 10.3: dropped from Phase 10, or run after it (F14 keeps both).
- 78. Whether H0-RESIST implies P-A5's h0 (`claims/CLAIMS.md` H-RESIST (i)).
- 158, 163–165. §7's second C4 paragraph; training symmetry 163 (b′), (c), (d).
- 215. **Still yours:** the Overleaf zip into the main tree (`state_log.md`, 2026-12-09 21:55).
- 220–223, 226: taken; `docs/state_log.md` "Blocked, moved 2026-12-11 05:10".

## 6 · Notes and ideas that are not yet rows

- **Done 2026-12-19: a lint for written times**: `tools/lint_repo.py` rule 14 (`written-commit-time`, tier 0;
  `LESSONS.md` 1): "committed HH:MM" beside a commit hash must be the commit's minute, "pushed HH:MM" 0–5 min after
  it. Not covered: "opened" / "read" times, and times with no hash on the line (those stay the written rule's).
- The ROADMAP's §8 rows are single paragraphs of 1–3 KB each. When an item here is promoted, its row in
  ROADMAP §8 is the place for the design's history; this file keeps only the one-line version.
- A cheap check on any "carried to ROADMAP X" pointer in a status file: grep this file for the item. If it is not
  here, it will be forgotten. (Candidate for `tools/lint_repo.py`: a status file's "Parked … carried to X"
  line must find X in this file or the ROADMAP.) *Surveyed 2026-12-17: 183 "carried to" pointers in status and handoff
  files, with free-form targets (a unit, a phase, "the user", a section, "the close-out"); a rule would mostly misfire
  until pointers take a fixed form (e.g. "carried to EXTENDED_STATE X19a‴"). Not built; the form is a convention choice.*
- **The IOI floor and the OV turn share a window** (scan 2026-12-19, `lit-X19p.md` X19g″ addendum): Dahiya and Blondin
  (arXiv 2610.04119) put 410M's below-chance IOI floor at step 2000, with copying heads leading and the suppressor
  `L12H12` engaging by 3000; the OV turn's floor is 1000–2000. Whether the repulsive turn and their copying-before-
  suppression imbalance are one event: untested. Cost: their IOI set on our checkpoints plus C10 U1's E2 per head,
  ≈ 1 GPU-h. Could change X19's hypothesis list (an H4: the turn as the copy/suppress imbalance's weight-space face).
- **Done 2026-12-17: a mechanical `require=` check**: `tools/lint_repo.py` rule 12 (`require-text-key`, tier 0; `LESSONS.md` 2).
- **Done 2026-12-17: a preflight-section check**: `tools/lint_repo.py` rule 13 (`design-preflight`, tier 0; `LESSONS.md` 6):
  a design saying "frozen" must mention `design_preflight`; the 39 frozen before it without one are listed, and the list only shrinks.
- **Trainer metadata before completion** (CodeRabbit on #486, `c8ps3[mpqr]_train.py`): a resume at the last step returns
  done before checking `meta.json`; a per-tensor NaN would drop out of `delta_stats`' extremes. Not fixed: the trainers'
  hashes are in every run's `meta.json`, so an edit would make the readers refuse the recorded runs; the reader still
  refuses a bad `meta.json`, and no tensor in the sources has ‖f − o‖ = 0 (checked 2026-12-17). Fix with the next trainer.
- **C8′ records bound to checkpoint contents** (CodeRabbit on #486, `c8ps3p.py:182`): per-item records name the checkpoint
  path, not its digest. Not retrofittable to the recorded runs (a digest taken now proves nothing about then). For the
  next producer: record the step-352 checkpoint's sha256 once per arm and check it on resume and read.
- **The earlier C8′ readers do not record their input set** ((s3v), (s3f), (s3g), (s3m); (s3p) done 2026-12-17, CodeRabbit on #486: library hash, item
  keys and sha256, environment; CodeRabbit on #485 round 4 found it in (s3q), fixed there and in (s3r) with
  `c8ps3q.inputs`). Their S arrays are positional over `c8pn2._items()`, and each per-record check binds the item
  sha256, so nothing is unidentified in practice. A sweep re-reads each in order, re-pinning every later unit's pin of
  it ((s3q), (s3r), `c8p_spike`). Bookkeeping, about 15 CPU-min; the user's call whether it is worth the pin churn.
- Reading the series: the three piles C5 M1 splits a drop into (k = 1, k = 2, k ≥ 3) add to the whole series; the
  k ≥ 3 pile is structure, not a truncation error (k = 24 is the cut and its remainder is below 5·10⁻⁹).
- **Why the OV turn (X19; in session 2026-12-15, nothing run).** **H1, subtracting the context:** while attention is
  diffuse (before ≈ 1000), a head reads roughly its context's average, so an OV near −c·I on its subspace writes "my
  token minus my context", a prediction-error (whitening) filter against attention's rank collapse. Fits, on record:
  U3's all-heads flip turns subtraction into addition at every layer (NLL +4–6, the stream moved 4–12× the controls');
  the floor (1000–2000) sits by the effective-rank peak (2000–4000, `PROJECT.md` §3.8.1); the recovery comes as
  attention sharpens and copying (positive OV) pays; ALBERT, one layer's weights reused at every depth, is 100 %
  repulsive (archived Phase 3). Co-location, not tested. **H2, the optimizer's:** Adam, the ramp and weight decay make
  the turn whatever the loss wants (U2 (d): the flat twins turn less; (s3d)/(s3m): the early excess is momentum-led).
  **H3, differentiation:** interchangeable heads pass through repulsion while they take roles. X19a–b test H1's
  predictions, X19f bridges H2, X19d separates the goal from the route. **Undo standard (the user's):** a mechanism
  is understood when it can be removed *and replaced* by a hand-written equivalent at no cost (X19c); a flip alone
  only removes, and X5b shows that at 143000 even size-matched random edits break the model.

## 7 · Log of promotions and demotions

| Date | Item | Moved |
|---|---|---|
| 2026-12-12 | Blocked 2, 5, 6, 7, 9, 11, 19, 12, 40, 78, 158, 163–165, 215, 220–223, 226 | STATE → §5 |
| 2026-12-12 | X1 | §1 → STATE "Active" |
| 2026-12-13 | X1, X2, X3, X3b, X3c, X3d, X3e, X3f, X3h, X3i, X3j, X3k, X3l | done; §1 rows kept as pointers (X1b new); X7 and X8 found stale (closed 2026-11-30) and marked done |
| 2026-12-14 | X1b | done (C8′ (s3g)); X1c new; X6 re-read |
| 2026-12-15 | X5, X6 | X5 done (C10 U3; X5b, X5c, X5d new); X6 → STATE "Active" as (s3m) | 
| 2026-12-15 | X5b, X5d, X6; X5c; X19a–g, X6b, X6c | done (X5b, X5d by X5b; X6 as (s3m)); X5c running as U4; new: the OV turn's "why" (the user's question, evening) and (s3m)'s Parked |
| 2026-12-16 | X19a, X19b, X19g; X19f; X19a′, X19a″, X19g′ | done (`design-X19.md`); X19f gated, not read (Blocked 240); new from their Parked |
| 2026-12-17 | X19a′, X19a″, X19g′ | done as thread X19′ (`design-X19p.md`, 4 units); X19a‴, X19g″ added |
| 2026-12-16 | X6b; X6d | X6b done as C8′ (s3p); X6d new from its Parked |
| 2026-12-16 | X6d; X6e | X6d done as C8′ (s3q); X6e new from its Parked |
| 2026-12-16 | X6e | done as C8′ (s3r); its two Parked items left to the user |
| 2026-12-17 | X20a–e | new (the user's question on OV's antisymmetric part; "test them whenever we're free next"); X20 is in STATE's "Next" after S4′ U3 |
