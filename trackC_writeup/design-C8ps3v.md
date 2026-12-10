# Track C — design: C8′ (s3v), weights against optimizer state (Adam's state swapped)

**Opened 2026-12-09** (19:10) on the user's "continue from state for at least 3hrs". Claude's pick
under Blocked 226 (e), the user's to overrule: 224 is unfrozen; 228 and 229 spend GPU on choices
reserved for the user; (s3′) and (s2⁷) are listed as design questions that are the user's
(`status-C.md` (s2⁹), (s2⁶)). This is ROADMAP §10 45's **(s3)**, "optimizer against landscape: Adam's
moments swapped between the 256 and 288 states, each with and without the 1.58 overshoot (8 arms)",
cut to the four arms that do not exist yet (below). Tier 1, causal, one fixed label. Scan:
`lit-C8s.md` (Adam's 38/η limit on the preconditioned sharpness, 2207.14484; no new search: no
paper found there swaps an optimizer's state between checkpoints). Trainer `c8ps3v_train.py`, tests
`tests/test_trackC_c8ps3v_train.py`: **pushed before any update.** The reader `c8ps3v.py` and its
tests are pushed before any arm's records. **Budget: 1 unit + close-out; the replay and four arms
(≈ 3.2 GPU-h + ≈ 20 min records); no re-runs, no patching.** Exit: R_v read, or a check refuses.

## What it is for

The user's question (2026-12-07): "is it the optimizer … or loss-landscape structure?". At 1.58 × the
peak for 16 updates, order 3: early (257–272) gives S 5.00 per item (BKd158_3, (p)), late (289–304)
gives 0.09 (BKLd158_3, (p″); bar 0.19). Between 256 and 288 two things change: the weights (the state
at 256 is ≈ 8× sharper, (r); the same displacement costs more loss there, (r″)) and Adam's state (m,
v and their step). Every reading so far is observational or moves both together. Swapping Adam's
whole state between the two states, with the weights kept, separates them.

**What was seen before this design (inputs only, no arm):** (s2)'s re-run of the twin (`c8p/s2/T`,
order 3) saved v at 256 and 288: Σ√v changes by +3.6 % from 256 to 288; per tensor the median of
√v288/√v256 is 1.04 (MLPs), 1.16 (attention), 1.28 (embeddings, final norm), ranging 0.76–2.0. m at
288 was not saved, so a replay saves the whole state (below).

## The runs (fixed here)

Order 3 (seed 2, `perm_sha256` `f35f66d80f48`), BK_3's recipe (`c8pn2_train`: A0's 256, B_K's
rebuilt moments, n_micro 512, compiled, bf16 autocast), `Mets_hdd_storage/c8p/s3v/<run>`. A swap loads
the other state's AdamW `state_dict` whole (m, v and the step counter, which travels with them; the
bias corrections differ by < 1e-5 between steps 256 and 288 at β₂ 0.95), into an optimiser built on the
kept weights. The lr is set per update by the table, as every C8′ trainer.

| run | weights at start | Adam's state at start | rate (× 1e-3) | trained | saves | ≈ GPU-min |
|---|---|---|---|---|---|---|
| **T288_3** (the replay) | A0's 256 | B_K's at 256 | 1 at 257–288 | 256 → 288 | 288 with its whole optimiser state | 15 |
| **XA_3** | A0's 256 | T288_3's at 288 | 1.58 at 257–272, then 1 | 256 → 352 | 272, 280–352 | 43 |
| **XA0_3** | A0's 256 | T288_3's at 288 | 1 | 256 → 352 | 280–352 | 43 |
| **XB_3** | T288_3's 288 | B_K's at 256 | 1.58 at 289–304, then 1 | 288 → 384 | 304, 312–384 | 43 |
| **XB0_3** | T288_3's 288 | B_K's at 256 | 1 | 288 → 384 | 312–384 | 43 |

Batches are each update's own on order 3 (`c8pm_train.batch_of(rows, perm, s − 1)`), so XA's are
BKd158_3's and XB's are BKLd158_3's. Order of runs: T288_3, XA_3, XA0_3, XB_3, XB0_3.

**Checks (each refuses):** T288_3's lr is the peak at 257–288 and its loss at 257 equals BK_3's
(`c8pop_twin.LOSS0_TOL`); its 288 weights against BK_3's saved 288 and its v against (s2)'s v at 288
are reported (GPU nondeterminism, as (s1′c)); after each swap, every m and v tensor equals its source
bit for bit and the weights equal their source bit for bit; each X run's lr is exactly its table's;
its logs cover its updates; XA and XA0 share their 256 bytes and XB and XB0 their 288 bytes.

## The read (fixed here, before any update)

Records by (n2)'s producer unchanged (`c8pn2._record`, `val`'s first 256 items), S by `c8ps1`'s count
at τ 9.61e-05 (1e-4 and 3e-4 beside), summed over the four states at offsets 32, 48, 64, 96 from the
window's start: 288, 304, 320, 352 for XA (against XA0), 320, 336, 352, 384 for XB (against XB0).
Each X arm is read against **its own flat control**, as E and L are read against BK_3, since the swap
alone may move the counts. Bootstraps: 5000 draws over items, seed 0.

S_A = mean over items of S(XA − XA0); S_B = mean of S(XB − XB0); S_E = 5.00 (pinned, (p)).

**R_v (on the point values; first match wins):**

| label | S_A | S_B | reading |
|---|---|---|---|
| "the weights'" | ≥ 0.5 S_E (2.50) | ≤ 0.1 S_E (0.50) | 256's weights make the overshoot bite under 288's optimiser state; 256's state does not under 288's weights |
| "the optimiser state's" | ≤ 0.50 | ≥ 2.50 | the reverse |
| "both needed" | ≤ 0.50 | ≤ 0.50 | neither swap carries it: early needs 256's weights with 256's state |
| "either" | ≥ 2.50 | ≥ 2.50 | each alone suffices |
| "graded" | otherwise | | S_A / S_E and S_B / S_E reported |

Beside, each with its CI: whether the label holds at both ends of both CIs ("robust") or not; S of each
X run against BK_3 (the swap's own excess, XA0 − BK_3 at 288–352 and XB0 − BK_3 at 320–384); S_A
against S_E and S_B against S_L (paired over items); per state, the share of items above 0, τ
1e-4 and 3e-4; each X run's logged loss and pre-clip ‖g‖ over its window and the 16 updates after,
against its control's and E's or L's.

**Calibration (known answers on the real design points, in the tests and the reader's checks):**
the reader, run with (BKd158_3, BK_3) at 288–352, reproduces (p)'s pinned per-item S exactly (mean
5.00, "≥ 2.50"); run with (BKLd158_3, BK_3) at 320, 336, 352, 384 (XB's states, the same offsets
32–96 (p″) read; corrected before any record, from "six states 312–384") it reproduces (p″)'s pinned
per-item S exactly (`2026-12-07-pp`, `b68cf78802c0`; mean 0.086); and that S_L must read ≤ 0.50,
**else the read refuses** (the late reference would not read "none" on XB's states). So a run
that behaves like E or L reads as E or L. R_v on planted pairs: (5.00, 0.09) "the weights'", (0.09, 5.00) "the
optimiser state's", (0.2, 0.3) "both needed", (4, 4) "either", (1.5, 0.1) "graded". The 0.50 floor is
2.7× the largest same-recipe re-run difference in S seen (0.18, w6 on order R) and above L's 0.09
and 0.18 (1.70); 2.50 is half of S_E.

**Lean** (before any update; with v near equal at 256 and 288, above): "the weights'" ≈ 60 %,
"graded" ≈ 20 %, "both needed" ≈ 10 %, "the optimiser state's" ≈ 5 %, "either" ≈ 5 %.

**Not established by design:** one run per arm, one order, one factor; m and v swapped together, so
"the optimiser state's" would not say which; the swap also moves the step counter (negligible, above);
the label is about the excess S over a flat control, not the loss.

**No `tools.design_preflight` report**: its populations do not map onto a label on two arms' S (as
(s1′i)); the known answers above are the evidence of what the reader returns on E and L.

## Worth challenging

1. **The whole state, not v alone.** v changes little from 256 to 288, so a v-only swap would mostly
   test nothing; m (β₁ 0.9, ≈ 10 updates' memory) differs in direction and lives exactly over the
   window's first updates, where (s1′h) put the switch (updates 261–262). Swapping both answers the
   user's "is it the optimiser" as asked, at the price of not saying which moment.
2. **Own flat controls, not BK_3.** XA0 and XB0 cost two arms; without them a swap that moves the
   counts by itself would read as an excess.
3. **The replay's 288, not BK_3's saved 288.** BK_3 saved weights only; T288_3 differs from it by GPU
   nondeterminism (≈ 0.4 % of an arm's step, (s1′c)), the same weights for XB and XB0.
