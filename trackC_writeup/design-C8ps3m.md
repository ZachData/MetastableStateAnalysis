# Track C — design: C8′ (s3m), m against v (Blocked 232 (b))

**Opened 2026-12-15 14:45**: the user's in-session answer took Blocked 232 (b) "as recommended, read as
description" (asked and answered 14:30). Tier 1, causal, **description**: no label is registered; the sentences
below say in advance how each outcome is worded. Scan: none new (`lit-C8s.md`; no paper found there swaps one
Adam moment between checkpoints). Budget: **1 unit + close-out; four runs (≈ 2.9 GPU-h) and their records
(≈ 16 GPU-min); no re-runs, no patching.** Exit: the read written, or a check refuses. Trainer
`c8ps3m_train.py`, reader `c8ps3m.py` and their tests are **pushed before any update**.

**Cost against what was quoted.** The question put to the user said "two arms, about 1.5 GPU-h". (s3v)'s design
reads every swapped arm against its own flat control ("since the swap alone may move the counts"), so each arm
has one here too: four runs, ≈ 2.9 GPU-h. Without the controls the read would rest on BK_3 as the flat
reference, which (s3v)'s own beside (XA0 − BK_3) shows is not the swap's flat state.

## The question

(s3v) swapped Adam's **whole** state (m, v, step) from the replay's 288 (T288_3) into A0's 256 weights: the early
overshoot's excess fell from S_E 5.00 (E, A0's 256 with its own B_K state) to S_A 0.46 per item (XA, 0.09 of
S_E; "both needed", not robust). So the excess needs 256's weights *with* 256's Adam state. **Which half of the
state carries that pairing: the first moment m (β₁ 0.9, about ten updates of memory, the step's direction) or the
second moment v (β₂ 0.95, the per-coordinate scale)?** From 256 to 288, Σ√v changes by +3.6 % and the MLPs'
median √v ratio is 1.04 ((s3v), "What was seen"), so the prior is that v barely differs and m carries it; (s3g)
weakened that prior a little (two foreign states with near-equal √v gave S 3× apart, so v's coarse size does not
set S, but m was not separated from v's finer structure there).

## Runs (fixed here; (s3v)'s recipe, one moment swapped)

Order 3 (seed 2, `perm_sha256` `f35f66d80f48`), BK_3's recipe (`c8pn2_train`: A0's 256, n_micro 512, compiled,
bf16 autocast), batches each update's own on order 3, `Mets_hdd_storage/c8p/s3m/<run>`. The optimiser starts
from **B_K's 256 state** (`c4pdf_bk._moments`: `HDD_1TB/mets_data/c4pdf/a0r/A0/resume.pt`, sha256 prefix
`2f00c06adeb6`) with **one moment replaced, tensor by tensor, by T288_3's** (`Mets_hdd_storage/c8p/s3v/T288_3/
state288.pt`, sha256 prefix `9ba935b612d2`, as recorded in `status-C.md` (s3g)); the step counter stays 256 (the
bias corrections differ by < 1e-5 between 256 and 288 at these β, (s3v)).

| run | weights at start | m at start | v at start | rate (× 1e-3 at update s) | trained | saves | ≈ GPU-min |
|---|---|---|---|---|---|---|---|
| **XM_3** | A0's 256 | T288_3's 288 | B_K's 256 | 1.58 at 257–272, then 1 | 256 → 352 | 272, 280–352 | 43 |
| **XM0_3** | A0's 256 | T288_3's 288 | B_K's 256 | 1 | 256 → 352 | 280–352 | 43 |
| **XV_3** | A0's 256 | B_K's 256 | T288_3's 288 | 1.58 at 257–272, then 1 | 256 → 352 | 272, 280–352 | 43 |
| **XV0_3** | A0's 256 | B_K's 256 | T288_3's 288 | 1 | 256 → 352 | 280–352 | 43 |

Order of runs: XM_3, XM0_3, XV_3, XV0_3.

**Checks (each refuses):** both source files' sha256 prefixes as above, before the mix; after the mix every weight
equals A0's 256 bit for bit, every m tensor equals its table source bit for bit, every v tensor likewise, and every
step counter is 256; the two sources' parameter indices and shapes agree; each run's lr is exactly its table's;
its log covers its updates; each arm and its control share their 256 bytes and first loss (`c8pop_twin.LOSS0_TOL`)
and differ at 352. Each run's `meta.json` records both sources' full sha256 and the trainer's code; the reader
refuses a run whose `meta.json` names other digests or other code.

## The read (fixed here, before any update)

Records by (n2)'s producer unchanged (`c8pn2._record`, `val`'s first 256 items), S by `c8ps1`'s count at τ
9.61e-05 (1e-4 and 3e-4 beside), summed over the states 288, 304, 320, 352. **S_M** = mean over items of
S(XM − XM0); **S_V** = mean of S(XV − XV0). 5000 bootstrap draws over items, seed 0. The calibration is
(s3v)'s, unchanged (`c8ps3v.calibration`: E and L against BK_3 reproduce (p)'s and (p″)'s pinned per-item S, and L
reads ≤ 0.50; the read refuses otherwise). S_E = (p)'s 5.00; S_A = (s3v)'s XA, its per-item S read from
`data/trackC/c8p/2026-12-09-s3v/read.json` (sha256 prefix pinned in the reader).

**How each outcome is worded (description; first match; the bars are (s3v)'s, 2.50 and 0.50, placed):**

| S_M | S_V | written as |
|---|---|---|
| ≤ 0.50 | ≥ 2.50 | "swapping m alone removes the excess and swapping v alone keeps it: the pairing is in the first moment" |
| ≥ 2.50 | ≤ 0.50 | "the pairing is in the second moment" |
| ≤ 0.50 | ≤ 0.50 | "either half's swap removes it: each moment must be 256's" |
| ≥ 2.50 | ≥ 2.50 | "neither half alone removes it: only the whole state's swap does (an interaction)" |
| otherwise | | "graded": S_M / S_E and S_V / S_E, with their CIs, and which is nearer S_A |

Beside: the paired D = S_M − S_V per item with its CI (whether the two halves differ at all, which the table does
not say); S_M and S_V each against S_E and S_A (paired over items); each run's own swap excess (XM0 − BK_3,
XV0 − BK_3); the per-state counts; each run's logged loss and pre-clip ‖g‖ over 257–272 and 273–288 against XA's,
XA0's, E's and BK_3's; and whether S_M + S_V lands near S_E + S_A (an additive split would put it there; a reading,
not a test).

**Lean** (before any update; not a reading): first moment 45 %, graded 30 %, each needed 10 %, interaction 10 %,
second moment 5 %.

## Not established, by design

One order, one factor, one run per arm (run noise on these arms unmeasured; order R's re-run pair moved S by 0.18
at most); the 256-against-288 contrast only, not the two foreign 256 states of (s3f) and (s3g) (whose 0.19 against
0.59 is the other reason 232 (b) was re-recommended: a split of F256's and G256's halves is a different pair of
arms); m and v are not independent inside Adam (the update is m / √v), so "the pairing is in m" means "this m
with this v", not that v is inert; the step counter is 256's in all four.

**Added after `/challenge-pr` on #484 (finding 6), while the runs trained and before any record or read; no rule
changes.** (i) The two moments forget at different rates: of the swapped-in moment, 0.9¹⁶ ≈ 0.19 of m remains after the
16-update window, but 0.95¹⁶ ≈ 0.44 of v. So "the pairing is in the first moment" would mean "in the first ≈ 10
updates' direction", and a v-swap acts longer. (ii) The trainer's weight check (`check_mix`) compares the model with a
copy of itself, taken after the load, so it cannot catch a wrong start (inherited from (s3v)'s `check_swap`). The reader
adds an independent one: each run's saved step-256 weights equal A0's step-256 file (`c4pdf_train._sd`), tensor by
tensor, bit for bit (`c8ps3m.check_a0_256`).

## Worth challenging

1. **Which pair of states.** 256 own against 288 (XA's swap) rather than F256 against G256: it is the contrast
   with the largest drop (5.00 → 0.46) and a measured whole-swap value, so each half has room to land anywhere
   between. The F/G split would ask why two foreign states differ, which is a narrower question.
2. **Flat controls** double the quoted cost (above). The alternative, BK_3 as every arm's flat reference, is
   cheaper and was rejected because the swap alone moves the counts in (s3v).
3. **Not a third copy.** `c8ps3m_train.py` takes its table as data, imports (s3v)'s helpers without editing them
   (so (s3v)'s run hashes stay valid), and binds each run to its sources' digests (#483's CodeRabbit findings 6–7,
   `/challenge-pr` finding 7). Its training loop is still (s3v)'s loop, re-written with the table as data.

## No `tools.design_preflight` report (stated 2026-12-17, after output)

None was produced and the omission was not argued before the freeze, as `CLAUDE.md` requires (CodeRabbit on #486). What stood in its place, before any output: the known answers on E and L through the same reader, as (s3v)'s and (s3f)'s argued omissions. This note is written after the output and is not pre-freeze evidence; the lapse is `LESSONS.md` 6, 2026-12-17.
