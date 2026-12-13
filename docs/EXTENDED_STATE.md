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
| X1 | **Done 2026-12-13: C8′ (s3f)** "graded", robust to item resampling: a foreign state of A0's own age lets 0.19 of E's excess through (XA's 0.09) | | | | `trackC_writeup/status-C.md` "C8′ (s3f)" |
| X1b | **A second foreign state for (s3f)** (SEED_F 4: rebuild F256 on another order, then XF, XF0) | whether 0.19 is this state's value or typical of a matched foreign state ("any foreign state removes ≈ 80 %" is untested) | ≈ 3.4 GPU-h (1.9 rebuild + 1.5 arms) | nothing; a new design (the user's call: it extends a closed unit) | `status-C.md` "C8′ (s3f)", Parked (i) |
| X2 | **The series at the heads' β, on the other seeds**: C5 M1's table (V by β, the k = 1 / k = 2 / k ≥ 3 shares of each drop) on the nine other 410m seeds, the centred cloud, the LN1 frame, and β = 5's shares (V was read at 5, the shares not) | whether "at β = 3.5 no pile of the series dominates a drop" is a seed-0 fact; whether the paper's §4.1 sentence ("the mean's term carries the drops") is wrong at the heads' β or only on seed 0 | ≈ 5 min a seed on the 3080 (C5 M1's own figure) | nothing; needs its design frozen first | `trackC_writeup/status-C.md` "C5 M1 on one page", Parked; ROADMAP §8 C5 |
| X3 | **What the k ≥ 3 pile is.** At β = 3.5 about 0.3 of a drop is in terms of order 3 and up, which are not a remainder (the series is exact). Candidate readings: the pile's share against cluster structure (HDBSCAN / the Gram's block structure), against the centred cloud's, and its direction: which tokens' pairs carry it | whether "the energy break" is mostly the cloud's common direction or finer structure moving together; what the paper should say about it | not designed; a design unit first | X2's result decides whether it is worth it | the user's question of 2026-12-12; `docs/ROADMAP.md` §8 C5 (M1 rows) |
| X4 | **S4′ U3 (Qc′)** | Q5′'s induction reading under the 0.1 floor | a unit | Blocked 234 (STATE) | `trackS_*/status-S.md`; STATE |
| X5 | **C10 U3**: undoing the heads' turn by an edit | what the turn does to copying and to the energy break | a unit, GPU | Blocked 233, the design freeze (STATE) | `trackC_writeup/design-C10.md` "U3 (proposed)" |

## 2 · Two to four weeks out, cheapest first

| ID | What | Decision it could change | Cost | Blocked on | Where |
|---|---|---|---|---|---|
| X6 | **(s3v) 232 (b): m against v**, 2 arms | which part of Adam's state pairs with the weights | ≈ 1.5 GPU-h | after X1; likely uninformative (v differs ≈ 4 % on the MLPs) | Blocked 232; `design-C8ps3v.md` |
| X7 | **C8′ (b), the collapse's depth**: post hoc on C8 U4's seven arms with a rule registered first | whether the early transient is "broken in timing, held in depth" | ≈ 10 GPU-min | a rule fixed before it runs | ROADMAP §8 C8′ (b) |
| X8 | **C8′ (a), the late-overshoot control** (B_K's 1.51× over 289–304, or c flat from 257) | "early" against "large enough with kept moments" | ≈ 1 GPU-h | | ROADMAP §8 C8′ (a) |
| X9 | **C8′ (c)**: where λ_P's top eigenvector lives; the settled 2–3× | | ≈ 1 GPU-h on six saved states | tier 1 at most | ROADMAP §8 C8′ (c) |
| X10 | **C10 residuals**: (b) L3 under another readability rule; (e) F½'s dip at 384 | | small | both post hoc | Blocked 231 (STATE) |
| X11 | **Library L′ (a)**: T5 U2's re-read with prefix statistics kept, each item at the 7 v1 prompts' lengths | whether the library's lower fall against the 7 is text, and how much of a family difference is prefix length | ≈ 77 min on the 3080 | | ROADMAP §5 "Library L′" |
| X12 | **Registry outcome column**: an `outcome` field (held / does not hold / falsifier met) and a column in `claims/EXPERIMENTS.md` | how the paper and a reader cite the 52 registered entries | small; a schema change | the user's schema decision; before the paper cites the entries | ROADMAP §5 "Registry outcome column" |

## 3 · Later, unscheduled

| ID | What | Where |
|---|---|---|
| X13 | **C8′ (d)** F⅒ continued 1000 → 2000 (≈ 7.7 h); **(e)** the (i) gate re-run on a trend-relative baseline; **(f)** what the transient does (attention against MLP split; previous-token heads' date); **(g)** (iv)'s other arms | ROADMAP §8 C8′ |
| X14 | **C4′'s seven candidates** (none scheduled; each one design with its rule fixed before its output) | ROADMAP §8 C4′, §10 item 17 |
| X15 | **Library L′ (b)**: near-duplicates of `val` and `test` against the Pile's train split (CPU hours, 335 GB streamed), before a registry entry names `test` | ROADMAP §5 "Library L′" |
| X16 | **Training symmetry**: 11 analytic questions and 5 weights-only tests (`MATH_TRAINING_SYMMETRY.md`); what the step-0 nulls of Tracks A/B/S are | ROADMAP §5 "Training symmetry"; Blocked 158, 163–165 (§5 below) |
| X17 | **C1** (a null-model audit of "what counts as a token cluster?"), **C3** (after B4), **C6**, **C7**, **C9** U0/U1 | ROADMAP §8 rows |
| X18 | **B4, B5, A3** (the joint timeline of the energy break, the induction set's formation and the OV turn, which nobody has put on one axis) | ROADMAP §2 "Where A and B meet", §9 |

## 4 · Writing and pages (not experiments)

| ID | What | Owner |
|---|---|---|
| W1 | `trackC_writeup/paper/` §4.1: "the mean's term carries the drops" should say "at β = 1" until X2 reads other seeds | the user's (the paper is theirs; C5 M1 did not edit it) |
| W2 | The Overleaf zip into the main tree (Blocked 215) | the user |
| W3 | Post the HDBSCAN reports (`docs/upstream/hdbscan_ties.md`, Blocked 12); outreach and the PhD list (memory notes, ROADMAP C7 (i)) | the user |
| W4 | **Done 2026-12-12.** Explainer page "How eigenvalues move tokens" (https://claude.ai/artifact/BQxeEwHjLV5cHWKNGKE5pC): section 0's series figure now says it is a toy, not data, and which numbers are real. Re-edit when X2 reads the other seeds | Claude |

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

- The ROADMAP's §8 rows are single paragraphs of 1–3 KB each. When an item here is promoted, its row in
  ROADMAP §8 is the place for the design's history; this file keeps only the one-line version.
- A cheap check on any "carried to ROADMAP X" pointer in a status file: grep this file for the item. If it is not
  here, it will be forgotten. (Candidate for `tools/lint_repo.py`: a status file's "Parked … carried to X"
  line must find X in this file or the ROADMAP.)
- Reading the series: the three piles C5 M1 splits a drop into (k = 1, k = 2, k ≥ 3) add to the whole series; the
  k ≥ 3 pile is structure, not a truncation error (k = 24 is the cut and its remainder is below 5·10⁻⁹).

## 7 · Log of promotions and demotions

| Date | Item | Moved |
|---|---|---|
| 2026-12-12 | Blocked 2, 5, 6, 7, 9, 11, 19, 12, 40, 78, 158, 163–165, 215, 220–223, 226 | STATE → §5 |
| 2026-12-12 | X1 | §1 → STATE "Active" |
