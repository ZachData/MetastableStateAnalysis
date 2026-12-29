# Extended state: the queue behind `STATE.md`

**Created 2026-12-12 at the user's request.** No length cap. `STATE.md` says what is true now and what is next this
week; this file holds everything after that, **open work only**.

## How the files divide the work

| File | Holds | Rule |
|---|---|---|
| `STATE.md` | what is running; what is next this week; what waits on the user now | kept small; overwritten |
| **this file** | open work beyond that week; old waiting decisions | open items only |
| `docs/ROADMAP.md` | the plan: tracks, why each exists, §10 decisions | the *why* |
| `docs/state_log.md` | removed text, verbatim | history; grep, never read whole |
| `<thread>/status-N.md` | a thread's numbers, its closed units and its own Parked items | history of a result lives here |

**A row leaves in the commit that closes, drops or answers it.** No struck lines, no notes on what was finished, no
list of closed IDs: a row says only what is left (lint `queue-open-only`). A status page says which rows it closes
(`**Queue:**` line, lint `page-queue-line`). Before a row is offered to the user, its subject is grepped in the
status files, since an answer may sit under another ID.

**Row shape.** `ID` · what is left · the decision it could change · cost · who can open it · where the detail is.

## 1 · Candidates for STATE's "Next"

| ID | What is left | Could change | Cost | Who | Where |
|---|---|---|---|---|---|
| X22-test | The early-steps test on released weights is not ready: amend R3 (blind to the token-part change) and R5 (random token parts would likely pass its level half); run the script on a saved simulation with a known answer; have it write a record | whether the simulation account says anything about Pythia | CPU, ≈ 1 h | Claude (in STATE) | `docs/EARLY_STEPS.md` §8, `tools/early_steps_real.py` |
| X22-run | Run that test on `pythia-410m` steps 0, 2, 4, 8 | the same | CPU | the user, after X22-test | the same |
| X22-C | Stage C: training from scaled inits (the transport plan's experiment 7) | whether a bad start gets moved further | GPU, 2 units | the user | `docs/PLAN_INIT_TRANSPORT.md` §5, §7 |
| X19e | Freeze X19a–b's predictions and register them before an unseen model (Pythia-1b or another family) is read | whether the account of the turn predicts | a design + forward passes | the user (registry) | `status-C.md` "X19 on one page" |
| X19t-p | The toy: does the turn form with attention's output detached from the loss; its sign at long horizons with weight decay large enough to act | whether the turn needs any use | ≈ 1 h CPU each | the user (thread at budget) | `status-C.md` "X19t on one page", "X19t′ on one page" |
| X19-ioi | An OV edit of the turn's size on IOI (not run: the size is an arbitrary choice) | what the turn does on IOI | GPU, ≈ 1 h | the user | `status-C.md` "X19h″ on one page" |

## 2 · Two to four weeks out

| ID | What is left | Could change | Cost | Who | Where |
|---|---|---|---|---|---|
| X12 | Registry outcome column: an `outcome` field and a column in `claims/EXPERIMENTS.md` | how the 52 entries are cited | a schema change | the user (schema) | ROADMAP §5 "Registry outcome column" |
| X6e | (s3r)'s sign flip on BK_3 as the flat control for XMf; a window-only intervention over updates 257–272 | whether the 1.98× is the pairing's sign | ≈ 45 GPU-min | the user | `status-C.md` "C8′" (s3r), its Parked |
| X22-X4 | Experiment 4 again with a control that projects | whether the shared vector carries the step-8 removal | 15 min CPU | the user | `status-C.md` "X22 stage B" |
| X22-dirs | Which directions the output matrices' rank-one changes write | what the step-8 update is | 1 h CPU | the user | the same |

## 3 · Later, unscheduled

| ID | What is left | Where |
|---|---|---|
| X13 | Whether the writers' growth during updates 257–272 drives the later break through training (a held-down arm and its control, under an hour of GPU; needs a design). C8′ (g): (iv)'s other arms (needs training) | `status-C.md` "X13w on one page"; ROADMAP §8 C8′ |
| X14 | A permutation alignment of A0 and F at 4000; A0 to 512 on a finer grid near F's induction (≈ 1 GPU-h) | ROADMAP §8 C4′ |
| X15 | Near-duplicates of `val` and `test` against the Pile's train split, before a registry entry names `test` (CPU hours, 335 GB streamed) | ROADMAP §5 "Library L′" |
| X16 | b_K: does a reading whose deciding entries are in the top layers move with KBn zeroed (the §12 test could not see it, and did not trigger the default) | `MATH_TRAINING_SYMMETRY.md` §12 |
| X17 | B4 (particles to function; phase-sized, its own design), then C3 | ROADMAP §8 |

## 4 · Writing, posting and pages

| ID | What is left | Who |
|---|---|---|
| W2 | The Overleaf zip into the main tree; Claude then merges the 11-09 rewrite into `paper/` (Blocked 215) | the user |
| W3 | Post the HDBSCAN reports (`docs/upstream/hdbscan_ties.md`, Blocked 12); outreach and the PhD list | the user |

**Result pages** (reference): [overview](https://claude.ai/artifact/TA1LKXPqxiK8aBTPTYazuJ) ·
[two repulsive phases](https://claude.ai/artifact/3g4FFjpQAiZCVrYTCWpKSu) · [C5 chain](https://claude.ai/artifact/SksUL1X24Kk5dADJqbaTtA) ·
[prompt library](https://claude.ai/artifact/1wo9GNYkUEPq8mRjiku4eV) · [C10 U3](https://claude.ai/artifact/NgMDFwy67HaTc3fr7XzpSs) ·
[C8′ Adam state](https://claude.ai/artifact/3Hfnfc4KfhKyzLB6nURbge) · [X19](https://claude.ai/artifact/1uAPhjkM7s2yKEETgzNaQn) ·
[X19′](https://claude.ai/artifact/RB3GMZ5xdM4jro1QantU2M) · [IOI floor](https://claude.ai/artifact/5Xq7k6zewBK8ndJfdpbwrM) ·
[early sharpness](https://claude.ai/artifact/LYURYBvERpXmMmRb5NL3oJ) · [12-27 units](https://claude.ai/artifact/VvaYhvmFBs2x6Wecyyu3w7) ·
[12-28 units](https://claude.ai/artifact/1qkA3ugLFSYzARNPcMZqoH)

## 5 · Waiting on the user (older decisions)

*Numbers are stable; full texts are in `docs/state_log.md`.*

- 2. P-I1's 12 prompts (`tools/run/behavioural.py` refuses them until you decide).
- 5. Whether `model` fits Pythia before P6-R4 runs (`docs/PHASE_REVIEW.md` Parked 6).
- 6. Which runs P-T1 / P-M1 are scored on; the 10 `data/analysis/` scripts' default tree.
- 7. Which rung for P-I7 and the first Phase 8 registration (`status-8.md` card).
- 9. P-S1's matched-k rule (`docs/PHASE_SYNTHESIS.md` §3.2).
- 11, 19. 1d (paused): unit 2's trained readings, whether the next unit reads L0, (b)'s specificity (`status-1d.md`).
- 40. 10.3 (F14): dropped from Phase 10, or run after it.
- 78. Whether H0-RESIST implies P-A5's h0 (`claims/CLAIMS.md` H-RESIST (i)).
- 158, 163. The paper's §7 second C4 paragraph; training symmetry 163 (b′), (c), (d).

## 6 · Small things that are not yet rows

- With the next trainer: check `meta.json` before a last-step resume returns, and refuse a per-tensor NaN (`c8ps3[mpqr]_train.py`; not edited now because the recorded runs hash them).
- With the next C8′ producer: record the step-352 checkpoint's sha256 per arm and check it on resume and read.
- After the 160m chain: `x19d_subst.read` takes H4 and R0 from `x19d160`'s `reading.json` without checking its code hash (`status-C.md` "The 12-28 audit").
- After the 160m arms are read: `x19d_train.cores` reads `attention.num_attention_heads`, which transformers 4.57 lacks (read it from the config), then remove the expected failure in `tests/test_x19d_subst_smoke.py`.
- The earlier C8′ readers (s3v, s3f, s3g, s3m) do not record their input set; re-pinning every later unit costs about 15 CPU-min plus the churn (the user's call).
- A lint that a status file's "carried to X" finds X here (pointers would need one fixed form).
- **Undo standard (the user's):** a mechanism is understood when it can be removed *and replaced* by a hand-written equivalent at no cost.
