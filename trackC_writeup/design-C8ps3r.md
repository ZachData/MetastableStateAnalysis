# Track C — design: C8′ (s3r), is the swap's effect the window's loss spike, or 256's m? (EXTENDED_STATE X6e)

**Read 2026-12-16 12:58**: flip "keeps" (1.98× E's excess), F256 "graded" (0.11), the spike check holds on both at the point, and XMF fails at its CI's upper corner (Blocked 241; `status-C.md` "C8′ (s3r)").
**Opened 2026-12-16 11:20** under the user's "continue from state for a minimum of 8hrs". X6e is blocked on nothing
(`docs/EXTENDED_STATE.md` §2). It came from (s3q)'s Parked list and `/challenge-pr` on #485 round 3, finding 1. It is a
new question with its own design, not a re-run of (s3q). Tier 1, causal, **description**: nothing is registered, and
the tables below fix in advance how each outcome is worded.
Scan: `lit-C8s.md` "Added 2026-12-16" covers it (no source perturbs one layer type's Adam moment).
Budget: **1 unit plus a close-out, two runs (≈ 1.45 GPU-h) and their records (≈ 8 GPU-min); no re-runs, no
patching.** Exit: the read is written, or a check refuses. Trainer `c8ps3r_train.py`, reader `c8ps3r.py` and their
tests are **pushed before any update**.

## The question

(s3q): a random change to the MLPs' m, as large as (s3p)'s MLP swap, keeps all of E's counted excess. The swap
itself removed 97 % of it. So the swap's content matters. Post hoc, across all nine C8′ swaps, the share kept follows
how far a swap lowers the window's loss rise (Spearman ρ 0.88; `status-C.md` "C8′ (s3q)", beside). Two accounts fit:
- **spike**: a swap removes the excess by taming the high-rate window (any change that lowers the window's loss rise
  does it);
- **256's m**: the excess needs 256's own m, and a structured departure from it breaks it, whatever it does to the
  window.

Two arms, both on the 24 MLP tensors:
- **XMf (flip)**: m = o − (f − o), where f is T288_3's m and o is B_K's. Each tensor's change has exactly the swap's
  magnitudes, with the opposite sign. If the swap tames the window by pointing along descent, the flip should not.
- **XMF (F256)**: F256's 256 m, a real m of A0's age from another order ((s3f)'s foreign state). Does a same-age real m
  remove it, as the later one does?

## Runs (fixed here; (s3q)'s recipe, one change)

As (s3q) (`design-C8ps3q.md` "Runs"):
- order 3 (seed 2, `perm_sha256` `f35f66d80f48`);
- B_K's 256 state (`2f00c06adeb6`); T288_3's 288 state (`9ba935b612d2`) for the flip; F256's `state256.pt`
  (`1b50632026ff`, step 256, arm F256) for XMF;
- step counter 256; v is B_K's 256 everywhere;
- rate 1.58 × the peak at 257–272, then 1;
- saves at 272 and 280–352;
- `Mets_hdd_storage/c8p/s3r/<run>`.

The groups are (s3p)'s (`c8ps3p_train.groups_of`, 12 / 24 / 40).

| run | m at start, on the MLP tensors (B_K's elsewhere) | ≈ GPU-min |
|---|---|---|
| **XMf_3** | o_i − (f_i − o_i), computed in float64, cast to float32 | 43 |
| **XMF_3** | F256's m_i | 43 |

**No flat controls**, as in (s3q): each arm is read against BK_3.

**Checks (each refuses):**
- Each source's sha256 prefix matches; F256's file is at step 256, arm F256; T288_3's at 288.
- After the mix, the weights are A0's 256 bit for bit; v is B_K's bit for bit; step counters are 256.
- Off the MLPs, m is B_K's bit for bit.
- XMf: on the MLPs, m equals the flip rebuilt, bit for bit. Each ‖m_i − o_i‖ / ‖f_i − o_i‖ is within 1e-4 of 1, and each cos(m_i − o_i, f_i − o_i) within 1e-4 of −1.
- XMF: on the MLPs, m is F256's bit for bit (24 tensors).
- The swapped names are the MLP group's by name. Each run's lr is the table's at every logged update. The reader's independent check matches each run's 256 weights against A0's 256 file.

**Dry run 2026-12-16 (CPU, before the freeze; nothing trained):** `_start_state` for both runs passes the mix checks.
XMf_3 changes 24 tensors with size ratios 1 ± 7e-9 and cosines −1 to within 7e-14. XMF_3 swaps 24. F256's MLP change
is 1.10× T288_3's in size (per tensor 0.66–1.26), cos with it −0.03 to +0.44. Tests: 18 new pass.

**Amended 2026-12-16 11:30, while XMf_3 trained and before any (s3r) output:** the reader also records its exact
input set (`c8ps3q.inputs`: library hash, ordered item keys and sha256, environment; CodeRabbit on #485 round 4). No
computed path changed; the trainer is untouched.

## The read (fixed here, before any update)

Records come from (n2)'s producer unchanged, at 288, 304, 320 and 352. S is `c8ps1`'s count at τ 9.61e-05, with 1e-4
and 3e-4 beside:
- **S_f** is the mean over items of S(XMf − BK_3).
- **S_F** is the mean over items of S(XMF − BK_3).

The bootstrap uses 5000 draws over items, seed 0. The calibration gate is (s3v)'s, unchanged; the read refuses unless
it passes. S_E is (p)'s 5.00. (s3p)'s per-item S_l comes from its pinned record (`d4e15de32922`).

**How each outcome is worded** (description; the bars are (s3v)'s 2.50 and 0.50, placed, not calibrated; each arm
separately, first match):

| S_f | written as |
|---|---|
| ≥ 2.50 | "the swap's effect has a sign: the opposite change of the same size keeps the excess" |
| ≤ 0.50 | "the flip removes it too: a change of this size along the swap's line breaks it, whichever sign" |
| otherwise | "graded" |

| S_F | written as |
|---|---|
| ≤ 0.50 | "a same-age foreign m on the MLPs removes it too: a real m of another order breaks it, not only a later one" |
| ≥ 2.50 | "a same-age foreign m on the MLPs keeps it: what removes it is specific to the later (288) m" |
| otherwise | "graded" |

**The spike pattern, checked out of sample** (fixed here from the post hoc table, before any update). For each arm,
the window rise is its mean loss over 257–272 minus BK_3's; E's is 0.852:
- rise ≥ 0.802 (within 0.05 of E's) predicts a share of S_E ≥ 0.86;
- rise ≤ 0.652 (0.2 or more below E's) predicts a share ≤ 0.11;
- in between: no prediction.

Each arm is "holds", "fails" or "no prediction". Two holds with no fail would make the spike account the working
reading of the C8′ chain. One fail would show that the pattern does not predict.

Beside the tables:
- the paired S_f − S_l and S_F − S_l (each arm against (s3p)'s swap, same tensors), with CIs;
- the counts per state, and ‖g‖ over 273–288 against E's 0.49;
- the flip's size ratios and cosines, and F256's change against T288_3's (size, cosine).

**Lean** (before any update; not a reading):

| arm | lean |
|---|---|
| XMf: keeps (≥ 2.50) / graded / removes | 50 / 25 / 25 % |
| XMF: removes (≤ 0.50) / graded / keeps | 45 / 35 / 20 % |
| the spike pattern holds on both | 50 % |

The basis: the swap lowered the window's rise by ≈ 0.3, and a first-order picture makes the flip raise it. F256's
whole state lowered the rise to 0.74 and kept 0.19; its m alone, with B_K's v, may do less.

## Not established, by design

- One order, one run per arm; no flat controls (a flipped m's own effect on the flat run is unmeasured).
- The spike pattern's cut-offs come from the post hoc table, so this is one out-of-sample check of it, not a test of
  a mechanism. The window rise is a correlate; neither arm sets it directly.
- The flip is |o − (f − o)|-sized, not ‖o‖-sized: m's own norm changes.
- F256's m is one same-age state; (s3f)/(s3g) showed two such states can differ (0.19 against 0.59).

## Worth challenging

1. **The flip as the "content" arm** (the review's suggestion) instead of a within-tensor permutation of f − o. The
   flip keeps every magnitude in place and reverses alignment, so it separates "sign" from "structure". A permutation
   would keep the magnitude distribution and scramble the alignment, much as the random arm did.
2. **The spike cut-offs (0.05 and 0.2 from E's rise) are read off the post hoc table.** Any rule placed now inherits
   that table. The alternative was no rule, only description; I placed one so the two arms count as out-of-sample
   points.
3. **F256 rather than G256** for the same-age arm. F256's whole state kept less (0.19), so its m is the more likely
   to remove the excess on its own. If it does not, G256 would not either.

## No `tools.design_preflight` report (stated 2026-12-17, after output)

None was produced and the omission was not argued before the freeze, as `CLAUDE.md` requires (CodeRabbit on #486). What stood in its place, before any output: the calibration reproducing (p)'s S and (p″)'s per-item S through the same reader. This note is written after the output and is not pre-freeze evidence; the lapse is `LESSONS.md` 6, 2026-12-17.
