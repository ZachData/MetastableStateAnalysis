# Track C — design: C8′ (j), "timing"'s margin

**Opened 2026-11-30** by Blocked 189 (a), the user's ("open C8′ (j)"). ROADMAP §8 C8′ (j); C8′ (h)'s
close-out carried it (`status-C.md` "C8′ (h) on one page", Parked 1). Scan: `lit-C8p.md` "Addendum:
C8′ (j)". Rules and constants: `c8pj_rules.py` (its docstring is the full rule). Code: `c8pj.py`.
Tests: `tests/test_trackC_c8pj.py`. All pushed before any (j) output. First pushed in `05743a7`;
**revised after `/challenge-pr` on #400** (accept with changes, findings 1–4 taken), still before any
output.

## What it is for

(h) read "timing" (R_size, tier 1): BKM, an overshoot over 257–272 whose 16-update step equals
BKL's in absolute distance, gives a transient at every gated τ (onset 280, run to 304), while BKL's
at 289–304 gives none. Two things qualify it:

| item | what (h) found | what (j) asks |
|---|---|---|
| the margin | BKM's run is 280, 288, 304 on B_K↑'s grid, with 4 of 7 at 304. One prompt fewer there and the run spans 8 updates, under `SPAN_MIN` 16, so R_size would read "size". B_K↑'s grid saves nothing between 288 and 304 | is the run continuous where it was thin? Rule T on a grid with 289, 290, 292, 296, 300 (BKL's), compared run by run |
| the scale | BKM's step is BKL's in absolute distance, but larger on two other scales: its extra over B_K's own step in the same span is 4.7 % larger, and its ratio to it larger still | does an overshoot no larger than BKL's on any of the three scales still give one right after the branch? |

## U1: one arm, BKX (GPU ≈ 1.2 h; tier 1)

- **BKX**: BKM's recipe (A0's 256, A0's rebuilt moments) with c_X · 1e-3 over 257–272, then 1e-3 to
  384. c_X is **placed** so that BKX's drift at 272 from A0's 256 is within `TOL_X` of **`TARGET_X`**,
  the smaller of two matched targets, both over A0's ‖θ_256‖ (245.162):

| scale | BKL's step against B_K's at 289–304 | carried to 257–272 (B_K's 28.420) | target drift |
|---|---|---|---|
| additive (the first push's) | + 10.532 | 38.952 | 0.158882 |
| **ratio (taken; #400 finding 3)** | × 1.3637 | 38.756 | **0.158081** |
| absolute ((h)'s, BKM) | 39.492 | 39.492 | 0.161085 |

- **`TOL_X` = 0.25 × (0.158882 − 0.158081) = 0.000200.** The band (0.15788–0.15828) lies wholly below
  the additive target. So BKX's step is within 0.13 % of BKL's on the ratio scale, smaller than BKL's
  on the additive scale, 98.0–98.3 % of it in absolute distance, and 1.6–1.9 % smaller than BKM's.
  **Revised on #400, finding 3:** the first push took the additive target, where every accepted BKX
  would have been 0.16–0.86 % larger than BKL on the ratio scale. The smaller target makes a
  "timing" reading hold whichever scale is meant. The price is a slightly harder test.
- **Placement**: first guess 1.3962, the secant through U3's c = 1.0 (B_K's recipe, 0.11592) and
  (h)'s c = 1.4227 (0.16090), the two known trials that bracket the target. Then the secant against
  the nearer known trial on the other side, then on the last two own trials. At most 5 trials of 16
  updates (the band is narrower than (h)'s); c in [1.0, 1.4227]. Only the drift at 272 is read
  during placement. `c8pj.check_target` recomputes every input from the checkpoints before any trial.
- **Saves**: `F_STATES`, B_K↑'s grid (256 + C4′'s offsets ≤ 128) ∪ BKL's (288 + the same offsets
  ≤ 96). That adds 289, 290, 292, 296, 300, 312 and 368. No dense saves, since no KU is read.
- **H-size_X** (a guard, before rule T is read): BKX's drift at 272, re-measured from the saved file,
  is within `TOL_X` of `TARGET_X`. Beside: its step against BKL's on the three scales, and against BKM's.
- **Per τ, the grids compared run by run** (**revised on #400, finding 1**). The first push said the
  added states "can only split a run". That is wrong. They can also lengthen a run past `SPAN_MIN`
  (case A: none on B_K↑'s grid, a run 280–300 on the finer one) or hold a new, later run (case B: the
  280 run broken at 289, a run 290–312 qualifying). The first push's R_grid read only whether a
  transient was present, so case B would have read "timing holds". Now, per τ, T's first qualifying
  run (B_K↑'s grid) is compared with F's (the finer grid): "same" (T's onset and end), "shortened"
  (T's onset, an earlier end), "split" (no F run, or one with another onset), "F only", "neither".
  Cases A and B are tests.
- **R_scale**: rule T on `T_STATES`, as BKM was read. Every τ → "timing at the matched size"; none →
  "none at the matched size"; otherwise "mixed". Refused if H-size_X fails or an onset is at 256 on
  either grid; an empty gate raises.
- **R_grid** over the gated τ: all "same" → "the same run on the finer grid"; "same" or "shortened"
  only → "the same onset, a gap inside the run"; all "split" → "split"; all "F only" → "on the finer
  grid only"; all "neither" → "none on either grid"; otherwise "mixed".
- **R_j** (**revised on #400, finding 2**: the "none" branch, which the lean calls plausible, now reads
  the finer grid too, and names BKM's own one-prompt pass):

| R_scale | R_grid | R_j | what it does to (h)'s "timing" |
|---|---|---|---|
| timing | the same run | "timing holds: at the matched size and on the finer grid" | it stands on every scale, as a run continuous across 288–304 |
| timing | the same onset, a gap | "timing holds at the matched size; on the finer grid from the same onset, with a gap inside the run" | it stands; the run is shorter than B_K↑'s grid showed |
| timing | split | "timing on B_K↑'s grid only: the run is not continuous on the finer grid" | the run (h) read joined states across a gap; (h)'s "timing" stands only as read on B_K↑'s grid, and (i) waits |
| none | on the finer grid only | "timing on the finer grid only: B_K↑'s grid misses the run at the matched size" | on BKL's own sight, BKX has one where BKL had none: "timing" holds there, and B_K↑'s grid is too coarse for it |
| none | none on either grid | "not timing at the matched size on either grid: a threshold below BKM's step, run spread, or BKM's own one-prompt pass, not told apart" | (h)'s "timing" is qualified: a step ≈ 1.8 % smaller than BKM's loses it; one run cannot say why |
| other | | "mixed: no label" | unchanged, with that disclosed |

**Withdrawn 2026-11-30, after U1 (`/challenge-pr` on #401, finding 3): the "on the finer grid only"
row's right-hand column.** B_K↑'s grid (256 + offsets) and BKL's (288 + offsets) are already matched
by offset from each arm's branch, so B_K↑'s grid is the one on which BKX and BKL are compared like for
like. The finer grid adds states for BKX that BKL's own saves have no counterpart to (BKL's 321–328 are
unsaved), so "BKX has one where BKL had none" compares unmatched grids, and the row cannot mean
"timing holds there". The label (left columns) is frozen and stands as the reading. What it says is in
`status-C.md` "C8′ (j) unit 1". `compare`'s "F only" also checks presence, not onset (#401, finding 2):
a finer-grid run far after the overshoot would read the same. In U1 the onset is 280, as on BKM, so
this did not decide the label.

- **Beside, never read**: per τ and per grid, the most prompts in the majority at each state, and the
  margin (the fewest prompts whose loss at one state ends the first qualifying run short; a lower bound
  when a prompt violates several transitions). On BKM's own records it gives (h)'s "1 prompt, 4 of 7 at
  304" at all three gated τ (known-answer test).
- **Two of three τ read alike.** On BKM's records, τ 9.61e-5 and 1e-4 give the same matrices, so "at
  every gated τ" is two distinct readings there, not three (#400, question 4; pre-existing in (h),
  disclosed here). BKX's per-τ tables will show whether that holds for it too.
- **Lean: none.** BKD repeated B_K↑ exactly, so run noise looks small. But BKX's step is ≈ 1.8 %
  smaller than BKM's, and BKM's 304 was the least majority there is. So "none" on B_K↑'s grid is
  plausible, and then the finer grid decides between the two "none" rows. Nothing is known about
  289–300.
- **Not registered** (tier 1, as (h); D2 below).

## Exit condition and budget

**(j) closes when** R_scale, R_grid and R_j are each read or refused with the cause named. **Or at the
budget: 1 unit + close-out** (this U0 is the opening, writing and code only). GPU ≈ 1.2–1.4 h:
placement 1–5 × ≈ 8 min, BKX 272 → 384 ≈ 50 min, records on 21 states (≈ 10 min). **Disk:** 21 saves
× 270 MB ≈ 5.7 GB, plus up to 4 rejected trials (≈ 2.5 GB each), to `Mets_hdd_storage/c8p/j/` (the
folder holds 143 GB, under its 250 GB cap). Rejected trials are deleted at the close-out once
`place.json` records their drift.

**(h)'s checkpoints are not read here** (#400, finding 4). ROADMAP §8 C8′ (j) and (h)'s close-out
kept BKM and BKD (14 GB) because "(j) can branch from them". They hold weights only, and their one
optimizer state is at 384, so nothing branches from them exactly; BKX starts from A0's 256 as BKM did.
Whether to keep them (they are (h)'s records' sources) is the user's call, with the stopped BKD.

## Carried in

| item | from | here |
|---|---|---|
| the harness list's holes (roots, partial prompt sets, fingerprints, orphans, empty gate) | ROADMAP §8 C8′ | closed as in `c8ph` (the same code, copied; `c8ph.py` is not edited, since its hash is in (h)'s records) |
| a KU rule on the trained state reads every update | (h)'s close-out | not triggered: no KU is read |
| the two `c2_seeds` refusals | Blocked 181 (ii) (a) | **not triggered**: no centred tolerance arm is derived |

## Decisions (Claude's choices marked, each yours to overrule)

- **D1, which test.** (a) One arm at the matched size, saved on the finer grid (**taken**: one run tests
  the scale and the grid, ≈ 1.2 GPU-h, inside Blocked 189 (a)'s ≈ 1 GPU-h). (b) A BKM re-run (c 1.4227)
  on the finer grid: it tests the grid on the run (h) read, not the scale. (c) Both to 384, ≈ 2.3
  GPU-h. **(d) BKX, plus a BKM re-run 256 → 320 only on the finer grid** (≈ +0.6 GPU-h; #400,
  question 2): the only design that tests the finer grid on the run (h) actually read. Offered to the
  user, not taken, since it goes past the ≈ 1 GPU-h of the option chosen; it can run after U1 without
  changing BKX's rules.
- **D2, registration.** (a) Tier 1 (**taken**, as (h)). (b) A draft entry, the run waiting for the user.
- **D3, the matched scale.** (a) The smaller of the ratio and additive targets, with `TOL_X` a quarter
  of their gap (**taken**, after #400 finding 3). (b) The additive target alone (the first push).
  (c) (h)'s `TOL`: its band contains BKM's drift, so BKX could be BKM again.

## Worth challenging (for the PR)

1. **One arm.** A "none on either grid" reading cannot tell a threshold, run spread and BKM's
   one-prompt pass apart (D1 (d) would separate the grid from the rest).
2. **The finer grid is denser for BKX than BKL's grid was for BKL.** In updates after each branch, BKX
   is read at +33…+44, which BKL's grid skipped. BKL never had more than 3 of 7 at any state, so this
   could not change BKL's reading. A denser grid can make rule T pass (case A) as well as fail.
3. **The ratio and additive scales** both take B_K's steps from two spans (28.42 at 257–272, 28.96 at
   289–304). Taking the smaller target makes BKX no larger than BKL on either, at the cost of a harder test.
4. **The margin beside** is a lower bound. It is never read.
