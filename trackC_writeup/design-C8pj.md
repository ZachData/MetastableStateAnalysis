# Track C — design: C8′ (j), "timing"'s margin

**Opened 2026-11-30** by Blocked 189 (a), the user's ("open C8′ (j)"). ROADMAP §8 C8′ (j); C8′ (h)'s
close-out carried it (`status-C.md` "C8′ (h) on one page", Parked 1). Scan: `lit-C8p.md` "Addendum:
C8′ (j)". Rules and constants: `c8pj_rules.py` (its docstring is the full rule). Code: `c8pj.py`.
Tests: `tests/test_trackC_c8pj.py`. All pushed before any (j) output.

## What it is for

(h) read "timing" (R_size, tier 1): BKM, an overshoot over 257–272 whose 16-update step equals
BKL's in absolute distance, gives a transient at every gated τ (onset 280, run to 304), while BKL's
at 289–304 gives none. Two things qualify it:

| item | what (h) found | what (j) asks |
|---|---|---|
| the margin | BKM's run is 280, 288, 304 on B_K↑'s grid, with 4 of 7 at 304. One prompt fewer there and the run spans 8 updates, under `SPAN_MIN` 16, so R_size would read "size". B_K↑'s grid saves nothing between 288 and 304 | is the run continuous where it was thin? Rule T on a grid with 289, 290, 292, 296, 300 (BKL's) |
| the scale | on D1 (b)'s scale, the extra over B_K's own step in the same span, BKM's is 11.03 against BKL's 10.53 (4.7 % more) | does an overshoot whose extra over B_K equals BKL's still give one right after the branch? |

## U1: one arm, BKX (GPU ≈ 1.2 h; tier 1)

- **BKX**: BKM's recipe (A0's 256, A0's rebuilt moments) with c_X · 1e-3 over 257–272, then 1e-3 to
  384. c_X is **placed** so that BKX's drift at 272 from A0's 256 is within `TOL_X` of **`TARGET_X`
  = 0.158882**: B_K's own 256 → 272 step (28.420) plus BKL's absolute extra over B_K at 289–304
  (39.492 − 28.960 = 10.532), over A0's ‖θ_256‖ (245.162). So BKX's extra over B_K in its span equals
  BKL's in its span, in parameter distance. `c8pj.check_target` recomputes all five inputs from
  the checkpoints before any trial.
- **`TOL_X` = 0.25 × ((h)'s target − `TARGET_X`) = 0.00055.** (h)'s `TOL` (0.00268) is wider than the
  gap between the two targets (0.0022), so it could not tell BKX from BKM. At a quarter of the gap the
  accepted band (0.15833–0.15943) excludes BKM's realised 0.16090, so BKX's step is strictly smaller
  than BKM's: 98.3–99.0 % of BKL's absolute step, against BKM's 99.9 %.
- **Placement**: first guess 1.4038, the secant through U3's c = 1.0 (B_K's recipe, 0.11592) and
  (h)'s c = 1.4227 (0.16090), the two known trials that bracket the target. Then the secant against
  the nearer known trial on the other side, then on the last two own trials. At most 4 trials of 16
  updates; c in [1.0, 1.4227]. Only the drift at 272 is read during placement.
- **Saves**: `F_STATES`, B_K↑'s grid (256 + C4′'s offsets ≤ 128) ∪ BKL's (288 + the same offsets
  ≤ 96). That adds 289, 290, 292, 296, 300, 312 and 368. No dense saves: no KU is read.
- **H-size_X** (a guard, before rule T is read): BKX's drift at 272, re-measured from the saved file,
  is within `TOL_X` of `TARGET_X`. Beside: its absolute extra over B_K, BKL's, BKM's; its step over
  BKL's and over BKM's.
- **R_scale**: rule T on `T_STATES` (B_K↑'s grid, as BKM was read), at each gated τ, then over them:
  every τ → "timing on D1 (b)'s scale"; none → "none on D1 (b)'s scale"; otherwise "mixed". Refused if
  H-size_X fails or an onset is at 256; an empty gate raises.
- **R_grid**: rule T on `F_STATES`. Rule T's runs are of consecutive states, so the added states can
  only split a run, never join two. "None on the finer grid" where R_scale read "timing" means the
  run on B_K↑'s grid joined states with a gap between them.
- **R_j** over both:

| R_scale | R_grid | R_j | what it does to (h)'s "timing" |
|---|---|---|---|
| timing | a transient | "timing holds: at D1 (b)'s scale and on the finer grid" | it stands, now not on one prompt's sparse-grid margin, and not inside the 4.7 % gap |
| timing | none or mixed | "timing on B_K↑'s grid only" | the run was a sparse-grid join; (h)'s "timing" stands only as read on B_K↑'s grid, and (i) waits |
| none | any | "not timing at D1 (b)'s scale: a threshold in the 4.7 % gap, or run noise, not told apart" | (h)'s "timing" is qualified: a step 1.3 % smaller loses it; one run cannot say whether that is a threshold or noise |
| mixed | any | "mixed: no label" | unchanged, with that disclosed |

- **Beside, never read**: per τ and per grid, the most prompts in the majority at each state of the
  onset's run, and the margin (the fewest prompts whose loss at one state ends the run short). The
  margin code gives (h)'s "1 prompt, 4 of 7 at 304" on BKM's own records (known-answer test).
- **Lean: none.** BKD repeated B_K↑ exactly, so run noise looks small, and BKX's step is only 1.3 %
  smaller than BKM's (0.9 % at the band's top). That argues for "timing" on B_K↑'s grid. But BKM's
  304 is the least majority there is, and BKX is a little smaller, so 3 of 7 there is plausible. On
  the finer grid nothing is known about 289–300.
- **Not registered** (tier 1, as (h); D2 below).

## Exit condition and budget

**(j) closes when** R_scale, R_grid and R_j are each read or refused with the cause named. **Or at the
budget: 1 unit + close-out** (this U0 is the opening, writing and code only). GPU ≈ 1.2 h: placement
1–4 × ≈ 8 min, BKX 272 → 384 ≈ 50 min, records on 21 states (≈ 10 min). **Disk:** 21 saves × 270 MB
≈ 5.7 GB, plus up to 3 rejected trials (≈ 2.5 GB each), to `Mets_hdd_storage/c8p/j/` (the folder
holds 143 GB, under its 250 GB cap). Rejected trials are deleted at the close-out once `place.json`
records their drift.

## Carried in

| item | from | here |
|---|---|---|
| the harness list's holes (roots, partial prompt sets, fingerprints, orphans, empty gate) | ROADMAP §8 C8′ | closed as in `c8ph` (the same code, copied; `c8ph.py` is not edited, since its hash is in (h)'s records) |
| a KU rule on the trained state reads every update | (h)'s close-out | not triggered: no KU is read |
| the two `c2_seeds` refusals | Blocked 181 (ii) (a) | **not triggered**: no centred tolerance arm is derived |

## Decisions (yours; Claude's choices marked, each yours to overrule)

- **D1, which test.** (a) One arm on D1 (b)'s scale, saved on the finer grid (**taken**: one run
  tests both the scale and the grid, ≈ 1.2 GPU-h, inside Blocked 189 (a)'s ≈ 1 GPU-h). (b) A BKM
  re-run (c 1.4227) on the finer grid: it tests the grid and run noise at BKM's own size, not the
  scale. (c) Both, ≈ 2.3 GPU-h: separates noise from the scale, but doubles the budget the user chose.
- **D2, registration.** (a) Tier 1 (**taken**, as (h)). (b) A draft entry, the run waiting for the user.
- **D3, `TOL_X`.** (a) A quarter of the gap between the two targets (**taken**). (b) (h)'s `TOL`: its
  band contains BKM's drift, so BKX could be BKM again.

## Worth challenging (for the PR)

1. **BKX differs from BKM by 1.3 % in step.** A "none" reading cannot tell a threshold in that gap from
   run noise (D1 (c) would). A "timing" reading is a near-replicate as much as a scale test.
2. **The finer grid is stricter for BKX than BKL's grid was for BKL.** In updates after each branch,
   BKX is read at +33, +34, +36, +40, +44; BKL's grid (288 + offsets) skips +33–+44. BKL had at most 3
   of 7 at every state, so the extra sight could not have changed its reading, but the two grids are
   not like with like in relative time.
3. **D1 (b)'s scale differences B_K's steps from two different spans** (28.42 at 257–272, 28.96 at
   289–304). "Extra over B_K" assumes the overshoot adds to B_K's step, not to some other baseline.
4. **The margin beside** counts the most prompts on one transition; a prompt can violate several, so
   the true count to break a state can be larger. It is never read.
