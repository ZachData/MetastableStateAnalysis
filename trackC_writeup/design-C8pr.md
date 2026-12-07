# Track C — design: C8′ (r), the onset states' curvature and the overshoot's weight step

**Opened 2026-12-07** on the user's "keep working after that for at least 3hrs": the item carried at
(p″)'s close as "beside (c), what makes the early state respond more" (`status-C.md` "C8′ (p″) on
one page", Parked 2; `/challenge-pr` on #470, finding 1), lettered (r) here. Claude's pick, **the
user's to overrule**. Tier 1, description: it names a candidate mechanism, it does not test one.
Code `c8pr.py`, rules `c8pr_rules.py`, tests `tests/test_trackC_c8pr.py`, all pushed before any λ or
displacement is computed. No training.

## What it is for

At the same factor an overshoot moves the loss ≈ 7× more early (257–272) than late (289–304)
((p″): 0.85 against 0.12 over +1–16 at 1.58), and early's transient is ≈ 50× late's. Two candidate
reasons, each measurable on saved states without training:
- **curvature:** the state at 256 (A0's, trained at its warmup rate 1.79e-4) may be sharper than
  the state at 288 (32 updates at the peak 1e-3), so the same step climbs more loss. U2's stored raw
  λ on B_K↑'s order falls 78.6 → 14.9 from 260 to 288 (`status-C.md` "C8 unit 2"); the third
  order's states were never measured, and 256 itself never was;
- **the step's size in weights:** the same factor may move the weights by a different amount early
  and late ((p″)'s D3, open).

## The measurements

**λ_raw** = the top eigenvalue (by magnitude) of the Hessian of the mean next-token loss on U2's
fixed batch (`c8_sharp.held_batch`, sha `2617595f4539`), by U2's code unchanged (`c8_sharp.hvp_fn`,
`power`; its gate passed 2026-11-27), float32 on the GPU, at:

| state | why | ≈ GPU-min |
|---|---|---|
| 256 (one file for every arm and order: sha256 `9e627abee864…`) | the early onset | 2.3 |
| BK_3 at 280, 288, 304 | the twin through the late onset (third order) | 7 |
| BKL_3 at 288 | a second draw of the late onset state (same recipe to 288) | 2.3 |
| B_K at 288 (`HDD_1TB/mets_data/c4pdf/BK`) | **known answer**: U2 stored 14.94 | 2.3 |

**Displacement** (CPU, weights only): d(arm, s) = ‖θ_arm(s) − θ_BK_3(s)‖₂ over all parameters, at
offset +24 and +32 from each onset: early arms at 280, 288 (BKup_3 1.5054, BKd158_3 1.58), late arms
at 312, 320 (BKL_3 1.5054, BKLd158_3 1.58). **Null:** d(BK_3b, s) at the same four steps (BK_3's
same-code re-run, (p‴)).

## The read (rules fixed here)

**R_curv** on ρ = λ_raw(256) / λ_raw(BK_3 at 288):

| condition | R_curv |
|---|---|
| the known answer is off by more than 5 % of 14.94, or any power iteration unconverged | descriptive: the instrument failed its check |
| ρ ≥ 2 | the early onset state is sharper than the late one (≥ 2×) |
| ρ ≤ 0.5 | the late onset state is sharper (≥ 2×) |
| otherwise | the onset states' curvature is comparable (within 2×) |

**R_disp** at 1.58, offset +24, κ = d(BKd158_3, 280) / d(BKLd158_3, 312):

| condition | R_disp |
|---|---|
| either arm's d is not above the re-run's d at its step | not above re-run noise: not read |
| κ ≥ 1.5 | the same factor moves the weights more early (≥ 1.5×) |
| κ ≤ 1/1.5 | the same factor moves the weights more late (≥ 1.5×) |
| otherwise | the same factor moves the weights comparably early and late |

**Beside, described only:** λ_raw at 280 and 304 and on BKL_3 at 288 (the late onset's second
draw); κ at +32 and at 1.5054; the re-run's d at each step; the quadratic scale ½ λ_raw d² early and
late at 1.58, +24, and its ratio set beside the observed loss ratio (0.85 / 0.12, (p″)). The
quadratic scale is an upper bound on the curvature term (d need not lie along the top eigenvector),
so it is a size check, not a test.

**Seen before this design.** U2's raw λ on B_K↑'s order (above); every arm's loss and counts; no
λ or weight distance on the third order or at 256. **Calibration:** the instrument's gate passed in
U2 (planted spectra, fp64 HVP); the known answer re-measures one stored state.

## Lean

R_curv "early sharper" ≈ 85 % (B_K↑'s order's 78.6 at 260 already, 5× over 288), comparable ≈ 12 %,
a check failure ≈ 3 %. R_disp: comparable ≈ 50 %, more early ≈ 40 %, more late ≈ 5 %, not above
noise ≈ 5 %.

## Exit condition and budget

**Exit:** R_curv and R_disp read (or the check fails). **Budget:** 1 unit with the close-out (≈ 16
GPU-min, CPU minutes). Closes at budget whatever it reads.

## Decisions (Claude's, each the user's to overrule)

- **D1 Raw λ, not Adam's preconditioned λ_P**: λ_P needs v at each state, and the third order's
  arms saved none; raw λ needs weights only. U2's λ_P on BK2 (B_K↑'s order: 7.6× 38/η at 256, 2.5×
  at 288) is quoted beside, not re-measured.
- **D2 The twin's states**, not the arms': the question is what the step lands on.
- **D3 Thresholds 2× and 1.5×** placed before any number: a factor that could matter against a 7×
  loss gap, and above U2's power-iteration tolerance.
- **D4 No literature scan**: the catapult / edge-of-stability reading this leans on (a state tuned
  to a lower rate is above the new rate's stability bound) was named in C8's U2 write-up from
  C8's scan; nothing new is claimed.

## Worth challenging (for the PR)

1. **The lean is high (85 %)**: R_curv mostly replicates U2 on another order and at 256. Its new
   content is 256 itself and the third order, where the dose arms ran.
2. **Raw λ is not the quantity Adam's stability depends on** (D1).
3. **Displacement after the window** (+24) includes 8 updates of the arm's own dynamics, not the
   window's step alone; the twin has no state at 272.
