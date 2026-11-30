# Track C — design: C8′ (h), the size-matched early arm and B_K↑ at every update

**Opened 2026-11-30** by Blocked 188 (a), taken by Claude on the user's "continue from state and do
the next 3 items" (the recommended option; yours to overrule). ROADMAP §8 C8′ (h); C8′ (a)+(b)'s
close-out carried both arms (`status-C.md` "C8′ (a)+(b) on one page", Parked 4 and 5). Scan:
`lit-C8p.md` "Addendum: C8′ (h)". Rules and constants: `c8ph_rules.py` (its docstring is the full
rule). Code: `c8ph.py`. Tests: `tests/test_trackC_c8ph.py`. All pushed before any (h) output.

## What it is for

| item | the open question | what would move |
|---|---|---|
| BKM | C8′ U1: B_K↑'s overshoot (16-update increment 0.1695) gives a transient at 257–272; BKL (0.1553) gives none at 289–304. Is BKL's null from being late or from being a little smaller? | U1's "early" becomes a timing result, or it is explained by size |
| BKD | P-SCH11 was falsified on B_K↑'s saved states (KU 2.156, 1.095, 1.361 at 260, 264, 268; nothing between). Does B_K↑'s KU dip below θ between saves? | whether P-SCH11's falsifier rests on the save grid (P-SCH11 stays scored as it is) |

## U1: both arms (GPU ≈ 1.3 h; tier 1)

- **BKM**: B_K↑'s recipe (A0's 256, A0's rebuilt moments) with c_M · 1e-3 over 257–272, then 1e-3 to
  384. c_M is **placed** so that BKM's drift at 272 from A0's 256 is within `TOL` = 0.05 × (B_K↑'s
  0.1695 − B_K's 0.1159) = 0.00268 of **`TARGET` = 0.16109**. That is U3's fraction; U3 took it of
  B_P − B_K, which is within 3.8e-4 of this gap. `TARGET` is BKL's absolute 288 → 304 step (39.492)
  over A0's ‖θ_256‖ (245.162), so BKM's step equals BKL's in parameter distance. **Revised after
  `/challenge-pr` on #397, finding 1:** the first push matched U1's 0.15529. That number is the same
  step over BKL's own ‖θ_288‖ (254.317, 3.7 % larger), so it would have given BKM a step 3.6 %
  smaller than BKL's and tilted the reading toward "size". `c8ph.check_target` recomputes all three
  numbers from the checkpoints before any trial. First guess 1.4227 (the secant through U3's trials
  c = 1.0 and 1.4658), at most 4 trials of 16 updates each. Only the drift at 272 is read during
  placement. BKM saves B_K↑'s grid (256 + C4′'s offsets ≤ 128), which rule T reads, and every update
  over 256–272 (KU beside).
- **The other scale, disclosed.** Over its own base BKM's step is ≈ 0.161 against BKL's 0.155. So a
  "timing" reading compares an equal absolute step that is 3.7 % larger in relative terms. In absolute
  terms BKL's step was already 0.950 of B_K↑'s (U1 reported 0.916 on mixed bases). So "size" would put
  the boundary between 95 % and 100 % of B_K↑'s step, which is a sharp threshold.
- **BKD**: B_K↑ itself (c = 1.5054 over 257–272), re-run **to 384** with the same saves as BKM. Its KU
  is read at every update over 256–272. Its records on B_K↑'s grid are read by rule T → **R_rep**
  (revised after `/challenge-pr` on #397, finding 3: the first push stopped BKD at 272, though it is
  the only replicate of B_K↑ on file, ≈ 50 GPU-min more). R_rep: "replicates" (a transient at every
  gated τ), "does not replicate" (none) or "partly". Unless it replicates, R_size_final carries the
  caveat "the comparison is not read". Both "timing" and "size" are read against B_K↑'s transient,
  which is one run.
- **H-size** (before rule T is read): BKM's drift at 272, re-measured, is within `TOL` of 0.16109. The
  accepted band (0.1584–0.1638) lies strictly between B_K's and B_K↑'s increments. It re-measures
  the file that placement accepted, so it is a guard against reading the wrong file, not a test (#397,
  nit). Beside: its extra over B_K in the same span (BKL's was 0.0414, B_K↑'s 0.0536).
- **R_size** (rule T at each gated τ, then over them): a transient at every τ → "timing: an
  overshoot of BKL's size right after the branch gives one"; none at every τ → "size: an overshoot of
  BKL's size gives none right after the branch either"; otherwise "mixed: no label". H-size failing
  → refused. An onset at 256 → refused. Empty gate → refused.
- **What each reading means for U1.** "timing": the same step gives one at 257–272 and none at
  289–304, so position matters beyond the step's size (on this one set of runs). "size": BKL's step
  gives none at either position, so BKL's null is accounted for by its smaller step. **Revised after
  `/challenge-pr` on #397, finding 2:** the first push said "early" would then be unsupported. That
  was wrong. BKL had B_K↑'s factor, and its step was smaller *because* it came later. So "size" means
  that timing acts through the step it yields, not that it has no effect. The boundary then lies
  between 95 % and 100 % of B_K↑'s step, right after the branch.
- **H-rep** (before BKD's KU is read): BKD at 272 is within 0.1 × (0.1695 − 0.1159) = 0.00536
  (relative distance) of B_K↑'s saved 272. That is, the re-run is closer to B_K↑ than a tenth of
  what B_K↑'s overshoot adds over B_K. For scale: BKL against B_K at 288, after 32 identical-recipe
  updates, was 0.00093. Beside: KU at B_K↑'s saved states, BKD against U2.
- **R_dense**: BKD's least KU over updates 257–272. Below θ = 0.64844 (P-SCH11's) → "below θ between
  saves"; otherwise "not below θ at any update 257–272". Refused if H-rep fails or a state is
  missing. P-SCH11 is scored as registered and is **not** re-scored by this reading. It changes no
  decision (#397, finding 3); it is kept because it is cheap once BKD runs.
- **KU's producers are fingerprinted** (#397, finding 4): `ku_<arm>.json` carries `c8ph`, `c8_stats`
  and `c8_stats_rules` hashes, and `read` refuses a file under any other.
- **Lean: none.** The scan offers none (`lit-C8p.md` addendum). On A0's state with kept moments, the
  increment boundary lies between B_K's 0.116 (none) and B_K↑'s 0.170 (transient), and BKM sits at
  0.161, 84 % of the way (on A0's base). For BKD: B_K↑'s KU moves by 1.06 between 260 and 264, so a deeper point
  between saves is plausible, but B_P's minimum (0.13) is 0.96 below B_K↑'s saved minimum.
- **Not registered** (D2 (a)). Registering would need the user before any output, and the user is
  away.

## Exit condition and budget

**(h) closes when** R_size (with R_rep) and R_dense are each read or refused with the cause named. **Or at the
budget: 1 unit + close-out** (this U0 is the opening, writing and code only). GPU ≈ 2.2 h:
placement 1–4 × ≈ 8 min, BKM 272 → 384 ≈ 50 min, BKD 256 → 384 ≈ 60 min, records and KU minutes.
**Disk:** 2 arms × 24 saves × 270 MB ≈ 13 GB, plus up to 3 rejected trials (≈ 4.6 GB each, #397 nit),
to `Mets_hdd_storage/c8p/h/` (the folder holds 124 GB, under its 250 GB cap). Rejected trials are
deleted at the close-out once `place.json` records their drift. The first BKD run, under the
pre-review code and stopped at ≈ 270 with nothing read, is in `h/stopped_BKD_c1.5054_pre397review/`.
It is not read and is deleted at the close-out.

## Carried in

| item | from | here |
|---|---|---|
| CodeRabbit on #394's four `c8p.py` holes (partial prompt sets, paths not resolved, KU files not checked for code and tables, records not fingerprinted) | C8′'s harness list | each closed in `c8ph.py` (module docstring) |
| the holes disclosed on #392 and #393 | C8's Parked 15 | `c8p`'s fixes are reused (`_drop_orphans`, `_source_ok`, the empty-gate refusals) |
| the two `c2_seeds` refusals | Blocked 181 (ii) (a) | **not triggered**: no centred tolerance arm is derived |

## Decisions (taken by Claude on the user's "do the next 3 items"; yours to overrule)

- **D1, what to match.** (a) The 16-update step, in absolute parameter distance (**taken**, as
  revised after #397 finding 1; the ROADMAP row's "its increment matches BKL's 0.155" was the same
  step on another base). (b) The extra over B_K (0.0414). This would need a B_K difference inside
  the placement loop. (c) U1's relative 0.15529, the first push. It tilts toward "size".
- **D2, registration.** (a) Tier 1 (**taken**: the user is away, and registering needs the user
  before any output). (b) A draft entry, with the run waiting for the user.
- **D3, BKM's grid for rule T.** (a) B_K↑'s grid, 256 + offsets (**taken**: the same sight as the
  arm it is compared with). (b) The dense grid. This gives finer onsets, but the comparison with
  B_K↑ would no longer be like with like.

## Worth challenging (for the PR)

1. **One run per arm**, GPU non-determinism unmeasured beyond BKL against B_K (0.00093 at 288). A
   "size" reading near a threshold could flip on a re-run.
2. **The increment is the matched quantity.** The transient may depend on something else the
   overshoot changes (the moments' state at its end, the loss at 272). Only drift is matched.
3. **H-rep's 0.00536** is a fraction picked here, not a measured spread; BKL against B_K is the only
   noise floor on file.
4. **R_dense near θ.** θ is a midpoint of a 0.07-wide gap from 7 arms (P-SCH11's). A minimum just
   below θ would read "below" on a constant that P-SCH11 itself has already falsified.
5. **BKD's KU between saves is BKD's, not B_K↑'s.** The re-run is not bit-equal. H-rep bounds the
   weights' distance, not KU's, and KU moves by ≈ 1 between 260 and 264.
