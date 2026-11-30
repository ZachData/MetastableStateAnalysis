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
  0.1695 − B_K's 0.1159) = 0.00268 of BKL's increment 0.15529: U3's rule for B_K↑, the same fraction
  of the same gap. First guess 1.3684 (the secant through U3's trials c = 1.0 and 1.4658), at most 4
  trials of 16 updates each. Only the drift at 272 is read during placement. BKM saves B_K↑'s grid
  (256 + C4′'s offsets ≤ 128), which rule T reads, and every update over 256–272 (KU beside).
- **BKD**: B_K↑ itself (c = 1.5054 over 257–272), re-run to 272 with a save at every update.
- **H-size** (before rule T is read): BKM's drift at 272, re-measured, is within `TOL` of 0.15529. The
  accepted band (0.1526–0.1580) lies strictly between B_K's and B_K↑'s increments. Beside: its extra
  over B_K in the same span (BKL's was 0.0414, B_K↑'s 0.0536).
- **R_size** (rule T at each gated τ, then over them): a transient at every τ → "timing: an
  overshoot of BKL's size right after the branch gives one"; none at every τ → "size: an overshoot of
  BKL's size gives none right after the branch either"; otherwise "mixed: no label". H-size failing
  → refused. An onset at 256 → refused. Empty gate → refused.
- **What each reading means for U1.** "timing": the same increment gives one at 257–272 and none at
  289–304, so U1's "early" is about position (on this one pair of runs). "size": a 0.155 increment
  gives none at either position, so BKL's null is accounted for by size and "early" is unsupported.
  The boundary in size then lies between 0.155 and 0.170, right after the branch.
- **H-rep** (before BKD's KU is read): BKD at 272 is within 0.1 × (0.1695 − 0.1159) = 0.00536
  (relative distance) of B_K↑'s saved 272. That is, the re-run is closer to B_K↑ than a tenth of
  what B_K↑'s overshoot adds over B_K. For scale: BKL against B_K at 288, after 32 identical-recipe
  updates, was 0.00093. Beside: KU at B_K↑'s saved states, BKD against U2.
- **R_dense**: BKD's least KU over updates 257–272. Below θ = 0.64844 (P-SCH11's) → "below θ between
  saves"; otherwise "not below θ at any update 257–272". Refused if H-rep fails or a state is
  missing. P-SCH11 is scored as registered and is **not** re-scored by this reading.
- **Lean: none.** The scan offers none (`lit-C8p.md` addendum). On A0's state with kept moments, the
  increment boundary lies between B_K's 0.116 (none) and B_K↑'s 0.170 (transient), and BKM sits at
  0.155, 73 % of the way. For BKD: B_K↑'s KU moves by 1.06 between 260 and 264, so a deeper point
  between saves is plausible, but B_P's minimum (0.13) is 0.96 below B_K↑'s saved minimum.
- **Not registered** (D2 (a)). Registering would need the user before any output, and the user is
  away.

## Exit condition and budget

**(h) closes when** R_size and R_dense are each read or refused with the cause named. **Or at the
budget: 1 unit + close-out** (this U0 is the opening, writing and code only). GPU ≈ 1.3 h:
placement 1–4 × ≈ 8 min, BKM 272 → 384 ≈ 50 min, BKD ≈ 10 min, records and KU minutes. **Disk:**
≈ 41 saves × 270 MB ≈ 11 GB, plus up to 3 rejected trials (≈ 2 GB each), to
`Mets_hdd_storage/c8p/h/` (the folder holds 124 GB, under its 250 GB cap). Rejected trials are
deleted at the close-out once `place.json` records their drift.

## Carried in

| item | from | here |
|---|---|---|
| CodeRabbit on #394's four `c8p.py` holes (partial prompt sets, paths not resolved, KU files not checked for code and tables, records not fingerprinted) | C8′'s harness list | each closed in `c8ph.py` (module docstring) |
| the holes disclosed on #392 and #393 | C8's Parked 15 | `c8p`'s fixes are reused (`_drop_orphans`, `_source_ok`, the empty-gate refusals) |
| the two `c2_seeds` refusals | Blocked 181 (ii) (a) | **not triggered**: no centred tolerance arm is derived |

## Decisions (taken by Claude on the user's "do the next 3 items"; yours to overrule)

- **D1, what to match.** (a) The 16-update increment (**taken**: the ROADMAP row's "so its
  increment matches BKL's 0.155"; BKM's extra over B_K then lands near BKL's 0.041 too, beside).
  (b) The extra over B_K (0.0414). This would need a B_K difference inside the placement loop.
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
