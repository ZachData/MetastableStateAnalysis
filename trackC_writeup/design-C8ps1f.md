# Track C — design: C8′ (s1′f), dose against excess size in the homes

**Opened 2026-12-08** (20:23) on the user's "continue from state for 1hr" (STATE Blocked 226 (e) and 227,
recommended "(s1′f) first"; 224 is unfrozen). Claude's pick, the user's to overrule. Tier 1,
description of an intervention on saved weights plus one or two new arms. Scan: `lit-C8s.md` (as
(s1); no new id). Trainer `c8ps1f_train.py` (a copy of `c8ps1e_train.py`'s loop with a window per
arm), tests `tests/test_trackC_c8ps1f_train.py`. The wrapper `c8ps1f.py` (U1 S, U2 patching, U3
R_size) comes after this design and before any of the new arm's records. **This design is pushed
before the new arm's first update.** Budget: 2 units (this one: design, trainer, training; the next:
records, S, patching, read), ≈ 4 GPU-h.

## What it is for

(s1′e) found the difference between the early doses' homes on order R in direction (11 of 11 in
sign, 10 of 11 by the bar) at about half order 3's size. Its "Not established": a dose or the size
of the excess it makes. On both orders the larger dose made the larger excess (order R: BKM_R 1.4227,
S 1.06; BKd158_R 1.58, S 5.61), and BKM_R's shares moved toward 1.58's in all 11 groups as its S
doubled over BKM_3's, which a size effect would do. An arm at 1.58 whose excess is BKM_R's size
separates the two: if it puts its excess where BKd158_R does, the homes are the dose's; where BKM_R
does, the size's.

## The knob: the window's length

The dose (the factor on the rate) is held at 1.58 and the window shortened, 257–264 (8 updates)
against 257–272 (16), so less extra step is taken at the same rate. Rejected: a later onset at 1.58
(moves the timing, which is C8′'s main contrast); a different order (S at a fixed dose moved only
2× between orders 3 and R). **The cost:** the window's length is a third factor. The size-matched arm
X differs from BKd158_R in window and size together, so "the size's" below reads "the size's or the
window's". It differs from BKM_R in dose and window together, so "the dose's" reads "the factor's,
the total extra step not held".

## Inputs (checked on disk 2026-12-08)

| role | arm | weights | records |
|---|---|---|---|
| twin B | BK_R | `c8p/opp/BK_R` | (o″) `2026-12-06-opp/records/BK_R` |
| A, 1.4227 / 16, S 1.062 | BKM_R | `c8p/n1/BKM_R` | (n1); its (s1′e) reading pinned `63f02a9a0ba9` |
| A, 1.58 / 16, S 5.605 | BKd158_R | `c8p/s1e/BKd158_R` | (s1′e) `arm`; reading pinned `16f711d6f82b` |
| X, 1.58 / 8 | **BKd158h_R, new** | `c8p/s1f/BKd158h_R` | made by `c8ps1f` |

## What runs

| step | what | cost |
|---|---|---|
| U1 train | BKd158h_R: BKM_R's recipe, factor 1.58 over 257–264 (`c8ps1f_train train --arm BKd158h_R`) | ≈ 45 GPU-min |
| U1 check | as (s1′e)'s `check`, the lr 1.58 × peak over 257–264 and the peak elsewhere | CPU |
| U1 records, S | (n2)'s producer at 280–352, 256 items; S over BK_R by `c8ps1.count_of`, with (s1′e)'s self-checks ((p)'s S for BKd158_3 reproduced) | ≈ 5 GPU-min |
| **U1 gate** | X is size-matched if S_X ∈ [0.75, 1.5] × S_BKM_R = [0.797, 1.593] (τ 9.61e-05, the bar's; revised before any of X's records, `/challenge-pr` on #476 finding 1). If not, and only if S_X < 5.605: **one** second arm X′, its span from ln S linear in span through (8, S_X) and (16, 5.605), aimed at 1.062, rounded; if that span falls outside 1–15, or S_X ≥ 5.605, or X′ misses too: close at "not size-matched", S(span) recorded, no patching (finding 2). X′ gets its own trainer file, `c8ps1f_train.py` untouched while BKd158h_R trains (its resume guard checks the hash; finding 3) | 0 or 45 GPU-min |
| U1 code (2026-12-09, before any of X's records) | `c8ps1f.py`, `c8ps1f_pins.py`, `tests/test_trackC_c8ps1f.py`, with the calibration below as tests. Two things the text above leaves open, fixed here: S_X ≤ 0 (no ln S) closes at "not size-matched"; and a consequence of the rule as written: through (8, S_X) and (16, 5.605) the aimed span is < 1 for S_X ≳ 2.2, so above that no second arm is possible | — |
| U2 patch | (s1′e)'s patching (P_M, P, P_L; B = BK_R) on the matched arm | ≈ 2.3 GPU-h |
| U3 | R_size | CPU |

**The parked cache defect** (CodeRabbit on #475: `c8ps1`'s hybrid cache is keyed by code and b*, not
the arm) is fixed in `c8ps1f.py` without touching `c8ps1.py` (whose hash (s1′e)'s readings carry):
before U2 it refuses if any hybrid under `--out` names another arm or twin, and it writes to
`<O>/<arm>`. Tested.

## The read (fixed here, before any of X's records)

**R_loc** per partition: (s1)'s rule verbatim, τ 9.61e-05.

**R_size** (pure function `r_size`, tested). G ranges over D_R, the groups where BKM_R's ν CI excludes
BKd158_R's ν point ((s1′e)'s `home.json`, `beside.D_R`: 11 groups), with side σ_G = sign(ν_M − ν_D).
The dose hypothesis puts X at BKd158_R's point ν_D. The size hypothesis puts it at
**ν_S = ν_M + w (ν_D − ν_M), w = ln(S_X / S_M) / ln(S_D / S_M)**, the point BKM_R's and BKd158_R's
shares give at X's size, linear in ln S (revised before any of X's records, `/challenge-pr` on #476
finding 1: against ν_M itself a size effect at S_X ≈ 2 read "not separated" ≈ 97 % of the time;
inside the gate |w| ≤ 0.24). With X's ν CI [lo, hi], and σ_G's sign as above (ν_S lies on ν_M's side):

| X on G | condition (σ_G > 0; mirrored for σ_G < 0) |
|---|---|
| **with the dose** | hi < ν_S (excludes the size point toward BKd158_R) and lo ≤ ν_D (does not exclude BKd158_R's point toward the size point) |
| **with the size** | lo > ν_D (excludes BKd158_R's point toward the size point) and hi ≥ ν_S |
| between | both excluded (X's CI strictly between the points) |
| neither | neither excluded |

f_d = k_dose / |D_R|, f_s = k_size / |D_R|.

| condition | R_size |
|---|---|
| a check failed, or the gate sent no matched arm | descriptive (a check failed / "not size-matched") |
| f_d ≥ 0.6 and f_s ≤ 0.2 | **"the dose's"** (the factor's, at matched excess) |
| f_s ≥ 0.6 and f_d ≤ 0.2 | **"the size's or the window's"** |
| else | **"not separated"** (the four counts and groups named) |

**Beside (described, no label):** the counts over the 7 groups of D_R that cleared (s1′e)'s bar by
more than 0.012 (B0, B2, M0, M4 dropped); the per-group ν of all three arms; X's R_loc against the
other two; X's per-transition excess against BKM_R's (≈ 54 % at T5) and BKd158_R's (spread T3–T5),
since where in depth the excess sits is a second way size or dose could show.

**Seen before.** (s1′e)'s readings and home for both order-R arms. Not seen: X at all.

**Lean** (written before X's first update): "not separated" ≈ 50 %, "the size's or the window's"
≈ 30 %, "the dose's" ≈ 20 %. Corrected reason (finding 4): the method is not the limit; with CIs as
wide as BKM_R's (≈ 0.175) the reviewer's simulation on these shares gives the right label 93–96 % of
the time under either pure hypothesis (against ν_M, at S_X = S_M). The lean is a belief that the
truth is a mix of dose and size. **Calibration (CLAUDE.md's gate), a test in `c8ps1f.py`'s suite
before any record:** on the real ν_M, ν_D and BKM_R's CI widths, planted X = ν_D reads "the dose's"
and planted X = ν_S "the size's" at S_X = 0.8, 1.06 and 1.59.

**Exit and budget:** R_size, or "not size-matched" after at most two arms; 2 units with the close-out;
≈ 4 GPU-h (one arm 45 min, records 5 min, patching 2.3 h; a second arm 45 min more). Storage ≈ 2.9 GB
per arm (BKd158_R's, with its resume state) on `Mets_hdd_storage` (60 % of the drive used). If the session ends before U3, the arm and its
S stay and the rest is carried.

**Not established by design:** one run per arm (its nondeterminism unmeasured, though (s1′c), (s1′d)
found it small on order 3); one order; the window's length confounded with size (above); homes at the
save states, not how they arose.

## Worth challenging

1. **The window as the knob.** It is the only one that keeps the factor and the onset; its cost is a
   third factor. A size-matched pair the other way (1.4227 over a longer window to reach S ≈ 5) would
   push the window past 272, into where "early" ends.
2. **The gate's width** (0.5–2×). BKM_R's S is itself one run; a narrower gate would likely need the
   second arm.
3. **G over D_R, not D3.** D_R is order R's own difference (the pair X is read against); D3's groups
   that did not replicate on R carry no gap to place X in.
4. **"Neither" counts against both labels.** Wide CIs push toward "not separated", which the lean
   expects; the alternative, nearest point wins, would always give an answer and be read too hard.


## Added after the read: no `tools.design_preflight` report (CodeRabbit on #476)

`CLAUDE.md` asks a design to cite its preflight report's sha256 before it freezes; this one does not.
The tool's populations (nulls, a trained population at an unscored step, a planted control at three
doses) do not map onto a gate on S or a placement rule on ν; the planted calibration tests in
`tests/test_trackC_c8ps1f.py` / `test_trackC_c8ps2h.py` are the only evidence of what the rule can
tell apart, and they are partial (no null population). Retrospective, as #472's (`design-C8ps3.md`).
