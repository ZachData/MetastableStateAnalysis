# Track C — design: C8′ (s1′d), a re-run of BKd158_3, patched: the other dose's run noise

**Opened 2026-12-08** in the same session as (s1′c) (the user's "continue from state for at least
5hrs"; STATE Blocked 226 (e)). Claude's pick, the user's to overrule. Tier 1. **Pushed before the
re-run's first update.** It completes (s1′c)'s "Not established by design": (s1′c) has two runs at
1.4227 against one at 1.58, so a "the dose's" there would still rest on BKd158_3's one run. Chosen
before (s1′c)'s read, whatever it reads: either way the 1.58 side's run noise is unmeasured.

## What runs

| step | what | code | cost |
|---|---|---|---|
| U1 train | BKd158_3 re-run: `c8pp_train train --arm BKd158_3 --root c8p/s1d`, **unchanged** (as (p⁵) re-ran BKM_3 with `c8pn2_train`) | `c8pp_train.py` | ≈ 45 GPU-min (96 updates), alongside (s1′c)'s CPU-bound hybrids |
| U1 check | the re-run's `meta.json` equal to BKd158_3's in every field; its log covers 257–352; lr = 1.58 × peak over 257–272 and the peak after; loss at 257 equal to BKd158_3's within `c8pop_twin.LOSS0_TOL` (both start from A0's 256) | `c8ps1d.py check` | CPU |
| U1 rerun-records | (n2)'s producer `c8pn2._record` on 256 `val` items at the six states 280–352 (`EARLY6`), labelled **BKd158_3b** | `c8ps1d.py rerun-records` | ≈ 5 GPU-min |
| U1 S | S per item for BKd158_3b by (p)'s path (`c8pp.counts_new`'s count, `c8pop_rules.excess` against (n2)'s BK_3 through `c8pp.n2_reread`, `c8pp_rules.s_of`); **the same path on (p)'s BKd158_3 records must reproduce (p)'s pinned S** (sha `39d72f9dc72f`) or it refuses | `c8ps1d.py s` → `rerun/reading.json` | CPU |
| U2 patch | (s1′c)'s wrapper with A = BKd158_3b (`c8p/s1d/BKd158_3`), its records and the U1 S pinned by sha (a constant set in `c8ps1d.py` after U1 S, before any hybrid); P_M, P, P_L; P's builder inside check 1 | `c8ps1d.py ka / records / read` | ≈ 1 h 40 min |

## The read (fixed here)

**R_loc** per partition: (s1)'s rule, verbatim. **R_home′, the 1.58 side** (`c8ps1c.r_home`'s logic
mirrored, pure function `r_home_d`, tested): D and its sides as in (s1′c) (BKM_3's ν CI against
BKd158_3's ν point, from the same pinned readings); G in D *replicates* if BKd158_3b's ν CI excludes
**BKM_3's** ν point on the side opposite G's (BKd158_3b differs from BKM_3 as BKd158_3 does); f′ =
k′ / |D|; f′ ≥ 0.8 "the dose's", f′ ≤ 0.2 "the arm's", else "partly"; a failed check → descriptive.

**The joint label (beside R_home and R_home′, fixed here):** both "the dose's" → "the homes differ
by dose (one re-run at each dose)"; either "the arm's" → "the per-block homes are not stable across
runs at this S"; else "mixed".

**Beside:** σ, ν per group for all four arms; the per-transition excess of BKd158_3b against
BKd158_3's spread over T3–T5; S's mean (BKd158_3's 5.00).

**Lean:** P_M "concentrated in MLP" ≈ 80 % (S 5.00 is ten times BKM_3's, so the CIs are narrow);
R_home′ "the dose's" ≈ 50 %, "partly" ≈ 35 %, "the arm's" ≈ 15 %.

**Exit and budget:** R_loc, R_home′ and the joint label; 1 unit with the close-out; ≈ 2.5 GPU-h. If
the session ends before U2, U1's run and records stay and U2 is carried.

**Not established by design:** one re-run at each dose; two doses; homes at s, not how they arose.

**Added 2026-12-08, after (s1′c)'s read and before any read of this unit's hybrids** (58 of 144 made,
none opened): ‖BKd158_3 − BKd158_3b‖ is 0.08 at 288 against ‖BKd158_3 − BK_3‖ 31.8 (0.25 %), and 8.9
against 58.9 at 352 (15 %); the two runs share 256 and differ by GPU nondeterminism only. So R_home′
tests the homes against nondeterminism, mostly at 352, not against another arm, and the lean on "the
dose's" is too low (written without this number; `LESSONS.md` 6, 2026-12-08). The rule and the labels
are unchanged; the joint label's "differ by dose" is read as "stable under nondeterminism at each dose".

## Worth challenging

1. **Mirrored replication against BKM_3's point**, not against BKd158_3's own: the question is
   whether the *difference* between doses survives a re-run at each, so each re-run is scored
   against the other dose.
2. **The re-run is chosen before (s1′c)'s read**, to use the idle GPU; had (s1′c) read "the arm's",
   this unit would still be needed (to say whether 1.58's homes are stable).
3. **U1 S's self-check** reproduces (p)'s pinned S with (p)'s path before trusting it on the re-run;
   (s1′c) instead had (p⁵)'s independent reading.
