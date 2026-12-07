# Track C — design: C8′ (p⁵), the early arm's own re-run noise

**Opened 2026-12-07** on the user's "keep working … at least 3hrs", from `/challenge-pr` on #471,
round 2, finding 1: an **early** overshoot may part runs more (B_K↑ − BKD, two early-overshoot runs on
another order with a save-and-resume, differ by 0.13 per item; the twin's early-step re-run by 0.000).
Claude's pick, the user's to overrule. Tier 1. Trainer **`c8pn2_train.py` unchanged** (`--arm BKM_3
--root Mets_hdd_storage/c8p/pearly`); reader `c8pearly.py` (rules in it, tested in
`tests/test_trackC_c8pearly.py`). This design is pushed before any checkpoint; the reader before any
record.

## What it is for

BKM_3 (1.4227 over 257–272, S_E 0.53 per item) is the M pair's early arm on the third order, the
contrast behind (n2)'s D3 and Blocked 225, and the smallest early dose read. Its own re-run spread is
(a) the bar any small early dose ((p′), below 1.4227) must clear, which neither 0.19 (another order,
a resumed pair) nor b_E 0.031 (the twin, no overshoot) is; and (b) the same-order noise arm (n3)
names. It also tests whether an early overshoot parts runs more than the twin (b_E 0.031) on one
order with one code path.

## The run and records

| arm | what | updates | ≈ GPU-min |
|---|---|---|---|
| BKM_3b | BKM_3 re-run, `c8pn2_train` unchanged | 257–352 | 43 |

Records: (n2)'s producer unchanged, `val`'s first 256 at BKM_3's six states (280–352), ≈ 6 GPU-min.

## The read (fixed here)

Per item at each τ, the early offsets 32, 48, 64, 96 (288, 304, 320, 352): S_a, S_b = BKM_3's and
BKM_3b's excess over BK_3; **M_E = S_b − S_a**. **b_M** = max(|lo|, |hi|) of M_E's bootstrap CI at τ
9.61e-5. b_E = 0.031 (the twin's early-step bar, (p‴)'s pinned reading).

**R_spreadE**: b_M > 2 b_E → "the early arm parts from its re-run by more than the twin does (> 2×)";
else "comparably to the twin (within 2×)".

**R_repM**: S_a and S_b each "A above" over τ with mean > max(b_E, b_M) → "BKM_3's early excess
replicates above both runs' spread"; one → "does not replicate"; neither → "within the arm's spread".

**Checks** (a failure makes the read descriptive): (p‴)'s pinned reading re-derived through its own
reader (which re-derives (n2), (p), (p″)); the re-run's `meta.json` equal to BKM_3's in every field;
lr 1.4227 × peak over 257–272 and the peak elsewhere; loss at 257 equal; BKM_3's S_a equal to (p)'s
pinned S for BKM_3 at every item and τ.

**Beside:** M_E per offset; (n2)'s D3 (M pair: S_E(BKM_3) − S_L(BKL_3)) with BKM_3b in BKM_3's place;
the two runs' loss gap per span.

**Seen before.** BKM_3's S (0.53) and every other arm's; b_E and b_L. **Lean:** R_spreadE "more than
the twin" ≈ 50 % (B_K↑ − BKD's 0.13 says yes, (p⁗)'s late pair says no); R_repM "replicates" ≈ 85 %
(0.53 is far above either bar unless b_M is large).

**Exit and budget:** R_spreadE and R_repM read; 1 unit with the close-out.

## Worth challenging

1. **One re-run of one early arm**, the smallest; a larger early overshoot may part runs more.
2. **2× as the line for "more"**: b_E is a CI width on 256 items, so a b_M up to ≈ 0.06 is read as
   comparable.
