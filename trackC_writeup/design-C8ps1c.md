# Track C — design: C8′ (s1′c), (s1′b)'s weight patching on BKM_3's re-run: the dose's or the arm's?

**Opened 2026-12-08** on the user's "continue from state for at least 5hrs" (STATE Blocked 226,
recommended (e) (s1′c) while 224 is unfrozen). Claude's pick, the user's to overrule. Tier 1,
description of an intervention on saved weights (no training). Scan: `lit-C8s.md` (as (s1); no new
id). Code `c8ps1c.py`, a wrapper that runs (s1)'s `c8ps1.py` unchanged through (s1′b)'s `c8ps1b.py`
with the arm swapped again (tested in `tests/test_trackC_c8ps1c.py`). **This design is pushed before
any hybrid's forward pass.**

## What it is for

(s1′b) found BKM_3's excess (1.4227 over 257–272, order 3) carried by the MLPs as a set, like
BKd158_3's at 1.58, but **which blocks and which MLPs are needed differed** (P_L "jointly needed",
B1 and B5, where (s1) read "mixed", B0; P "mixed", M1, where (s1′a) read "jointly needed", M0 and M1),
with BKM_3's CIs clear of BKd158_3's points. Its "Not established": whether that difference is the
dose's or the arm's, one arm per dose. BKM_3's re-run BKM_3b ((p⁵), `c8p/pearly/BKM_3`, the same
code, seed and order; its excess 0.61 per item against 0.53, the pair parting ≈ 2.2× more than the
twin's) is a second arm at the same dose. Patching it against the same twin separates the two.

**Correction to the costing (2026-12-07, ROADMAP §10 45 and `design-C8ps3.md` (s2⁗)):** the re-run
saved every state (256, 272, 280, 288, 304, 320, 336, 352 under `pearly/BKM_3/ckpt`, populated,
2.1 GB; its 256 is byte-identical to BKM_3's, its 288 differs), not only 256; no re-run is needed.

## What changes from (s1′b), and nothing else

| | (s1′b) | (s1′c) |
|---|---|---|
| A (arm) | BKM_3, `c8p/n2/BKM_3` | **BKM_3b, `c8p/pearly/BKM_3`** |
| A's stored records | (n2) `2026-12-06-n2/records/BKM_3` | **(p⁵) `2026-12-07-pearly/records/BKM_3b`** |
| A's pinned S | (p)'s reading, sha `39d72f9dc72f` | **(p⁵)'s reading, sha `d1da4ace88f3`** (its `S` holds BKM_3b) |
| B (twin) BK_3, states 288–352, items, τ, forward path, builder, R_loc, thresholds, bootstrap | | unchanged |
| partitions | P_M, P, P_L | the same |
| check 1 (builder) | covered L and M only (P recorded after, `p_builder.json`) | **covers P inside the run**: the wrapper's `builder_check` adds (s1′b)'s `c8ps1bp.check_state` and refuses on a fail |

The wrapper sets, through `c8ps1b.install()` and then its own: `c8ps1.ARM = "BKM_3b"`, `A_ROOT`,
`P_OUT` (the pinned S's directory) and `P_READING_SHA`, `stored` (A from (p⁵), B from (n2)),
`builder_check`, and `code_sha` = the hash of `c8ps1.py`, `c8ps1b.py`, `c8ps1bp.py` and `c8ps1c.py`
together. Records go to `data/trackC/c8p/2026-12-08-s1c`. Order of runs: `ka`, P_M and P, P_L
(≈ 2 h 17 min by (s1′b)'s rate); all three run and are read whatever P_M reads.

## The read (fixed here)

**R_loc per partition** at τ 9.61e-05: (s1)'s rule verbatim (see `design-C8ps1b.md`), CIs and
"marginal" as there.

**R_home, the dose or the arm** (new; pure function `r_home`, tested). Inputs: ν and its 95 % CI per
group of P_L (B0 … B5, E) and P (M0 … M5), for BKM_3 (the (s1′b) reading, pinned sha
`71e9ec48abeb`) and BKM_3b (this read); ν per group for BKd158_3 ((s1)'s reading `73227cbe6dc3` for
P_L, (s1′a)'s `s1/p/reading.json` `5da9351c7e52` for P). Computed from these records, not typed in:

- D = the groups where BKM_3's ν CI excludes BKd158_3's ν (the groups where (s1′b) saw a different
  home). Its side, per group: + if BKM_3's ν is above BKd158_3's, − below.
- For G in D, G *replicates* if BKM_3b's ν CI excludes BKd158_3's ν on G's side.
- k = the number of D's groups that replicate; f = k / |D|.

| condition | R_home |
|---|---|
| a check failed (either reading's `pass` false, or this run's) | descriptive (a check failed) |
| D empty | "no difference to attribute" |
| f ≥ 0.8 | **"the dose's"**: BKM_3b's homes differ from BKd158_3's as BKM_3's do |
| f ≤ 0.2 | **"the arm's"**: BKM_3b's homes do not differ from BKd158_3's as BKM_3's do |
| else | "partly the dose's" (the groups that replicate named) |

E is in P_L and is identical to P_M's E; it is counted once (in P_L).

**Seen before.** (s1′b)'s reading on BKM_3 (D, as computed from it, is, by hand from the two
readings, B0 … B5 and M0, M1, M2, M4, M5, eleven groups, E and M3 not: (s1′b)'s page listed six,
"B0, B1, B5, M0, M2 and M5", and missed B2, B3, B4, M1 and M4, whose CIs also exclude BKd158_3's points;
the code computes D, the page's list is not an input); BKM_3b's S (0.61) and its pairing with BKM_3 from (p⁵). Not seen: any hybrid of BKM_3b.

**Beside (described, no label):** σ and ν per group for the three arms; the per-transition excess of
BKM_3b (BKM_3's is ≈ 80 % at T5, BKd158_3's spread over T3–T5: if BKM_3b's sits as BKM_3's, the
"in step with where the excess sits" reading of (s1′b) gets a second arm); the labels of R_loc
against BKM_3's; ‖A_G − B_G‖ per group for BKM_3b against BKM_3's.

**Lean:** R_home "the dose's" ≈ 40 %, "partly" ≈ 40 %, "the arm's" ≈ 20 % (the two BKM runs share
everything to 256 and their excesses are close, 0.53 and 0.61, but the pair parts ≈ 2.2× more than
the twin's, and the shares of a small S are noisy). P_M "concentrated in MLP" ≈ 75 %.

**Exit and budget:** R_loc on P_M, P, P_L and R_home; 1 unit with the close-out; ≈ 2.3 GPU-h of
forward passes.

**Not established by design:** one re-run, so "the dose's" is two arms at one dose against one arm at
another (BKd158_3 has no patched re-run); where the excess is carried at s, not how it got there; a
"replicates" is against BKd158_3's point, not its CI (as (s1′b)'s bar).

## Worth challenging

1. **R_home counts sides against BKd158_3's points**, not a paired BKM_3b − BKM_3 difference: a
   paired bootstrap would need both runs' hybrids resampled together inside one read; the pointwise
   bar is (s1′b)'s, so the two readings use one bar. Rejected: a per-group "BKM_3's point inside
   BKM_3b's CI" consistency count (it rewards wide CIs).
2. **The 0.8 / 0.2 cuts** on f, with |D| ≈ 10: one or two groups decide between labels.
3. **A third wrapper level** (c8ps1c over c8ps1b over c8ps1), to keep the earlier hashes and records
   valid; the alternative, parametrising `c8ps1.py`, orphans (s1)'s and (s1′b)'s records.
4. **No `tools.design_preflight` report**: R_loc is (s1)'s, unchanged; R_home is a count over existing
   CIs, not a statistic with a null to calibrate.
