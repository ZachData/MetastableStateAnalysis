# Track C — design: C8′ (s1′e), the doses' homes on another data order

**Opened 2026-12-08** on the user's "continue working from state for 5 hours" (STATE Blocked 226,
recommended (e) while 224 is unfrozen; (s1′e) is the one item of (e) that is not a design question
reserved for the user). Claude's pick, the user's to overrule. Tier 1, description of an intervention
on saved weights plus one new arm. Scan: `lit-C8s.md` (as (s1); no new id). Code `c8ps1e.py` (a
wrapper over (s1′c)'s, as (s1′d)'s) and `c8ps1e_train.py` (a copy of `c8pp_train.py`'s loop with the
order and base arm changed), tests `tests/test_trackC_c8ps1e.py`. **This design is pushed before the
new arm's first update and before any hybrid.**

## What it is for

On the third data order (order 3), the two early doses put their excess in different places:
BKM_3 (1.4227) needs blocks 1 and 5 and MLP 1, BKd158_3 (1.58) block 0 and MLPs 0–1 ((s1), (s1′a),
(s1′b)); eleven groups differ beyond BKM_3's CIs. (s1′c) and (s1′d) showed that difference survives a
re-run at each dose, but those re-runs differ from the originals by GPU nondeterminism only (0.25–0.4 %
of the arm's step at 288). Their shared "Not established": **is the difference the dose's, or order 3's?**
A different data order changes every batch after 256 while keeping A0's 256, the moments, the window
and the doses. If the dose sets the homes, order R's pair differs as order 3's does.

## Inputs (checked on disk 2026-12-08)

| role | arm | weights | val records (first 256, (n2)-layout) |
|---|---|---|---|
| twin B | BK_R (peak flat, order R) | `c8p/opp/BK_R`, saves 280–384 | (o″) `2026-12-06-opp/records/BK_R` |
| A, 1.4227 | BKM_R | `c8p/n1/BKM_R`, saves 256, 272, 280–352 | (n1) `2026-12-02-n1/records/BKM_R` |
| A, 1.58 | **BKd158_R, new** | `c8p/s1e/BKd158_R` | made here, `2026-12-08-s1e/arm` |

Order R = `c8pm_train.order(1)` (perm sha `83bd16f5e932`, BKR's). No 1.58 arm exists on order R or
on order 1 (order 1 has 1.4227 and 1.5054; order R has 1.3962, 1.4227 and 1.5054), so one is trained.
Order R rather than order 1: BKM_R and BK_R come from the `c8pn_train` lineage that `c8pp_train`
copies, and the records of both are (n2)-layout `val` records.

## What runs

| step | what | code | cost |
|---|---|---|---|
| U1 train | BKd158_R: BKM_R's recipe (checked from its `meta.json`: A0's 256, B_K's moments, order R, window 257–272, saves, end 352), factor 1.58 | `c8ps1e_train train --arm BKd158_R` | ≈ 45 GPU-min |
| U1 check | its `meta.json` equal to BKM_R's in the 14 recipe fields; log 257–352; lr 1.58 × peak over 257–272, peak after; loss at 257 equal to BKM_R's within `c8pop_twin.LOSS0_TOL`; 256 byte-identical, 288 differs | `c8ps1e check` | CPU |
| U1 records | (n2)'s producer `c8pn2._record` at 280–352, 256 items | `c8ps1e arm-records` | ≈ 5 GPU-min |
| U1 S | S per item for each arm over BK_R at 288, 304, 320, 352, by `c8ps1.count_of` (the count `c8ps1.read` re-derives), one reading per arm; **refuses unless** the same count reproduces (p)'s pinned S for BKd158_3 (sha `39d72f9dc72f`), and for BKM_R its per-state mean excess equals (o″)'s (`2f9c56a91189`) at every τ (for BKd158_R, `check` passes) | `c8ps1e s --arm <A>` → `s/<A>/reading.json`, pinned in `c8ps1e_pins.py` (outside the hybrids' code hash) before any of that arm's hybrids, so BKM_R's patching can run beside the training | CPU |
| U2 patch | (s1′c)'s wrapper with A = each arm in turn, B = BK_R; P_M, P, P_L; P's builder inside check 1; one process per arm | `c8ps1e --arm <A> ka / records / read` | ≈ 2.3 h per arm; BKM_R's beside U1 |
| U3 | R_home_e | `c8ps1e home` | CPU |

## The read (fixed here)

**R_loc** per partition and arm: (s1)'s rule verbatim, τ 9.61e-05, CIs and "marginal" as there.

**R_home_e** (pure function `r_home_e`, tested). D3 and its sides are order 3's difference, computed
from the pinned readings as in (s1′c) (`c8ps1c.differing`: BKM_3's ν CI, (s1′b) `71e9ec48abeb`,
against BKd158_3's ν point, (s1) `73227cbe6dc3` for P_L, (s1′a) `5da9351c7e52` for P; eleven groups,
B0 … B5, M0, M1, M2, M4, M5). G in D3 **replicates on order R** if BKM_R's ν CI excludes BKd158_R's ν
point on G's side: the bar that defined D3, applied to order R's pair. k = replicates, f = k / |D3|.

| condition | R_home_e |
|---|---|
| a check failed (any of the five readings' `pass` false) | descriptive (a check failed) |
| D3 empty | "no difference to attribute" |
| f ≥ 0.8 | **"the dose's on both orders"** |
| f ≤ 0.2 | **"order 3's, not the dose's"** |
| else | "partly the dose's on both orders" (the groups named) |

**Beside (described, no label):** D_R, the groups where order R's pair differs by the same bar, and
which of them are new or reversed against D3; the mirrored count (BKd158_R's CI excludes BKM_R's point
on the side opposite G's, as (s1′d)'s bar); R_loc per arm against its order-3 dose; σ, ν per group;
the per-transition excess of each arm (order 3: BKM_3 ≈ 80 % at T5, BKd158_3 spread over T3–T5); S.

**Seen before.** BKM_R's per-state mean excess over BK_R from (o″) (0.56, 0.21, 0.14, 0.16 per item at
288–352; S ≈ 1.06, twice BKM_3's 0.53, so the CIs should be no wider than (s1′b)'s), read at this
design to check there is an excess to share. Not seen: any hybrid on order R, BKd158_R.

**Lean:** "partly" ≈ 45 %, "order 3's" ≈ 30 %, "the dose's" ≈ 25 % (written before any output): the
coarse result, the MLPs as a set, held on every arm read so far; the block-level homes moved between
doses on one order, and a new order changes every batch.

**Exit and budget:** R_loc for both arms and R_home_e; 1 unit with the close-out; ≈ 5.5 GPU-h
(45 min training, 5 min records, ≈ 2.3 h of patching per arm, BKM_R's beside the training).
Storage: ≈ 2.1 GB on `Mets_hdd_storage` (210 GB used of the 250 cap). If the session ends before U3,
the finished arm's reading stays and the rest is carried.

**Not established by design:** one run per dose on order R (its nondeterminism unmeasured there, as it
was before (s1′c)); two orders, so "the dose's" means stable across one change of order; homes at the
save states, not how they arose; a "replicates" is against a point, not a CI (as (s1′b)'s bar).

## Worth challenging

1. **Order R, not order 1.** Order 1 (B_K's) is the original order and has BKM and B_K↑ saved; order R
   keeps the training lineage of the order-3 arms (`c8pn_train` → `c8pn2_train` → `c8pp_train`). Either
   needs one new 1.58 arm.
2. **A new 1.58 arm rather than BKR (1.5054, saved on order R).** BKR would save 45 GPU-min, but its dose
   is not order 3's, so a mismatch could be the dose's step from 1.5054 to 1.58.
3. **The bar is one-way** (BKM_R's CI against BKd158_R's point), the bar that defined D3, so order R is
   held to order 3's test; the mirrored count is beside. With BKd158_R's S likely ≈ 4–5 its CIs are
   narrow, so the mirrored count would be the easier bar.
4. **The S self-check** reproduces (p)'s pinned S and (o″)'s BKM_R excess with `c8ps1.count_of` before
   trusting it on BKd158_R; the new arm's S has no independent reading.
