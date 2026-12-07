# Track C — design: C8′ (p‴), a late-step null for the late arms' bar

**Opened 2026-12-07** on the user's "continue from state as if it was pushed for the next three
hours": ROADMAP §8 C8′ (p‴), carried at (p″)'s close (`status-C.md` "C8′ (p″) on one page", Parked
1; `/challenge-pr` on #470, finding 5). Claude's pick on that delegation, **the user's to overrule**:
Blocked 226 (a), (b), (d) stay the user's (a registration, the 224 freeze, B7′), and (p‴) is the
cheapest open item and the one a result already on the branch leans on (D1). The paper's word stays
theirs (Blocked 225). Tier 1. Trainer: **`c8pn2_train.py` unchanged** (BK_3's own code, a new
`--root`); rules `c8pnull_rules.py`, reader `c8pnull.py`, tests `tests/test_trackC_c8pnull*.py`. This
design is pushed before any (p‴) checkpoint; the rules and reader before any (p‴) record.

## What it is for

(p″) read every late arm against a bar of 0.19 per item: the upper CI end of one same-recipe re-run's
difference (B_K↑ − BKD) on **another order** and at **early** steps (288–352, 32–96 updates after the
branch at 256). The late arms are read at 320–384, 64–128 updates after the branch, on the third
order. Re-run spread grows with updates since the branch (B_K↑ − BKD at +96 is 0.12 per item, at +32
0.01; (o′)'s table), so the right bar for late arms may be larger than 0.19, or smaller on this order.
1.70's S 0.18 sat 0.014 under the bar, and is separated from zero within the run at every τ. (p‴)
gives the late arms their own null: **BK_3 re-run from 256 to 384 with its own code and order**,
whose difference from BK_3 at the late steps is one draw of GPU re-run noise where the late arms are
read. It says whether "late flat through 1.70" holds against the right bar, and whether 1.70's 0.18 is
an excess above run noise.

## The run (the third order, seed 2)

| arm | what | updates | ≈ GPU-min |
|---|---|---|---|
| BK_3b | BK_3 re-run: `python -m trackC_writeup.c8pn2_train train --arm BK_3 --root Mets_hdd_storage/c8p/pnull` | 257–384 | 58 |

The same module, file and hash as BK_3's run (`c8pn2_train` `829c12579dae`, and every hash in BK_3's
`meta.json` "code"), the same flags (`n_micro` 512, compile), the same saves (280–384, nine states).
The only intended difference is GPU nondeterminism. `meta.json`'s "design" field will read
`design-C8pn2.md` (the module writes it); the root gets a `rerun.json` naming this design.

Records: (n2)'s producer unchanged (`c8pn2._record`), `val`'s first 256, BK_3's nine states
(`c8popp_rules.BKR_STATES`), ≈ 15 GPU-min; the arm is labelled BK_3b in its records.

## The read

**Statistic.** Per item, at each τ, **N_L = Σ_o [count_BK_3b(288 + o) − count_BK_3(288 + o)]**,
o ∈ {32, 48, 64, 96} (steps 320, 336, 352, 384): exactly (p″)'s S_L with BK_3b in the arm's place.
Beside, the early-step null on the same pair, **N_E** = the same sum at 256 + o (288, 304, 320, 352),
which is the third order's version of (p)'s bar.

**The late bar.** b_L = max(|lo|, |hi|) of N_L's bootstrap 95 % CI at τ 9.61e-5 (`c8pm_rules.boot_ci`,
its seed; the order of the pair is arbitrary, so both ends count). (p)'s 0.19 is that construction's
upper end on B_K↑ − BKD (0.13 [0.06, 0.19]).

**Presence against the late bar**, per late arm (BKL_3 1.5054, BKLd158_3 1.58, BKLd170_3 1.70): (p″)'s
`presence` with b_L in place of 0.19: **present** = "A above" over τ and mean > b_L; **below** = "B
above" and mean < −b_L; else **absent**. The twin stays BK_3, as in every earlier read.

**R_ppp**, fixed here (in order):

| condition | R_ppp |
|---|---|
| a check failed | descriptive: a check failed, nothing is worded |
| BK_3b's counts equal BK_3's at every item, late state and τ | the re-run is identical at the late steps: no run noise to set a bar; (p″) stands as read against 0.19 |
| no late arm present, none below | late flat through 1.70 against a late-step re-run of the twin |
| 1.70 present, 1.5054 and 1.58 not | a late excess at 1.70 only, above a late-step re-run |
| 1.58 present (whatever 1.70 reads) | late present from 1.58 against a late-step re-run ((p″)'s "flat" was the bar's) |
| otherwise (1.5054 present, or a "below") | late classes against the late-step re-run: as listed, no wording |

**R_bar** (one line, fixed here): b_L > 0.19 → "the late-step bar exceeds early's"; else "the
late-step bar does not exceed early's".

**Checks** (a failure makes the read descriptive):
- **(p″)'s pinned reading** (`b68cf78802c0`) re-derived: S for BKL_3, BKLd158_3, BKLd170_3 equal at
  every item and τ (through (p″)'s own reader functions, which also re-derive (n2) and (p)).
- **The re-run is BK_3's recipe (refusing):** BK_3b's `meta.json` "code", `perm_sha256`, init, saves,
  `n_micro`, compile, torch and device equal BK_3's; its logged lr is the peak at every update; its
  loss at 257 equals BK_3's to `c8pop_twin.LOSS0_TOL`; `done.json` present, no refusal.
- **Known answers through the same presence code:** BKd158_3 (early 1.58, S 5.00) reads "present"
  against b_L (the positive control: fails only if one re-run's noise reaches 4.5 per item), and
  BKL_3 reads "absent" against 0.19 (the code path (p″) ran).

**Beside, described only:** N_L and N_E per τ with CIs and per-offset means; b_L at each τ; every late
arm's S against BK_3b in BK_3's place (the other twin; S − N_L per item), classed against b_L; the
max |loss difference| between BK_3b's and BK_3's logs over 257–384 and where it first exceeds 1e-6;
(p)'s early arms (S 0.53, 0.99, 2.33, 5.00) against the third order's early bar (from N_E).

**Seen before this design.** Every late arm's S and the early arms'; (p)'s and (p″)'s bars; BK_3's
counts. Not seen: any BK_3b checkpoint, loss or count. **Before the rules were pushed** (U0, BK_3b
training, no BK_3b loss or record read; only its `meta.json`, equal to BK_3's in every field), the
reader's checked path on the seen arms: (n2), (p) and (p″) re-derived exactly; S 0.133, 0.086, 0.176
(late) and 5.00 (early 1.58); BKL_3 "absent" against 0.19. **Calibration** (`CLAUDE.md` "Calibration
gate"): the null arm is this unit's product, so there is no separate planted null; the planted effect
is BKd158_3, read through the same code as the positive control. `tools.design_preflight` is not run
(as (p″)'s D6): its null population is what this unit makes.

## Lean (before any BK_3b checkpoint)

B_K↑ − BKD's per-offset difference grows from ≈ 0 at +32 to 0.12 at +96 after the branch, and the
late steps are 64–128 updates after it, so b_L ≈ 0.15–0.45. R_bar "exceeds early's" ≈ 60 %. R_ppp:
flat through 1.70 ≈ 65 %; 1.70 only ≈ 15 %; present from 1.58 ≈ 5 %; identical re-run ≈ 5 % (the first
step's loss is deterministic; later ones were not for B_K↑ and BKD); other or a check failure ≈ 10 %.

## Exit condition and budget

**Exit:** R_ppp and R_bar read (or a check fails: descriptive). **Budget:** 2 units with the
close-out (U0 this design, rules, reader, tests; U1 training ≈ 58 GPU-min, records ≈ 15 GPU-min, the
read in CPU seconds, the one page). Closes at budget whatever it reads.

## Decisions (Claude's, each the user's to overrule)

- **D1 (p‴) first.** Of the items open to Claude ((p′), (p‴), (c)–(g), (i)), it is the cheapest, and
  the claim it tests ((p″)'s "late flat", now in #470) is the newest on the branch and the nearest to
  Blocked 225. (p′) below 1.4227 stays as (p″)'s D1 left it.
- **D2 BK_3 re-run with its own module unchanged**, not a new trainer: any code difference would add
  to the GPU noise this unit is meant to measure. Rejected: a re-run of BKL_3 (an arm, not the twin;
  it would give the arm's noise, while every late S subtracts the twin).
- **D3 One re-run, its CI's larger end as the bar**, as (p)'s bar was built. One draw of run noise is
  one draw: the CI is over items, not over re-runs, so b_L is a scale, not a variance estimate (as
  `design-C8pm.md` says of R). Rejected: three re-runs (≈ 3 GPU-h, beyond this delegation's three
  hours).
- **D4 The twin stays BK_3 in the rule**; the other twin (BK_3b) is beside. Changing the twin would
  re-read (p″) on a different subtraction, not test it against a different bar.
- **D5 No literature scan.** No new method; the run is an existing recipe and producer.

## Worth challenging (for the PR)

1. **One re-run is one draw** (D3): b_L may be small by luck, and then 1.70 reads present against
   it. The beside line (the arms against BK_3b) shows how much the twin's own draw moves S.
2. **max(|lo|, |hi|)** is not (p)'s exact construction (its upper end of a positive interval); a
   re-run pair's sign is arbitrary, so the symmetric end is the like-for-like choice.
3. **Taking (p‴) before (p′)** (D1).
