# Track C — design: C8′ (p⁗), the late arm's own re-run noise

**Opened 2026-12-07** on the user's "keep working after that for at least 3hrs": ROADMAP §8 C8′ (p⁗),
carried at (p‴)'s close and re-aimed by `/challenge-pr` on #471, finding 1. Claude's pick, **the
user's to overrule**: Blocked 226 (a), (b), (d) stay the user's; (p⁗) is the open question the newest
result rests on. Tier 1. Trainer: **`c8pppp_train.py` unchanged** (BKLd170_3's own code, a new
`--root`); rules `c8parm_rules.py`, reader `c8parm.py`, tests `tests/test_trackC_c8parm.py`. This
design is pushed before any (p⁗) checkpoint; the rules and reader before any (p⁗) record.

## What it is for

(p‴) read the late arms against the **twin's** re-run spread (b_L 0.066): late at 1.5054 (0.13) and
1.70 (0.18) carry a small excess against it. But S = arm − twin carries the **arm's** run noise too,
and an arm that went through an overshoot may part from its own re-run by more than an unperturbed
twin does (the one overshoot pair measured, B_K↑ − BKD, differs by 0.13 on another order). (p⁗)
re-runs the largest late arm, BKLd170_3, and asks: **does 1.70's small late excess replicate in a
second run of the arm, above both runs' spread?**

## The run (the third order, seed 2)

| arm | what | updates | ≈ GPU-min |
|---|---|---|---|
| BKLd170_3b | `python -m trackC_writeup.c8pppp_train train --arm BKLd170_3 --root Mets_hdd_storage/c8p/parm` | 257–384 | 58 |

Same module, file and hash as BKLd170_3's run, the same flags and saves (288, 304, 312–384). Records:
(n2)'s producer unchanged, `val`'s first 256, BKL_3's six late states (312–384), ≈ 6 GPU-min,
labelled BKLd170_3b.

## The read

**Statistics** (per item, at each τ; late steps 320, 336, 352, 384, as (p″) and (p‴)):
- S_b = Σ [count_BKLd170_3b − count_BK_3] (the re-run arm's excess over the twin);
- **M = S_b − S_a** = Σ [count_BKLd170_3b − count_BKLd170_3] (the arm's re-run difference; the twin
  cancels).

**The arm's bar** b_A = max(|lo|, |hi|) of M's bootstrap CI at τ 9.61e-5 (as b_L). **The bar for
presence** b* = max(b_L, b_A), b_L = 0.066 from (p‴)'s pinned reading: S holds both runs' noise, so
it is read against the larger of the two spreads measured.

**Presence** (as (p‴)): "A above" over τ and mean > b*; "B above" and mean < −b* → below; else absent.

**R_pq**, fixed here (in order):

| condition | R_pq |
|---|---|
| a check failed | descriptive: a check failed, nothing is worded |
| the re-run refused (diverged) | the re-run diverged: not read |
| BKLd170_3 and BKLd170_3b both present against b* | 1.70's late excess replicates in a re-run of the arm, above both runs' spread |
| exactly one present | 1.70's late excess does not replicate in a re-run of the arm |
| neither present | 1.70's late excess is within the arm's run spread |

**R_spread** (one line): b_A > b_L → "the arm parts from its re-run by more than the twin does"; else
"the arm parts from its re-run by no more than the twin does".

**Checks** (a failure makes the read descriptive):
- **(p‴)'s pinned reading** (`3492af02098a`) re-derived through (p‴)'s own functions: S for the late
  ladder and BKd158_3, and N_L, equal at every item and τ (these re-derive (n2), (p), (p″)).
- **The re-run is BKLd170_3's recipe (refusing):** `meta.json` equal in every field (code hashes,
  `perm_sha256`, factor, window, saves, flags, torch, device); lr factor × peak over 289–304 and the
  peak elsewhere; loss at 257 equal to BKLd170_3's to `c8pop_twin.LOSS0_TOL`; `done.json`, no refusal.
- **Known answers through the same code:** BKd158_3 (early 1.58) present against b*; BKL_3 absent
  against 0.19.

**Beside, described only:** M and S_b per τ with CIs and per-step means; BKL_3 (1.5054) re-classed
against b*; the logged loss of the two arm runs against each other and against the twin over
289–304, 305–320, 321–352, 353–384 (the review's log comparison, now on a re-run pair with an
overshoot).

**Seen before this design.** Every late arm's S; b_L 0.066 and N_L; the twin pair's loss gaps
(0.014–0.027) and the late arms' against the twin (0.019–0.053). Not seen: any BKLd170_3b checkpoint,
loss or count. **Before the rules were pushed** (U0, the re-run training, only its `meta.json` read,
equal to BKLd170_3's in every field), the reader's checked path: (p‴)'s pinned reading re-derived
exactly (S 0.176, 0.133, 5.00 for BKLd170_3, BKL_3, BKd158_3; b_L 0.066). **Calibration:** the null is this unit's product; the planted effect is BKd158_3
(S 5.00), read through the same code. `tools.design_preflight` is not run (as (p‴)).

## Lean (before any BKLd170_3b checkpoint)

B_K↑ − BKD (an overshoot pair) is 0.13 [0.06, 0.19] on another order; the twin pair here 0.016. If an
overshoot makes runs part more, b_A ≈ 0.10–0.20 and 1.70's 0.18 sits near b*. R_pq: replicates ≈ 30 %;
does not replicate ≈ 25 %; within the arm's spread ≈ 40 %; diverged or a check failure ≈ 5 %.
R_spread "more than the twin" ≈ 65 %.

## Exit condition and budget

**Exit:** R_pq and R_spread read (or a check fails: descriptive). **Budget:** 2 units with the
close-out (U0 this design, rules, reader, tests; U1 training ≈ 58 GPU-min, records ≈ 6 GPU-min, the
read in CPU seconds, the one page). Closes at budget whatever it reads.

## Decisions (Claude's, each the user's to overrule)

- **D1 Re-run the 1.70 arm**, not 1.5054 or 1.58: it is the largest late excess and the one nearest
  the old bar, and the review named it. One arm's spread stands for the other late arms' (beside:
  1.5054 re-classed against b*).
- **D2 b* = max(b_L, b_A)**, not a sum or a pooled variance: one draw of each spread gives a scale,
  not a variance estimate; the max is the conservative one-draw choice. Rejected: √(b_L² + b_A²)
  (treats two CI half-widths as independent standard errors).
- **D3 Replication needs both runs present**, so the claim is about the recipe at 1.70, not one run.
- **D4 No literature scan.** No new method.

## Worth challenging (for the PR)

1. **One re-run of one arm** (D1): the other late arms' own spread is assumed like 1.70's.
2. **b* = max** (D2) against the alternatives.
3. **"Within the arm's spread"** would say little about whether late has *some* excess (two runs both
   positive but under b* is still two positives); the beside S_b shows the sign.
