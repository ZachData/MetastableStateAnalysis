# C5 M1af (X3s) — the raw energy break's drops under M1y's patch, scanned over MLP windows 6–23, with an all-token ablation beside (frozen 2026-12-20, before any code or output)

**Opened 2026-12-20 05:07** on the user's in-session pick "X3s" (`docs/state_log.md` "Decided 2026-12-20 05:07"),
which lifts C5's written stop for this unit only. **Frozen on that opening, the user to confirm.** Tier 1, causal;
nothing registered; not X3g. Scan: none new. Budget: **1 unit + close-out, one GPU run (≈ 8 GPU-min), no re-runs.**
Exit: the statistics below printed, or a known answer refuses.

## Question

C5 M1ae described the **raw** energy break's drops at step 1000 as **MLP-written, in 0-indexed layers 6–11 mostly**
(one-layer counterfactual shares; not causal) and parked "a window scan of C5 M1y's patch on the raw drops in layers
6–23" as the first causal test. **Do M1y's patches on the MLP windows [6, 12), [12, 18), [18, 24) remove the raw drops
at step 1000 (512 beside), beyond a placebo?**

**A limit known before the freeze.** M1y's patch changes only the **same-id members'** outputs (every member but the
first takes the first member's), and C5 M1ad found the whole M [6, 24) patch **does not remove** the raw drops (Rm
+0.02 … +0.23 at 1000, β 3.5 and 1). So the scan can locate a same-id contribution inside 6–23 (the windows need not
add up) but **cannot** say whether the MLPs of 6–11 write the raw break through all tokens. For that question an
**all-token** arm is added **beside, as description with no label** (arm Z, below), so that the family that carries a
label stays the row's.

## Input

`pythia-410m` weight seeds 0, 1, 4 (one pair set, as M1x–M1ae), steps **1000** (read) and **512** (beside); the 7 v1
prompts; float32, TF32 off; frames **raw** (the reading) and **centred** (each cloud's own mean; beside); β ∈ {1, 3.5}.
Code reused from C5 M1ad (moments, drops, labels), M1y (`run_patched`, `first_member_matrix`), M1aa (random-order
placebo groups), M1z (`matrix_of`).

**Variants per prompt:** baseline; identity patch; **arm P** (M1y's first-member copy) on MLP windows **M [6, 12),
M [12, 18), M [18, 24)**; **three placebo draws** of each (M1aa's random order; draw seeds `[seed·100003 + step, pidx,
d]`, as M1ad); **arm Z** on M [6, 12), M [12, 18), M [18, 24) and the attention window **A [6, 12)**: every position
≥ 1 takes the **mean over positions ≥ 1** of the sublayer's output (position 0 kept); acausal (a position reads later
positions' outputs), which is acceptable for a statistic of the whole cloud and is stated.

## Statistics (M1ad's, unchanged; per seed, step, frame, β; prompts pooled)

E1 n_drops (relative fall of E_β between consecutive states > 1e-3) pooled over the 7 prompts; E2 S = Σ of the pooled
drops' relative falls; E3 Rm = 1 − S_variant / S_baseline, read where the baseline has ≥ 10 drops.

**Reading (arm P only; M1ad's placed rule, unchanged):** per window, step, β, with Rm_real the patch's and Rm_placebo
the median of three draws: "removes the drops" if Rm_real ≥ 0.5 and Rm_placebo ≤ 0.25 · Rm_real; "collateral" if
Rm_placebo ≥ 0.5 · Rm_real (Rm_real ≥ 0.25); "does not remove them" if Rm_real < 0.25; else "not separable"; ≥ 2 of 3
seeds (M1ad's `sentence`). **The reading is the raw frame at step 1000** (the row's cell), per window and β; the
centred frame and step 512 are beside.

**Arm Z (description, no label, nothing fixed to read it):** Rm per window, step, frame, β, and the drops left after
each ablation split by depth (t ≤ 6, 7–12, 13–23). Known before the freeze: removing a window's differences between
tokens contracts the cloud there, so its *own* transitions' falls should shrink by construction; what is not known is
how much of the falling at **other** depths goes with it. Both are reported; neither is a causal reading of "the break".

## Known answers (refused otherwise)

| # | check | refuses when |
|---|---|---|
| K1 | baseline E_β (β 1, 3.5, every state, both frames) equals C5 M1x's records, relative; the drop counts equal | > 1e-5, or any count differs |
| K2 | the identity patch reproduces every hidden state | any difference |
| K3 | arm P and placebo: the patched members' outputs equal the first member's at every hooked layer | any > 0 |
| K4 | placebo groups disjoint from the real groups, distinct ids within each; pooled ρ ≥ 0.45 | any fails |
| K5 | records populated (25 states × 24 moments, finite, in [−1, 1], even moments ≥ −1e-12) | any fails |
| K6 | the baseline has ≥ 10 drops in at least one raw cell at step 1000 | none |
| K7 | arm Z: after the patch every position ≥ 1 has the same sublayer output at every hooked layer | max deviation > 1e-5 × max \|o\| |

## Lean (before any output, not a reading)

Arm P at 1000, raw: every window "does not remove them" 70 %, one window "not separable" or "collateral" 25 %,
"removes" 5 % (M1ad's whole window did not). Arm Z: M [6, 12) removes most of the raw falling (Rm ≥ 0.5) 60 %; A [6, 12)
less than M [6, 12) 65 %.

## What it could change

If a sub-window of arm P removes the raw drops where the whole M [6, 24) did not, the same-id tokens carry part of the
raw break through a non-additive window (M1ad's "not carried mainly by repeated tokens" would need a qualifier). If
none does, M1ad's reading stands per window, and the raw break's writer stays undescribed causally except by arm Z's
description (the paper's statement of the break is not changed by either).

## Not covered

Heads and neurons; patches that change the first member; other steps, seeds beyond three, 70m and 160m; the
ln1 frame; a placebo for arm Z (an all-token mean ablation has no token-level placebo; another window is its only
comparison); a causal mean ablation (running mean over earlier positions; rejected, below).

## Worth challenging

1. **Arm Z added beside an arm the user picked.** The literal row cannot answer its own question (M1ad); arm Z can say
   more, but a mean ablation is a large off-distribution edit and its "own transitions shrink" is partly arithmetic.
   It carries no label for that reason.
2. **Acausal mean** over positions ≥ 1. The causal alternative (running mean over 1…i) leaves early tokens' differences
   nearly intact (row 1 keeps its own output), so it does not remove a window's differences; rejected.
3. **Three windows of six layers** split 6–23 evenly; M1ae's drops sit at t = 7–12 (layers 6–11), so 6–11 is one
   window and the rest split in two. Finer windows would multiply passes and labels.

## No `tools.design_preflight` report

None produced; evidence before the freeze: every reused path's known answers (M1x K1, M1y K2/K3, M1z/M1aa K4/K5,
M1ad's whole pipeline at the same seeds and steps); the baseline's drop counts are M1ad's (42–53 raw at 1000, ≥ 10 in
every raw cell), so K6 is known to pass.

## Code and records

`trackC_writeup/c5_m1af.py` (`run`, `read`); records `data/trackC/c5m1af/2026-12-20/`. Re-run: `python -m
trackC_writeup.c5_m1af run --out <dir> --seeds 0` (seed-0 cache) and `--seeds 1 4` (HDD cache), then `read --out <dir>`.
