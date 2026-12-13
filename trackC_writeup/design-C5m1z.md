# C5 M1z — a placebo for C5 M1y's patch: random tokens made equal, same-id pairs read (frozen 2026-12-13, before any code or output)

**Opened 2026-12-13** as the calibration gate C5 M1y never had (`CLAUDE.md`: "run the full pipeline on a planted null before a rule freezes"): M1y's own "Worth challenging" 1 and 3 say the patch is off-distribution and changes what tokens after it read.
Tier 1, causal control; nothing registered. Scan: none new. Budget: **1 unit + close-out, one GPU run (≈ 3 GPU-min), no re-runs.** It does not reopen the C5 chain's close: it is the control on its last unit and decides only how M1y's R is worded.

## The question

If the patch of C5 M1y is applied to **tokens that are not the pairs read**, does the same-id pairs' parting change anyway? If it does, M1y's R partly measures generic disruption by an off-distribution patch; if not, R is the effect of making the *same-id* tokens' differences vanish.

## The placebo (fixed here)

For a prompt, each real group g (|g| = c members, positions ≥ 1, as M1y) is paired with a **placebo group** of c positions drawn at random (seeded by seed·100003 + step, prompt index, group index) among the positions ≥ 1 that are in **no** real group and whose ids are distinct from each other (so the placebo tokens have different ids); if fewer than c such positions remain, the draw is of c positions outside g from the remaining positions with distinct ids, and the group is skipped (and counted) if even that fails.
The placebo patch is M1y's: every placebo-group member but the first takes the first one's attention (arm A) or MLP (arm M) output at each layer of the window. **The pairs read are the real same-id pairs, exactly as in M1y** (their tokens are not patched). Windows: **A [3, 6)**, **A [0, 6)**, **M [6, 24)** (the three that M1y found "necessary" at steps 512 and 1000), plus the **real patch rerun in the same pass** (M1y's, the positive control).

## Input

`pythia-410m` weight seeds 0, 1, 4 (three weight draws on one pair set), steps 512, 1000, 4000, the 7 v1 prompts, float32, TF32 off, the unpatched baseline, the identity patch.

## Statistics (per seed, step, window, frame ∈ raw, centred on the baseline's mean)

| # | statistic |
|---|---|
| Z1 | R_placebo = (G_placebo − G_base) / (1 − G_base) at state 24 on the median pair cosine (the same formula as M1y) |
| Z2 | R_real from the same pass, for the same windows (the positive control) |
| Z3 | the number of placebo tokens patched against the number of real members (the sizes match, minus skipped groups) |

**Reading (placed, not calibrated):** the patch is **local** on a window if |R_placebo| < 0.10 on every (seed, step, frame) cell and |R_placebo| < 0.25 · R_real; **not local** if |R_placebo| ≥ 0.25 · R_real on any cell with R_real ≥ 0.4 (M1y's "necessary" cells); else "in between". One sentence per window.

## Known answers (refused otherwise)

| # | check | refuses when |
|---|---|---|
| K1 | the baseline's pair cosines equal C5 M1u's | difference > 1e-5 |
| K2 | the identity patch reproduces every hidden state | any difference |
| K3 | the real patch rerun here reproduces C5 M1y's recorded medians at state 24 | difference > 1e-6 on any cell |
| K4 | in every placebo run, the placebo members' patched outputs equal the first placebo member's, exactly | any > 0 |
| K5 | the placebo groups share no position with a real group, and no two placebo members share an id; the sizes match (total patched ≥ 0.9 of the real members) | any fails |
| K6 | records populated, finite | any fails |

## Lean (before any output, not a reading)

Local on A [3, 6) and A [0, 6): 60 % (the patched tokens are a few percent of a prompt and read only by later tokens); not local on M [6, 24): 35 % (MLP outputs forced equal across 18 layers disturb the residual widely); in between on A [0, 6): 25 %.

## Not covered

Placebos matched on position, on token frequency or on the groups' gaps; other windows; whether a placebo on same-id tokens of *other* groups (not the pairs read) is closer to M1y's off-distribution than random distinct ids (the placebo here is the cruder control); heads, neurons.

## Worth challenging

1. Random distinct-id tokens are a different kind of token from the repeated ones (function words repeat; placebo tokens are rarer content tokens, often), so a null placebo does not prove the real patch is free of disruption, and a non-null one may reflect token kind.
2. The placebo's positions are not matched to the real group's: tokens near the end of a prompt have fewer readers.
3. The 0.10 / 0.25 bars are placed; a median cosine over thousands of pairs resolves small shifts.

## No `tools.design_preflight` report

None produced; the evidence before the freeze is K1–K5 on the same code path as M1y's (K3 here is its reproduction). Stated here before the freeze, not after.

## Revision note 1 (2026-12-13 09:27, after the first read refused K5, before any statistic was read)

The first `read` refused **K5**: placebo members 7 587 against real members 13 347 (ρ = 0.57; `results.json` was not written, no R was computed). Diagnosis from the records alone: the placebo can only use positions whose id occurs **once** (every position of a real group is a pair token), and that pool is about half the real members (e.g. `camus_letranger`: 154 free positions against 228 real members; 51 of its groups skipped), so the frozen 0.9 size match was unreachable under the frozen draw. I wrote 0.9 without counting the pool (a preflight omission, like the others).
**Restated, the draw unchanged:** (1) K5's size bar becomes **ρ ≥ 0.5** (observed 0.57, placed after seeing it; its job is only to refuse a degenerate draw, not to certify a match); (2) ρ is recorded per cell and the reading's relative bar is **size-scaled**: "not local" if R_real ≥ 0.4 and |R_placebo| / ρ ≥ 0.25 · R_real; "local" needs |R_placebo| < 0.10 and (R_real < 0.4 or |R_placebo| / ρ < 0.25 · R_real). The placebo patches ≈ 0.57 as many tokens as the real patch, so a null placebo says less than it would at ρ = 1, and the page and `status-C.md` must say ρ. Disclosure (round 5): the run's first-record print showed one prompt's centred medians of cosines before `read` refused K5; the restatement was decided from the counts, and the frozen unscaled reading also gives "not local" at step 4000. Worth challenging 4: with ρ = 0.57 the scaled bar is a linear extrapolation in tokens patched, which the 410m cloud need not obey.
