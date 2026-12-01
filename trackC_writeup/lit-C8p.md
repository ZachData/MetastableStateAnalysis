# Literature scan: C8′ (a) + (b) (2026-11-30)

A short scan at C8′'s opening, before `design-C8p.md` froze. `lit-C8.md` covers the transient's
background (catapult / edge of stability, Adam's stability threshold, the statistics stages). Two web
searches (standard) on the two new questions; abstracts and snippets only.

| question | found | bears on |
|---|---|---|
| (a) does an LR overshoot's effect depend on when it comes, with Adam's moments kept? | Nothing tests the timing directly. **2506.04805** (Adam's preconditioner triggers loss spikes when the directional curvature passes 2/η): a spike needs the preconditioner to lag the curvature, which a kept, adapted v̂ does less late than early. **2606.00888** (sparse training: right after regrowth, a fresh moment state makes the effective step exceed the nominal rate). Molybog et al. **2304.09871** (restarts before a spike, skipping batches) | the lean "early" is consistent with a v̂-lag mechanism; not a test |
| (b) does the depth of the unigram stage predict a later transition? | Nothing uses depth as a predictor. **2509.26643** (seeds converge sharply at the unigram stage, then diverge as context use begins); **2510.24963** (n-gram fits of increasing n over training); **2511.16893** (predicting induction heads' emergence; method not read) | the depth rule is new as far as this scan sees; 2511.16893 is the nearest, unread |

**Parked:** 2511.16893's method (why: it may already predict an onset from early statistics; cost:
one full text; could change: whether U2's rule cites a precedent). Not needed before U2's freeze.

## Addendum: C8′ (h), the size-matched early arm (2026-11-30)

Before `design-C8ph.md` froze. Three web searches (standard), snippets only.

| question | found | bears on |
|---|---|---|
| does an LR rise's effect depend on its timing after a restart, size held? | Nothing separates timing from size. **2406.09405** (warmup's benefit is tolerating a larger rate; Adam's early preconditioned sharpness is high because v starts small); **2110.04369** (the preconditioned top eigenvalue adapts to the schedule, so a sudden rise can pass the threshold) | a lag mechanism predicts "timing" only if the moments at 256 are less adapted than at 288; with kept moments both are adapted, so no lean |
| rewarming on the same distribution | **2308.04014**, **2403.08763** (re-warming alone raises the loss, even on the same data; from the maximum rate, a large initial spike) | the branch's first updates are a re-warming; size-dependence is the documented axis, timing is not |
| step size against the onset of an induction-like stage | **2511.16893** (the onset in updates tracks tokens per update, not step size, from 50M to 7B) | onset in updates is the clock there; does not bear on an overshoot's size |

**Parked:** none new. (h) has no lean from the scan.

## Addendum: C8′ (j), "timing"'s margin (2026-11-30)

Before `design-C8pj.md` froze. Two web searches (standard), snippets only.

| question | found | bears on |
|---|---|---|
| an LR overshoot's timing against its size, Adam, re-warming | nothing new past (h)'s addendum: **2308.04014** (re-warming from the maximum rate gives an initial spike), **2606.00888** (cold optimizer state makes early updates over-large), **2503.02844** (re-warming from the minimum destabilises) | the documented axis is size; timing is not separated anywhere |
| does a sparse save grid miss or join short transitions? | an informal one-experiment write-up (towardsdatascience, "every 5 steps for 10000 iterations": coarse intervals hide early transitions); **2601.07524** (a stage detector's result moves with its threshold) | the finer grid is the right check; nothing gives a lean on 289–300 |

**Parked:** none. (j) has no lean from the scan.

## Addendum: C8′ (k), the read without the span cutoff (2026-11-30)

Before `design-C8pk.md` froze. Two web searches (standard), snippets only.

| question | found | bears on |
|---|---|---|
| a paired permutation test on 7 units: exact p, its floor, zero differences | package and tutorial pages only (DMAR `randomization_test_paired`, MetricGate "exact permutation paired"): enumerate all 2ⁿ sign patterns; zeros carry no direction and drop out (Pratt's alternative keeps them at rank 0 for rank statistics); the floor is 2/2ⁿ two-sided (derived, not quoted). Nothing peer-reviewed surfaced | the null (D2), and the "unresolvable" cell as the exact power check |
| a threshold-free alternative to a minimum-duration cutoff | TFCE (Smith & Nichols 2009, via an ERP methods paper) integrates evidence over thresholds; Jean-Richard-dit-Bressel, Clifford & McNally 2020 (Front. Mol. Neurosci.) test whole peri-event windows by permutation and note the attainable significance is bounded by the number of permutations | D1 (d) rejected (6 states give no extent to integrate); the 7-prompt floor named |

**Parked:** none. Nothing gives a lean beyond the counts already described.

## Addendum: C8′ (m), (k)'s question on more prompts (2026-11-30)

Before `design-C8pm.md` froze. Two web searches (standard), snippets only.

| question | found | bears on |
|---|---|---|
| comparing two trained checkpoints over many prompts, with run-to-run variation as the baseline | arXiv 2610.23700 (equivalence testing and run-count design for stochastic ML): pair arms by seed, TOST for "no difference"; with two runs per arm the standard error can vanish; a comparison that reuses one checkpoint measures a narrower quantity than one re-running every stochastic stage. arXiv 2406.08307 (training variability by robust non-parametric testing); 2304.01910 (run-to-run variance on the test set vs on the distribution) | D2: R as a scale from one replicate, and the conditional null named as narrower; the equivalence cell |
| Monte Carlo sign-flip at large n; bootstrap CI of a paired mean; equivalence margins | applied LLM-evaluation papers (evalci, arXiv 2607.04429; a paired-bootstrap protocol, 2511.19794): exact enumeration for n ≤ 12, Monte Carlo B draws beyond, floor 1/(B + 1); percentile bootstrap of the mean paired difference; TOST: the 90 % interval inside ± margin; margins set by convention (e.g. 0.2 SD), none principled | D3 (a); D2 (c) rejected for want of a principled margin |

**Parked:** none. Nothing gives a lean; one replicate per arm stays the limit, as 2610.23700 says
for two runs.
