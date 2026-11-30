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
