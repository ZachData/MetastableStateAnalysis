# C5 X3g — is the parting of identical tokens more than a cross-context baseline? (FROZEN 2026-12-17 14:00, before any output)

**Status: frozen by the user 2026-12-17** (Blocked 237 (a), "design it as a unit"; asked in session at the freeze:
"Freeze, wider texts"). Proposed 2026-12-14 on branch `claude/x3g-design-proposed`, with CodeRabbit's #483 fixes; the
one change at the freeze is that **the unrelated text B comes from the prompt library** (`core.library`, split `val`,
not the other six v1 prompts; "Amended at the freeze" below). No code is written and nothing has run. Tier 1, description + one rule, nothing
registered. Scan: none new (the C5 chain's `lit-C5.md`).

## What X3g was and why this is different

X3g (`status-C.md` "C5 M1l") asked for *a null whose repeated ids share a latent row, and a rule for how much same-id pairs
part under a generic dynamics*. The trouble named there: a naive duplicate-preserving copy holds cosine 1 by
construction, so any parting reads as excess. **A latent-row null needs a dynamics to say how much parting is generic, and
we have no model of that.** This page offers the **empirical** alternative: use the trained model itself as the generic
dynamics, and ask what a same-id pair does when the *only* thing changed is whether its two tokens share their context.

## The control (the idea in one paragraph)

Take a same-id pair (i < j) of prompt A, the id w. **In-text pair:** token w at i and at j, both in A, so their contexts are
A[:i] and A[:j] (the second contains the first). **Cross-context pair:** token w at i in A (unchanged) and token w at
position j in a *different text* B with its token at j set to w and its prefix B[:j] otherwise unrelated: the same id at the
same position and gap, a context that shares nothing with A. Then
`parting_in = 1 − G(in-text)`, `parting_cross = 1 − G(cross-context)`, both read in the same frame at the same state. **Centring (CodeRabbit on #483):** the centred frame subtracts one mean per pair, **the mean of the rows of the pair's first prompt A for both members** (for the cross pair the second member's row is centred by A's mean too, not by B's), so a cross pair of identical embeddings still has G = 1 at state 0 and the centred R carries no mean-difference artefact; the alternative (each member's own prompt mean) is read beside, labelled as including that difference; **R = median(parting_in) / median(parting_cross)** over matched pairs.
R ≈ 1 → what we called "parting" is what a same-id token does when its context differs by this much, i.e. generic context
dependence; R < 1 → shared context holds identical tokens together (the in-text pairs part *less* than a baseline);
R > 1 → in-text repetition parts them *more* than an unrelated context does (the only reading that would be "more than
generic mixing").

## Amended at the freeze (2026-12-17, the user's "wider texts")

- **B's source.** For each pair, B is one text of the prompt library's `val` split (the first 1024 items, 512 tokens
  each; `library.load("val", 1024)`, its `library_hash` pinned in every record). The sealed `test` split is never
  opened. The draw is seeded (seed 0 for the read, seed 1 beside, fixed now). It is uniform over the 1024 texts, without
  replacement inside a prompt's pairs where the count allows. B's token at j is set to w; positions i and j and the gap
  are unchanged. Position 0 follows the v1 prompts' convention.
- **Why.** The other six v1 prompts are hand-chosen and share their author's style. 1024 web, book and code texts make
  "an unrelated context" a broader population and keep any one prompt from setting the baseline.
- **Everything else as proposed**, including the second draw, the dose curve's shared-prefix lengths and the
  bootstrap over the seven v1 prompts (the units that carry the pairs; B's texts are a nuisance draw, not units).

## Amended 2026-12-17 14:10, before code and before any output (the user's two answers, asked in session)

- **One B per (prompt, j), not per pair** (asked: "One B per (prompt, j)"). A cross pair's second member depends only
  on (B, j, w), and w = A[j], so one cross pass per (prompt, j) serves every pair whose later position is j. That is
  1 483 passes against 10 657 (0.37M tokens per arm per (seed, step) against 3.3M; ≈ 40 GPU-min for every arm against
  ≈ 5.5 h). The cost: pairs that share j share one draw of B, so the draws are not independent across those pairs.
  Medians over pairs and the bootstrap over prompts are unchanged. The second draw (seed 1) is per (prompt, j) too.
- **The dose curve replaces the nearest d tokens** (asked: "Nearest d replaced"). For d ∈ {1, 4, 16, all}, the cross
  sequence is A[:j+1] with positions j−d … j−1 taken from B (clipped at position 0). d = all is the main cross arm, and
  d = 0 is K2's planted null. The neighbour changes first, then the context grows outward.
- **The page's cost line was wrong** (it assumed one extra text per pair would cost about one extra M1u pass); the
  estimate above replaces it.

## Added 2026-12-17 14:47, before the read (`/challenge-pr` on #487, findings 1–3; the rule is unchanged)

- **Step 0 is the reference for any label.** The first record (seed 0, step 0, untrained) has centred median G at
  state 24 of 0.986 in-text against 0.825 cross, so R ≈ 0.08: an untrained network already reads "less". So the read
  quotes each R_24 at 512 and 4000 **beside step 0's R on the same pairs and seed**, and leads with the dose curve.
  If 512 and 4000 read "less", the label alone cannot tell trained parting from an untrained network's context
  dependence; the comparison with step 0 can.
- **The own-mean beside mixes two things.** It centres the cross member by its own rows 0 … j, while every other
  frame uses A's mean over all n rows. So it carries an estimator difference as well as the mean difference. It is
  reported under that label, or dropped; it does not enter the rule.
- **The cost, measured.** Each sequence is passed at A's full length n (for K2's bit-for-bit shapes), so a
  (seed, step) takes ≈ 4.5 GPU-min: ≈ 80 GPU-min in all, not the amendment's ≈ 40.

## Input and statistics (frozen)

`pythia-410m`, the seeds of C5 M1u (0, 1, 4) at steps **0** (K3's untrained arm), 128, 512, 1000, 4000, 143000, float32, 25 states, raw and centred.
Pairs P: M1u's 10 657 same-id pairs. For each pair one B drawn from the library's `val` texts (amended at the freeze, above; seed 0 fixed before any output,
one draw per pair, a **second draw** (seed 1) beside); token j of B replaced by w; positions i, j unchanged. **U1:** the curve R_t over states
t = 1…24 (medians over P; **R_0 is unavailable by construction**, both partings are 0 there: a ratio is reported only where the denominator's median exceeds 1e-6, else "unavailable"); **U2:** R at state 24, by gap terciles and by the token's count (M1u's U2/U3 cuts); **U3:** the
fraction of pairs with parting_in > parting_cross at state 24, with a bootstrap CI over **prompts** (7 units; the pairs inside a prompt
share it), not over pairs.

**Rule R_x (placed at the freeze, before any output).** Each (seed, step) cell is labelled by its centred R_24: "more" if R_24 > 1.25, "less" if R_24 < 0.8, else "generic" (disjoint; both boundaries are "generic"). The outcome is read at steps 512 and 4000 (the parting's growth window and its late value): "more than baseline" if ≥ 2 of 3 seeds read "more" at **both** steps; "less than baseline" if ≥ 2 of 3 read "less" at both; "generic" if ≥ 2 of 3 read "generic" at both; else "mixed" (the order is irrelevant: the three conditions cannot hold together).
The 1.25 / 0.8 are **placed, not calibrated**: the calibration is the planted pair below.

## Known answers (refuse otherwise)

| # | check | refuses when |
|---|---|---|
| K1 | at state 0, G(in-text) = 1 and G(cross) = 1 (identical embeddings; rotary positions) | any pair < 1 − 1e-5 raw |
| K2 | a cross-context pair whose "other text" is A itself (B = A, so j's prefix equals A[:j]) reproduces the in-text G bit for bit | any difference |
| K3 | at step 0 (untrained) R is read: the untrained net does not part them in-text (M1ab: 0.987–0.993), so a cross-context pair there is the planted "random-network mixing" arm | not reported |
| K4 | the pair count of a prompt equals M1u's | differs |

K2 is the planted null (the control equals the in-text pair); R = 1 exactly there. A planted *effect*: replace B's prefix by A's prefix with
**one token changed** and read R as the one-token change grows to the full unrelated context (a dose curve over the length of the shared prefix: 1, 4, 16, all of
A[:j]), which gives R's range on a known knob and says whether R_24 ≥ 1.25 is reachable at all (a measure of R's sensitivity, not a calibration of the rule).

## Cost

One GPU forward pass over 7 prompts × a second text per pair × 3 seeds × 6 steps (0 included), ≈ 15–25 GPU-min (M1u's
1.5 min × the extra texts) plus the dose curve; 1 unit + close-out, no re-runs. **Exit:** R_x's outcome read, or refused
by a known answer, with a one-page close in `status-C.md`.

## Lean (not a reading)

"generic" 45 %, "less than baseline" 35 % (in-text repeated tokens share a prefix, so their contexts overlap by construction and a
shared prefix is a reason to stay together), "more than baseline" 10 %, "mixed" 10 %. If "less than baseline" holds, in-text identical tokens part less than tokens with an unrelated prefix at the same gap, which is what the design measures; **it does not show that repetition causes the difference**: the two arms differ in the prefix (A[:j] against an unrelated B[:j]) and in the spliced token's neighbour, and the dose curve varies the shared prefix but does not hold the neighbour fixed (CodeRabbit on #483).

## Not covered

The Gaussian-matched null of M1n (the latent-row null is not built here; if the user wants it, it needs the dynamics this page
substitutes with the model itself); other models and prompts (seven, hand-chosen); the library's texts as the *in-text* set (here they are only the unrelated contexts B); heads and neurons.

## Worth challenging

1. **A cross-context baseline is not "generic dynamics".** It measures the *model's* context dependence at one pair's gap and position; whether that
   is the right "generic" is a choice. The alternative (a latent-row dynamical null) was left out because it needs the very rule X3g asked for.
2. **The replaced token.** Forcing token j of B to w makes a cross-context pair whose token j was chosen by us, with an unnatural neighbour; the
   dose curve checks how much R moves with the amount of shared prefix, not whether the splice is natural.
3. **1.25 and 0.8 are placed.** The planted pair and the dose curve say what R can do, not where the bar should be.
4. **Seven prompts, three seeds on the same pairs** (M1u's caveat carries).

## No `tools.design_preflight` report (argued at the freeze, 2026-12-17)

Of the five shapes `tools.design_preflight` checks: the rule's bands (0.8, 1.25) bracket the planted null's R = 1
exactly (K2), so no band is one nearly everything leaves under the null. There is no ceiling: R can move either way
from 1. There is no p-value floor (medians and a prompt bootstrap, not ranks). The largest plant is the dose curve's
full unrelated prefix, which is the read's own cross arm, so the design can see it by construction. The one open shape
is whether 1.25 is reachable at all, and the dose curve reports that before any real cell is read.
