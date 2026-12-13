# C5 M1w — is attention (or the MLP) at the early layers necessary for identical tokens to part? A patch on pythia-410m (frozen 2026-12-13, before any output)

**Opened 2026-12-13** on the user's "continue from state for at least 6hrs", as the causal version C5 M1v parked (X3j). Tier 1, causal (an intervention), description of its result; nothing registered. Scan: none new.
Budget: **1 unit + close-out, one GPU run (≈ 5 GPU-min), no re-runs.** Exit: the statistics below printed, or a known answer refuses.

## The question

C5 M1v: attention starts the separation of identical tokens and the MLPs of layers 6–22 write most of it (an accounting, not a counterfactual). **If the early attention (layers < K) is made to write the same vector into every token of an id, does the parting still happen later? If the early MLPs are made to, does it?**

## The intervention (fixed here)

For a prompt, a **group** is the positions ≥ 1 sharing a token id, for ids with ≥ 2 such positions. At layers l < K, a forward hook replaces the **attention output** (arm A) or the **MLP output** (arm M) of every member of a group by the group's mean over its members, at that layer; nothing else changes (position 0, singletons and all layers ≥ K are untouched; the heads, the residual and the MLP/attention of the other arm run as usual). K ∈ {3, 6, 12}.
Arm A: members' states are identical up to state K (equal attention outputs, equal MLP inputs, hence equal MLP outputs), so the pairs' separation is zero by construction until layer K, and what is measured is what the **later** layers do from there. Arm M: the attention writes are free, the MLP writes forced equal.

## Input

`pythia-410m` seeds 0, 1, 4, steps **512, 1000, 4000**, the 7 v1 prompts (the pairs of C5 M1u/M1v: 10 657), float32, TF32 off, K ∈ {3, 6, 12}, arms A, M, plus the unpatched baseline (no hook) and an identity patch (the hooks installed, replacing nothing).

## Statistics (per seed, step, K, arm, frame ∈ raw, centred; pairs pooled over the prompts)

| # | statistic |
|---|---|
| W1 | the median cosine of a same-id pair at states 6, 12, 24 (as C5 M1u), patched and baseline |
| W2 | **recovery** R = (G_patch − G_base) / (1 − G_base) at state 24 on the medians: the share of the baseline's fall the patch removes (R = 1: no parting; R = 0: unchanged; R < 0: more parting) |

**Label (placed, not calibrated), per (arm, K, step), centred frame, state 24:** R ≥ 0.5 "necessary (the patched layers' writes carry the parting)"; R < 0.1 "not necessary (later layers re-create it)"; else "partly". A sentence per (arm, K, step) is the label on ≥ 2 of 3 seeds, else "mixed". The baseline's centred fall is 0.15 / 0.45 / 0.58 at steps 512 / 1000 / 4000 (C5 M1u), so R is read where there is a fall.

## Known answers (refused otherwise)

| # | check | refuses when |
|---|---|---|
| K1 | the baseline pass's pair cosines (states 1–24, raw) equal C5 M1u's recorded G_raw | difference > 1e-5 |
| K2 | the identity patch reproduces the baseline's hidden states, every state | max abs difference > 0 (exact: the same ops) |
| K3 | arm A: the pairs' cosines are 1 at states ≤ K (identical inputs), for every pair | any < 1 − 1e-5 |
| K4 | the patch changes only group members: a token outside every group has its state-K hidden state within the baseline's rounding scale of the unpatched run only if no group member precedes it, so K4 is the weaker, checkable form: position 0's state at every layer equals the baseline's exactly (causal attention; position 0 sees nobody) | any difference |
| K5 | records populated, finite | any fails |

## Lean (before any output, not a reading)

Arm A, K = 6: "not necessary" 55 %, "partly" 30 %, "necessary" 15 % (later attention reads different contexts at different positions and re-separates). Arm M, K = 6: "not necessary" 70 %. K = 12: A "necessary" 35 % (it removes most of the writing the attention does).

## Not covered

Individual heads and neurons; patching with something other than the group mean (a random member's output, zero); other K, steps, seeds, prompts; whether the patched run's non-group tokens are on-distribution (they are not exactly: they attend to patched states); the centred frame at intermediate K is read at state 24 only.

## Worth challenging

1. **The patch is off-distribution**: identical outputs for members at the same layer is not a state the model produces; later layers may respond to the missing separation, not to its absence.
2. **Arm A makes pairs equal by construction up to K**, so R at K = 12 compares a pair that has had 12 layers fewer to part against the baseline's 24-layer fall.
3. **The group mean also changes the non-pair tokens' inputs** (they attend to patched states); K4 checks only position 0.
4. The 0.5 / 0.1 bars are placed; R is on medians over pairs, not per pair.
5. Reading at state 24 includes the final layer norm (as C5 M1u), not M1v's t = 23.

## No `tools.design_preflight` report

None produced; the evidence before the freeze is K1–K4 on the same code path as C5 M1u and M1v. Stated here before the freeze, not after.
