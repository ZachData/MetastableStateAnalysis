# C5 M1y — the parting of identical tokens, a causal patch by window (frozen 2026-12-13, before any output)

**Opened 2026-12-13** on `/challenge-pr` round 4 on #482 (findings 1–4 and 6): C5 M1w's patch averaged a member's outputs over **all** members, including later positions (acausal), patched only prefixes (layers 0 … K−1), stopped its MLP arm at layer 11, had no check that arm M's hook acted, and centred each run on its own mean.
Tier 1, causal; nothing registered. Scan: none new. Budget: **1 unit + close-out, one GPU run (≈ 6 GPU-min), no re-runs; this unit closes the C5 mechanism chain** (see "Exit of the chain").

## The question

Same as C5 M1w's: **which layers' attention, and which layers' MLP, are needed for identical tokens to part** — now with a patch that cannot let an earlier token see a later one, with windows (not only prefixes), and MLP windows up to the last layer.

## The intervention (fixed here)

A **group** is the positions ≥ 1 sharing a token id, for ids with ≥ 2 such positions. In a window of layers [lo, hi), a forward hook replaces the **attention output** (arm A) or the **MLP output** (arm M) of every member **but the first** by the **first member's output** at that layer; the first member keeps its own; everything else is untouched.
Causality: a member at position j reads only positions ≤ j, and the first member's output depends on positions ≤ its own < j, so nothing flows from a later token to an earlier one (checked by K3). Where the members' states are equal on entering a layer of the window, they remain equal after it (equal attention outputs, equal MLP inputs, hence equal MLP outputs);
where they are not (a window starting after layer 0), the patch removes **that layer's difference writes** exactly (a_j − a_i = 0 there) and leaves the earlier differences.
Windows: **arm A:** [0, 3), [3, 6), [0, 6), [6, 12), [12, 24); **arm M:** [0, 6), [6, 12), [12, 24), [6, 24). A forward hook installed for each layer of a window.

## Input

`pythia-410m` weight seeds 0, 1, 4 (**three weight draws on one pair set**: the same 10 657 pairs of the 7 v1 prompts as C5 M1u, M1v, M1w, not replicates of pairs or prompts), steps **512, 1000, 4000**, float32, TF32 off; the unpatched baseline; an identity patch.

## Statistics (per seed, step, arm, window, frame ∈ raw, centred; pairs pooled over the prompts)

| # | statistic |
|---|---|
| Y1 | the median pair cosine at states 6, 12, 24, patched and baseline. **The centred frame centres every run on the baseline's mean** (the patched states are mapped to the unit sphere, the baseline cloud's mean is subtracted, rows are re-normalised): the same centring in the numerator and denominator of R |
| Y2 | recovery **R = (G_patch − G_base) / (1 − G_base)** at state 24 on the medians (R = 1: no parting; 0: unchanged; < 0: more parting) |

**Label (placed, not calibrated; as C5 M1w's bars), per (arm, window, step, frame):** R ≥ 0.5 "necessary"; R < 0.1 "not necessary"; else "partly". A sentence per (arm, window, step, frame) is the label on ≥ 2 of 3 weight seeds, else "mixed". **A headline is stated only where the raw and the centred sentences agree.**

## Known answers (refused otherwise)

| # | check | refuses when |
|---|---|---|
| K1 | the baseline's pair cosines (states 1–24, raw) equal C5 M1u's recorded G_raw | difference > 1e-5 |
| K2 | the identity patch (the hooks installed, replacing nothing) reproduces every hidden state of the baseline | any difference |
| K3 | **causality, with a negative control**: on one prompt per (seed, step), change the token at the **last member's position** of the largest group (to another fixed id) and re-run: under the first-member patch (arm A [0, 6) and arm M [0, 6)) every hidden state at positions **before** that position is identical to the unperturbed patched run; under the **C5 M1w group-mean patch** (the same windows) at least one earlier hidden state differs | the first-member patch moves any earlier state, or the group-mean patch moves none (the test would not detect acausality) |
| K4 | **the hooks fired**: in every patched run, at every layer of the window, the members' attention (arm A) or MLP (arm M) outputs are equal to the first member's (captured by a hook registered after the patch), exactly | any difference > 0 |
| K5 | arm A windows starting at 0: the pairs' cosines are 1 at states ≤ hi | any < 1 − 1e-5 |
| K6 | records populated, finite | any fails |

## Lean (before any output, not a reading)

Arm A [0, 6): R ≥ 0.5 at steps 512 and 1000 ("necessary") 60 %, the causal copy differing from C5 M1w's by ≤ 0.15 (70 %). Arm A [3, 6) alone: "necessary" 35 %, "partly" 40 %, "not necessary" 25 %. Arm A [6, 12) and [12, 24): "not necessary" 55 %.
Arm M [12, 24): "necessary" at step 512 40 %, at 1000 35 %; arm M [6, 12): "not necessary" 50 %. At step 4000 every window is "partly" or "not necessary" 55 % (the parting is spread over more layers).

## Exit of the chain

C5's chain (M1x … M1w, twelve units) ran under the user's "continue for 6 hours" with a budget per unit and none for the chain; this unit is its last. Its **exit condition**: the causal reading above, or a known answer refusing. The chain is then closed with a one-page "what it established / not established" (`status-C.md`), and every open item carried or dropped: the duplicate-preserving null (X3g) is **carried to a user decision** (it needs a rule for how much same-id pairs part under a generic dynamics), not run here.

## Not covered

Heads and neurons; patches other than copying the first member's output (zero, a random member); other steps, seeds' pairs, prompts; the effect on non-group tokens beyond K3; whether the later members' copy is on-distribution (it is a state the model never makes).

## Worth challenging

1. The copy makes later members **equal to the first**, so the parting that remains in a window arm is *relative to the first member's trajectory*, and all later members are tied to one member's context, not to the group's mean.
2. In windows after layer 0 the members are already apart: the patch removes that layer's difference writes, which is a smaller edit than a prefix patch, and R is read against the unpatched baseline's fall, so a window's R is a lower bound on its layers' share (interactions with other layers' writes are not isolated).
3. The 0.5 and 0.1 bars are placed; R is on medians over pairs; the first-member copy changes what the non-first members' successors read.
4. Three weight seeds on one pair set: the labels measure weight-seed stability only.
5. The K3 perturbation is one token on one prompt per (seed, step); it detects any leak through that token only.

## No `tools.design_preflight` report

None produced; the evidence before the freeze is K1–K5 (K1, K2, K5 as C5 M1w's, which passed; K3, K4 added from the review). Stated here before the freeze, not after.
