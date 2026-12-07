# Track C — design: C8′ (s1), weight patching: where the early transient lives

**Opened 2026-12-07** on the user's "continue from state for five hours": `STATE.md` Blocked 226 (e),
the recommended (s1) of ROADMAP §10 45 (the user's question: "can the transient be causally
connected to … weight space structure?"). Claude's pick, the user's to overrule. Tier 1,
description of an intervention on saved weights (no training). Scan: `lit-C8s.md` (found no
weight-patching study of a training transient). Code `c8ps1.py` (rules in it, tested in
`tests/test_trackC_c8ps1.py`). **This design is pushed before any hybrid's forward pass.**

## What it is for

BKd158_3 (1.58 × peak over 257–272, the third order; (p)) carries the largest early excess read on
one order, S 5.00 per item over its twin BK_3 (same start A0 at 256, flat at the peak; (n2)). (r)
and (r″) say the state it lands on is sharp; neither says *which weights* carry the excess the arm
still shows 16–80 updates after its window. Patching answers that causally on the forward pass: put
the arm's weights for one group G into the twin ("in": is G sufficient?) and the twin's into the arm
("out": is G needed?), and re-read the energy excess. The particle picture ties each block's energy
step to its attention (QK sets who attracts whom, OV the move) and its MLP, so groups by block and
by module kind are the natural cut.

## The hybrids

At each read state s ∈ {288, 304, 320, 352} (offsets 32, 48, 64, 96 from 256: (o)'s offsets, the
ones S sums), A = BKd158_3's weights at s (`Mets_hdd_storage/c8p/p/BKd158_3/ckpt/step<s>`),
B = BK_3's (`…/c8p/n2/BK_3/ckpt/step<s>`). For a group G: **in(G)** = B with G's entries from A;
**out(G)** = A with G's entries from B. Same step on both sides, so age and data seen are matched.

**Partitions** (each covers every parameter once; asserted on the state dict):

| partition | groups |
|---|---|
| P_L, by block | B0 … B5 (every parameter of `gpt_neox.layers.i`), E |
| P_M, by kind, all blocks | QK (the q and k rows of every `attention.query_key_value`, weight and bias), OV (its v rows and `attention.dense`), MLP (`mlp.*`), LN (`input_layernorm`, `post_attention_layernorm`), E |
| P_b\*, kinds in one block | QK, OV, MLP, LN of block b\* = the P_L block with the largest σ (ties: the lower index); the rest of the model is held as in the hybrid's base |

E = `embed_in`, `final_layer_norm`, `embed_out` (the last touches no hidden state). The qkv rows
follow transformers 4.44.2's GPT-NeoX split: per head h, rows 192h + [0, 64) are q, [64, 128) k,
[128, 192) v. 7 + 5 + 4 = 16 groups, × 2 directions = 32 hybrids, × 4 states.

**Records:** `val`'s first 256 (as (n2), (p)), each hybrid's e1c per item through this file's
forward path, which is (n2)'s (`c8pm.states_text`, `c2_aniso.state_row`'s e1c) with only e1c kept.
The outside count at each τ as every C8′ read (`core.metrics.energy_violation_severity`,
`c8pk_rules.outside_count`).

## The read (fixed here)

Per item, at each τ: S_h = Σ_s [count_h(s) − count_B(s)] over the four states, for h = A, in(G),
out(G); count_B from (n2)'s stored BK_3 records, count_A from (p)'s stored BKd158_3 records.

- **σ_G = mean S_in(G) / mean S_A** (sufficiency share); **ν_G = 1 − mean S_out(G) / mean S_A**
  (necessity share). 95 % bootstrap CIs over items (2000 resamples, seed 0) beside.
- **R_loc**, per partition, at τ 9.61e-05 on the point estimates, in this order:
  - a check failed → descriptive;
  - exactly one G with σ_G ≥ 0.5 and ν_G ≥ 0.5 → **"concentrated in G"**;
  - else two or more G with ν_G ≥ 0.5 → **"jointly needed"** (each removal undoes half, none
    carries half alone);
  - else every σ_G < 0.5 and every ν_G < 0.5 → **"spread"**;
  - else **"mixed"** (e.g. one or more G sufficient but none needed: redundant copies).
  A cell whose σ or ν CI crosses 0.5 is marked *marginal* beside the label; the label stands.

**Checks** (a failure makes the read descriptive):
1. **Builder:** in(every group of a partition) equals A's state dict exactly and in(none) B's; the
   groups are disjoint and cover every parameter (and every qkv row once).
2. **Known answer:** this file's forward path on A and B at 288 reproduces (p)'s and (n2)'s stored
   e1c for the first 8 items to 1e-5 relative (`c8pm.KA_RTOL`).
3. **The split:** for one item at 288, in(OV)'s block-0 attention probabilities equal B's (block
   0's input is B's, and v does not enter them) and in(QK)'s differ; out(OV)'s equal A's.
4. **S_A** re-derived from (p)'s stored records equals (p)'s pinned S for BKd158_3 at every item and τ.

**Beside (described, no label):** Σ_G σ_G and Σ_G ν_G per partition (1 is additive; under 1 needs
interactions, over 1 redundancy); σ and ν per state; at which transitions the excess sits in A and
in each in(G) (per-transition outside excess); ‖A_G − B_G‖ and ‖A_G − B_G‖ / ‖B_G‖ per group and
state (does the excess live where the weights moved most?); every τ.

**Seen before.** S_A (5.00) and every arm's S; the weight distance of the whole model at 280, 288
((r): 26.6, 31.8). Not seen: any per-group distance, any per-transition split of the excess, any hybrid.

**Lean:** P_L "concentrated" ≈ 30 %, "jointly needed" ≈ 35 %, "spread" or "mixed" ≈ 35 % (the
excess is counted at the transitions between blocks, so a block's patch moves the transitions it
feeds; an early block could carry it by feeding every later one). P_M: QK or OV concentrated
≈ 40 % between them, MLP ≈ 20 %, the rest joint or spread.

**Cost:** 32 hybrids × 4 states × 256 items forward passes (70m, fp32, GPU) and e1c on the CPU;
timed on the known answer before the batch (≈ 1 min a state per 256 items from (p⁵)'s records:
≈ 2 h; if the timing says over 2.5 h, P_b\* drops to the in-direction only, decided here).

**Exit and budget:** R_loc read on P_L, P_M and P_b\*; 1 unit with the close-out. **Not
established by design:** that the excess's *cause* in training sits in the group (a patch shows where
it is carried at s, not how it got there); other arms, doses, orders; interactions beyond one group.

## Worth challenging

1. **One arm (the largest dose, 1.58).** A smaller dose (BKM_3, 0.53) may live elsewhere; 1.58 is
   chosen for signal (S 10× BKM_3's), at the cost of being the arm farthest from the M pair.
2. **Shares of a ratio of means**, not per-item ratios: items with no excess weigh nothing.
3. **0.5 thresholds on point estimates**, CIs beside rather than in the rule.
4. **Same-step patching.** A hybrid mixes weights trained together with weights trained on another
   path; a group can look "needed" because its partner groups were co-adapted to it (out(G) is then
   off-distribution). The in/out pair is the usual guard; neither direction alone is read.
5. **LayerNorm gains as their own group** in P_M, rather than with the block's attention or MLP.

## Added after the read: no `tools.design_preflight` report (CodeRabbit on #472)

`CLAUDE.md` asks a design to cite its preflight report's sha256 before it freezes; this one does not,
and no planted null or planted effect was run through (s1)'s rule before it was fixed (as (p⁗)'s D6,
#470). The rule's labels are tier 1 descriptions; the checks (builder, known answer, reproduction)
are the only gates. Retrospective, not a calibration: what the rule can reject is not shown.
