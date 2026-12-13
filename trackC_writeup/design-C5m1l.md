# C5 M1l — where the centred cloud's k ≥ 3 excess lives: tokens and pairs (frozen 2026-12-13, before any output)

**Opened 2026-12-13** on the user's "continue from state for at least 6hrs", as `docs/EXTENDED_STATE.md` X3b (a discovery parked
by C5 M1n and **followed here; said so to the user**: it is the user's own question of 2026-12-12, "what is the pile", one step on).
Tier 1, description; nothing registered. Scan: none new (`lit-C5.md`). Budget: **1 unit + close-out, one GPU run (≈ 10 GPU-min),
no re-runs.** Exit: the rule below read on the primary cells, or a known answer refuses.

## The question

C5 M1n: on the raw cloud the break's k ≥ 3 pile is what a Gaussian with the cloud's mean and covariance gives; on the
token-centred cloud it is not (E_D 1.2–1.4; the matched Gaussian's drop has the wrong sign). **What in the centred cloud carries
it?** Three readings, which decide what the pile is: (a) a few tokens (the first token, an attention-sink-like outlier, a rare
token); (b) pairs of near-identical tokens (repeated token ids, or clusters of tight cosine); (c) neither, a drop spread over
many pairs with a heavy tail the Gaussian lacks.

## The decomposition (exact; fixed here)

For one state's cloud with Gram G (n × n), the k ≥ 3 part of E_β is T_{≥3} = (1/n²) Σ_{ij} h(G_ij), with
h(g) = ½ (e^{βg} / β − 1/β − g − β g² / 2) (the sum of the series' terms k ≥ 3, closed form). Between states t−1 and t of one
prompt, ΔT_{≥3} = Σ_{ij} c_ij, c_ij = (1/n²) [h(G^t_ij) − h(G^{t−1}_ij)]: every pair's contribution, exactly. Token i's contribution is
the row sum r_i = Σ_j c_ij (Σ_i r_i = ΔT_{≥3}; the diagonal contributes 0). Per **drop** (a transition where the cloud's E_β falls by
A5's rule), with the sign taken so the total is positive (a drop is negative; the shares below are of the total's own sign):

| # | statistic (per drop; reported as the median over the cell's drops) |
|---|---|
| top5 | the share of ΔT_{≥3} carried by the 5 tokens with the largest r_i in the total's direction |
| N_eff | (Σ_i \|r_i\|)² / Σ_i r_i², the effective number of tokens (n if spread evenly, 1 if one token) |
| first | the share from pairs involving position 0 (i = 0 or j = 0) |
| same | the share from pairs (i ≠ j, neither at position 0) with the same token id |
| tight | the share from the remaining pairs with max(\|G^{t-1}_ij\|, \|G^t_ij\|) ≥ 0.5 |
| rest | the share from every other pair (the four classes sum to 1) |

The same statistics are computed on the **Gaussian-matched null** of C5 M1n (`c5_m1n._draw`, one Z per draw for all states, 3 draws,
the statistic averaged over draws) *at the same transitions*, with the null's own pairs: its "same token" and "first" classes keep the
cloud's token ids and positions. The null is the baseline of what these statistics read when the drop is second order and has no
tokens or pairs of its own.

## Input

As C5 M1n: `pythia-410m` seeds **0, 1, 4**, steps **256, 512, 1000**, the 7 v1 prompts, 25 states, frames **cen** (primary) and **raw**
(beside), β = 3.5 only (the heads' β), one float32 pass per (seed, step) with TF32 off. Cells with fewer than 10 drops are thin.

## The rule (placed from the planted checks; description)

**Revised before any real output (synthetic clouds only).** The first rule used the cloud's class shares directly with a bar of
0.5 and read an anisotropic *Gaussian* series as "tight pairs" (a steep spectrum makes many pairs tight in any cloud), and the null's
per-token statistics are not a paired baseline (the null mixes tokens, so a planted one-token jump reads top5 1.23 in its null). The rule
therefore reads **excess over the null** for the pair classes, and the cloud's own concentration against a non-concentrated null for the
few-token reading.

Per cell (frame cen, β 3.5, steps 512 and 1000; per seed), with the excess = the median over drops of (cloud − null) at the same
transition, **first match in this order:** **"the first token"** if the excess `first` ≥ 0.25; **"repeated tokens"** if the excess `same` ≥
0.25; **"a few tokens"** if the cloud's median `top5` ≥ 0.5 and its median `neff_over_n` < 0.10 while the null's is ≥ 0.10; **"tight pairs"**
if the excess `tight` ≥ 0.25; else **"no concentration beyond the null"**. The unit's sentence for a (frame, step) is the label shared by
≥ 2 of 3 seeds, else "mixed". The bars 0.25, 0.5 and 0.10 are placed; K3 below shows what the rule reads on planted clouds.

## Known answers (refused otherwise)

| # | check | refuses when |
|---|---|---|
| K1 | Σ_{ij} c_ij equals ΔE − Δt₁ − Δt₂ from the moments (C5 M1x's stored records) at every transition, relative 1e-6 of \|ΔE\| | larger |
| K2 | the four classes sum to 1 and r_i sums to the total, per drop | not within 1e-9 |
| K3 | **planted, through the whole readout (cloud, null, excess, label)**: (a) a token that jumps reads "a few tokens" (cloud top5 0.82, neff/n 0.07); (b) a group of 30 tokens that merge reads "repeated tokens" with equal ids (excess `same` 0.95) and "tight pairs" with distinct ids (excess `tight` 0.54); (c) an anisotropic Gaussian series reads "no concentration beyond the null" (all excesses ≤ 0.03). All four read as stated before the real run | any wrong |
| K4 | records populated, finite | any fails |

## Lean (written before any real output, not a reading)

Centred, 512, β 3.5: "the first token" 30 %, "repeated tokens" 20 %, "no concentration beyond the null" 20 %, "a few tokens" 10 %, "tight pairs" 10 %, "mixed" (no label shared by two seeds) 10 %. The first token is an attention sink with massive activations in Pythia; after centring it stays an outlier, and its pairs with
every other token are n − 1 of the n² terms, enough to carry a drop if its direction changes. Repeated ids are common in the code and LaTeX
prompts. 

## Not covered

Which tokens (their ids) beyond the first and repeats, any cause, clusters found by a clustering algorithm, other models, other β, the
raw frame's label (beside only), seeds other than 0 / 1 / 4.

## Worth challenging

1. **The classes are ordered, not exclusive**: a pair is counted once, first-token before same-token before tight; the order is a
   choice, and a different one moves shares between classes (the lean is written with it).
2. **0.25 / 0.5 / 0.10 as the bars**, placed from planted clouds with effects near 1 and null readings near 0; a real effect of 0.3 sits near a bar.
3. **The null shares the cloud's token ids and positions**, so "same token" and "first" are partitions of the null's pairs too (read as excesses); the null's per-token statistics (top5, neff) are not paired, which is why the few-token reading is on the cloud's own concentration.
4. **The first token is not a cluster**: reading it as "the first token" says the drop is concentrated in one position; whether that is
   the sink or something specific to the prompts' starts is not read.

## No `tools.design_preflight` report (added 2026-12-13 after CodeRabbit on #482; this is an argued omission, not pre-freeze evidence)

CLAUDE.md asks a design to cite its preflight report's sha256 before it freezes, or argue the omission. None was run before this freeze. The unit is a description (an exact decomposition of one drop over pairs, read as excesses over the null) with a placed first-match rule; no scored cell against a null, so the populations do not map. The evidence is its known answers (K1 to 5e-11) and its planted clouds through the whole readout (K3), run before any model.
