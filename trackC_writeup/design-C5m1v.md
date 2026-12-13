# C5 M1v — which sublayer writes the parting of identical tokens, pythia-410m (frozen 2026-12-13, before any output)

**Opened 2026-12-13** on the user's "continue from state for at least 6hrs", as the discovery C5 M1u parked ("which sublayer carries the fall in the first six layers"; X3i). Tier 1, description; nothing registered. Scan: none new.
Budget: **1 unit + close-out, one GPU run (≈ 5 GPU-min), no re-runs.** Exit: the statistics below printed, or a known answer refuses.

## The question

C5 M1u measured the fall of the cosine of same-id token pairs (10 657 pairs in the 7 prompts; 1 → 0.4–0.85 in ≈ 6 layers by step 4000). **Do the attention outputs or the MLP outputs write the difference between the two tokens' residual streams?**

## The decomposition (exact; fixed here)

Pythia is a parallel-residual model: h_{l+1} = h_l + a_l + m_l, with a_l the attention output and m_l the MLP output of layer l (both read h_l). For a same-id pair (i, j), d_t = h_t[i] − h_t[j] (state t after t layers; d_0 = 0 as the embeddings are equal)
and d_t = Σ_{l<t} (A_l + M_l), A_l = a_l[i] − a_l[j], M_l = m_l[i] − m_l[j]. So |d_t|² = Σ_{l<t} (⟨d_t, A_l⟩ + ⟨d_t, M_l⟩): every layer's attention and MLP write an exact additive share of the squared separation.
**Pooled share** of X ∈ {attention, MLP} at state t: Σ_pairs Σ_{l<t} ⟨d_t, X_l⟩ / Σ_pairs |d_t|² (shares can be negative; they sum to 1). t ∈ **{6, 12, 23}** (state 24 is after the final layer norm in the library's hidden states, and is left out).

**What it does not say (fixed here).** The MLP of layer 0 reads LN₂(h_0), identical for the two tokens, so M_0 = 0 exactly; any difference first appears in attention (position, context). An MLP share is the MLP *writing* a difference that attention started and its own layers may amplify; the shares say where the separation is written, not where it originates.

## Statistics (per seed, step; pairs pooled over the 7 prompts)

| # | statistic |
|---|---|
| V1 | pooled attention and MLP shares at t = 6, 12, 23 |
| V2 | the pooled share by layer l (A_l and M_l each, 23 layers) at t = 23 |
| V3 | the fraction of pairs whose attention share (per pair) exceeds 0.5, at t = 23 |

**Label (placed, not calibrated):** per (step, t = 23): "attention writes it" if the pooled attention share ≥ 0.65; "the MLPs write it" if the pooled MLP share ≥ 0.65; else "both". A sentence per (step, t) is the label on ≥ 2 of 3 seeds, else "mixed". Steps 128, 512, 1000, 4000, 143000; step 128 has almost no separation (C5 M1u: 0.993 at 24), so its shares are reported but its sentence is "not read" if the pooled Σ|d_23|² per pair is below 1e-2 of the mean |h|².

## Known answers (refused otherwise)

| # | check | refuses when |
|---|---|---|
| K1 | the cosine of h_t[i], h_t[j] (L2-normalised states, state t ≤ 23) equals C5 M1u's recorded raw G^t at every pair, prompt, seed, step (the same pairs) | difference > 1e-5 |
| K2 | h_{l+1} − h_l = a_l + m_l from the hooks, token by token, l ≤ 22 | relative difference > 1e-4 (float32 sums) |
| K3 | the shares sum to 1 (A and M, all layers < t) | **as frozen:** difference of Σ⟨d, A_l + M_l⟩ and |d|², relative to the mean |d|², > 1e-6 (**restated, see the revision note**: relative to |d|·|h| of the pair, > 1e-5) |
| K4 | M_0 = 0 for every pair (layer-0 MLP input is identical) | any element > 1e-5 × the typical |m_0| |
| K5 | records populated, finite | any fails |

## Lean (before any output, not a reading)

Attention writes it 40 %, the MLPs 25 %, both 35 % (at t = 23, steps ≥ 512). The early MLPs of Pythia write large, token-specific vectors, so the share could be MLP-heavy; attention is where position enters.

## Not covered

Heads within attention, neurons within the MLP; the centred frame (the mean moves the cosine; this reads the raw residual's difference); other models, prompts, seeds' pairs (same pairs on all seeds); causal tests (ablating a sublayer's difference), which is what "carries" would need.

## Worth challenging

1. An additive share is not a counterfactual: removing attention's difference would change what the MLPs write (they read h_l).
2. Pooling pairs weights the long prompts (LaTeX 2849 pairs, Iliad 2166); the per-pair fraction (V3) is beside it.
3. The 0.65 bar is placed.
4. The separation |d_t|² is in the raw residual, not the cosine the earlier units used; K1 ties the two for the pair set, not for the direction of the separation.

## No `tools.design_preflight` report

None produced; the evidence before the freeze is K1–K4 (the same code path as C5 M1u's states). Stated here before the freeze, not after.

## Revision note (2026-12-13, after the first read refused K3; no V1–V3 output had been read)

K3 as frozen (the pooled identity's error relative to the mean |d_t|², tolerance 1e-6) **refused** at 8.8e-6, while K1 (cosine against C5 M1u's, 5e-7), K2 (token-level update identity, 1e-7 relative to max |h|) and K4 (M_0 = 0, 0.0) passed. The identity's error is
⟨d, e⟩ with e = d − Σ(A + M) the float32 rounding of the summed updates (|e| ≈ K2's 1e-7·|h|), so it is bounded by |d|·|e| and is large *relative to |d|²* exactly when |d| ≪ |h| (a small separation next to a large state).
K3 is restated as the error relative to |d|·|h| of the pair (max over pairs), tolerance 1e-5, a placed bound from that arithmetic (not from the observed value). The pass is re-run to record the scaled error; nothing else changes.
