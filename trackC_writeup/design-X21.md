# X21 — X20's Parked rows: where the transport goes, and what the turn's block does (thread design)

**Opened 2026-12-18** on the user's "continue from state for a minimum of 10hrs" (STATE "Next": "X20e–g queued";
`docs/EXTENDED_STATE.md` rows X20e, X20f, X20g, blocker "none" for X20f). X20 closed 12-17 at its exit, so its Parked
rows open here as their own thread. Tier 1, exploratory, unregistered; one seed (410m seed 0), as X20.

## What X20 left (`status-C.md` "X20 on one page")

A turned head's OV map splits into a **re-read block** P_R K (what it writes inside the space it reads; every
eigenvalue, so the repulsive turn) and a **transport block** P_R⊥ K (≈ 85 % of the energy at 1000). For the four 7d
members (L5H2, L7H8, L12H5, L8H6), dropping the transport block costs copying 49–65 %, and dropping the re-read block ≈ 1 %.
Two questions were left: **where the transport block's write goes** (X20f), and **whether the re-read block carries
the token geometry** C10 measures, at matched damage (X20g). X20e (A's term in the token dynamics) was queued beside.

## Thread exit and budget

| | |
|---|---|
| units this thread may run without the user | X20f (below, frozen before its output); X20e once its own section is frozen before its output |
| the user's | X20g's design freeze (it extends X20d's causal arm to a second statistic at matched damage; GPU) |
| budget | **4 units**: X20f, X20e, X20g, close-out. A unit that refuses on a known answer spends its unit |
| exit | each unit read under its own rule or refused with its reason; a one-page "what X21 established" in `status-C.md` |

## X20f: where the transport goes (frozen 2026-12-18 06:05, before any output)

**Question.** For each member h (layer l), is its transport block's write read by later components *more than a random
write of the same size would be*, and by which: later heads' value, key or query reads, later MLPs, or the unembedding?

**Frame (S2's, as X20d).** `s2.head_frame(W_O, W_V, γ)`: the residual map is Q K Qᵀ with K = Bq Cqᵀ in the core
coordinates Q (d × 2k, orthonormal, centred). R = col(Cq) is what the head reads; the transport block is
T = K − U_R U_Rᵀ K, and its write in d-space is W_T = Q T (d × 2k), with ‖W_T‖_F = ‖T‖_F.

**Readers** (every component after layer l; Pythia's parallel block reads layer l's write from layer l + 1 on):
- for each head g of layers l + 1 … 23, three read spaces, each k = 64 wide: value col(Π diag(γ_g) W_V,gᵀ), key
  col(Π diag(γ_g) W_K,gᵀ), query col(Π diag(γ_g) W_Q,gᵀ) (γ_g = the layer's input LayerNorm gain; Π centres);
- each later MLP and the unembedding are full rank on the centred space, so for them the statistic is a **read gain**
  ‖W Π diag(γ) W_T‖²_F / (‖W_T‖²_F · ‖W Π diag(γ)‖²_F / (d − 1)), 1 for an isotropic write (W = W_in with the MLP's
  LayerNorm gain; the unembedding with the final LayerNorm's).

**Statistics.** Per head reader: the share s = ‖U_Sᵀ W_T‖²_F / ‖T‖²_F (k/(d − 1) ≈ 0.0626 for an isotropic write).
**Null:** the same T written through a Haar-random centred frame (Q replaced by a random orthonormal d × 2k frame ⊥ 1),
2000 draws, seed `seed_for("X21", "f", member, step)`: per reader its null mean and 99.9th percentile; the read gain's
null likewise. **Beside:** the same for the re-read block (P_R K) and for the whole K; and for every non-member head of
the members' layers (the reference: is a member's transport routed more than a typical head's?).

**Reading (rule, placed).** Per member and step, a reader **receives** the transport when its share exceeds the null's
99.9th percentile. Per member and reader class (value, key, query, MLP, unembedding), the class's **excess** is the
summed share above the null mean over its readers (for MLP and unembedding: gain − 1, summed over layers). The member
reads **"routed to <class>"** for the class with the largest excess if that class has ≥ 1 receiving reader, else
**"not routed beyond a random write"**. The thread's X20f outcome per step: the class most members read (≥ 3 of 4),
else "mixed". Steps 1000 and 4000 (X20d's).

**Known answers (refuse otherwise).** K1: ‖W_T‖_F = ‖T‖_F and W_T + Q (U_R U_Rᵀ K) = Q K to 1e-10 relative. K2: a
reader built from W_T's own top-k left singular vectors has share ≥ its top-k energy fraction (equality), and a
reader orthogonal to it has share 0, both to 1e-10. K3: the null's mean share within 3 standard errors of k/(d − 1).

**Lean (before output).** "Routed to value" 35 % (copying's output is read and re-written: V-composition, Talking
Heads 2406.09519), "routed to key/query" 25 % (copying feeds later attention: K-composition), "routed to MLP" 15 %,
"routed to unembedding" 10 % (a copy head writes the copied token's logit directly), "not routed" or "mixed" 15 %.

**Not covered.** Data: the statistic is on weights only, isotropic in the input (ω's caveat in X20a), and the
LayerNorm scale is folded as its gain only. A reader's share is geometry, not use: X20d's causal arm is what says copying
runs through this block.

**Scan.** X20's of 12-17 covers this unit (`design-X20.md` "Scan": low-rank channels between layers 2406.09519,
read/write subspace overlap 2601.10266, 2408.09503, 2610.20748); none reads where a head's out-of-read-space write lands
against a random write of its size.

**Cost.** CPU minutes, weights only (two snapshots already on disk for X20d). Code `trackC_writeup/x21f.py`, tests
`tests/test_x21f.py`; output `data/trackC/x21/2026-12-18-f/`.

## X20e: A in the token dynamics (to be frozen before its output)

The math check is done (`tools/math_checks/x20e_token_term.py`, 12-17): A's term in d⟨x_i, x_k⟩ is ⟨x_k, A y_i⟩ +
⟨x_i, A y_k⟩, zero for every pair only when every context is the same multiple of its token, and it grows with mixing.
Its section (the activations, the pairs, the rule) is written and frozen before its output.

## X20g: the turn's block and the token geometry (the user's freeze)

X20d's two edits read on C10's energy statistic instead of copying, at matched damage. Proposed after X20f.
