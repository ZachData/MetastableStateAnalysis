# X19a⁗ — how far the turned heads' span reaches (design)

**Opened 2026-12-19, frozen at 16:13:02 (`6e13a66c`)** <!-- time: ok --> on the user's 15:46 pick "Blocked 251 (a) span reach" (`docs/state_log.md` "Decided
2026-12-19 15:46"); X19a‴'s Parked (i). Tier 1, unregistered. **Frozen before any output** (this file's first commit).
Budget: 1 unit (CPU ≈ 1 h; the directions are on disk); exit: the reading across seeds, or a gate refusal.

**Closed 2026-12-19 at its budget: "reaches 50"** on 10 of 10 seeds, fading smoothly (`status-C.md` "X19a⁗ on one page").

## The question

X19a‴ read the turned heads' write at step 1000 as **nearly uniform over PCs 1–10** of the layer's input ("uniform
span", 10 of 10 seeds). Does it continue past PC 10? If the heads project against the data's top span only, PCs past
some k sit at the random-direction level; if they project against the whole data subspace, the depth stays. This sets
X19c's replacement (a rank-k projection, and which k; X19c is the user's design).

## Cells and inputs

`pythia-410m` seeds 0–9 at step 1000; the turned heads (E2 < 0.5; 366–368 a seed) and X19a‴'s seven prompts. The
directions are each prompt's and layer's principal directions of the centred unit tokens, from X19a‴'s stored full
SVDs (`data/trackC/x19a3/2026-12-18/records/<run>/step1000_svd.npz`, `Vt` float32, ≥ 242 rows a prompt). Weights
loaded on the CPU. X19a's 200 random directions (`x19a.directions`).

## Measurement (fixed now)

Per turned head and prompt, a(u) = ⟨u, M̃u⟩ / ‖M̃u‖ (X19a's `cosine_write`, M̃ = O V Γ Π) for PC_k, k = 1..200, and
a_r = the median of a over the 200 random directions. Depth d_k = a_r − a(PC_k) (positive: written against more than a
random direction). For a block b of PCs, δ_b = the median over heads and prompts of the mean of d_k over k ∈ b;
**ρ_b = δ_b / δ_{1–10}**. Scored blocks: **11–20, 21–30, 31–40, 41–50**. Beside, no label moves: 51–100, 101–200, and
the per-k medians.

## The rule (fixed now)

CIs by 5000 bootstraps over heads (each head's prompts kept; X19a′'s `boot_median_ci_rows` scheme, the ratio recomputed
per resample). A block is **reached** if ρ_b's CI lies above 0.5, **not reached** if below, else **unclear**.

- First, **"not targeted"** if δ_{1–10}'s CI includes 0 (then no ρ).
- Seed label, going outward from 11–20: at the first block that is not reached, **"stops at 10"** (11–20),
  **"stops by 20"** (21–30), **"stops by 30"** (31–40), **"stops by 40"** (41–50), or **"unclear"** if that block is
  unclear; **"reaches 50"** if all four are reached.
- **Reading across seeds:** among seeds read (not "unclear", not "not targeted"), a label held by ≥ 2/3 wins, with ≥ 5
  seeds read; else "mixed" (each seed's label reported), or "too few".

## The gate (before the read)

1. **Known answer:** seed 0's a(PC 1–10) from the stored `Vt` equals X19a′'s stored `a_pc` (`x19p/2026-12-17-pc3`)
   within 1e-4 (float32 directions; a is sign-invariant).
2. **Plants**, each seed, in the real cell's place (its own directions and turned heads; a Gaussian rank-64 head per
   turned head, `x19p_pc.gaussian_head`, draw 1): −β P_r P_rᵀ + G with P_r the prompt's top r PCs, β matched on the
   seed's real median a(PC 1). r = 10 must read "stops at 10", r = 30 "stops by 30", r = 50 "reaches 50", on **every**
   seed; else the read refuses.

## No `tools.design_preflight` report (argued before the freeze)

The rule's calibration is the gate itself: three planted reaches, run through the full pipeline on the real design
points (CLAUDE.md "Calibration gate"). A planted null with no span is "not targeted" by construction (X19a‴'s gate ran
G alone and read it so on every seed).

## Lean (before any output)

Weakly **"stops by 20" or "stops by 30"**: each real head has rank 64 (dh), so it cannot write against the data's whole
subspace uniformly; a gradual decline past 10 is what a rank-limited map aligned with the top of the data gives.

## Not established by design

One step (1000) and one size; seven prompts; per-prompt PCs, which at k ≈ 50 carry little variance and are less stable
across prompts; the plants are not rank-limited as the real heads are (−βPPᵀ adds rank r to a rank-64 G); depth is a
cosine (X19a‴'s size beside found the strength tilts ≈ 10 % toward high-variance PCs); no causal claim.

## Code and records

`trackC_writeup/x19a4.py` (`measure`, `gate`, `read`); records `data/trackC/x19a4/2026-12-19/`. Re-run: `python -m
trackC_writeup.x19a4 measure` (CPU), `gate`, `read`.
