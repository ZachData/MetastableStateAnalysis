# C5 M1 — E_β's moment profile on 410m seed 0 (frozen 2026-12-11, before any output)

**Question (the user's, 2026-12-11).** The headline energy is E₁ on the raw cloud, but the measured
β is 3.5 (`status-1d.md` "β refit", LN1 frame). E_β = ½ Σₖ β^(k−1) mₖ / k! with mₖ = mean over all
n² pairs of ⟨xᵢ,xⱼ⟩ᵏ = ‖mean of xᵢ^⊗k‖² (`tools/math_checks/c2_energy_moments.py` M2, M4). Does the
break's date, or "the mean's term (k = 1) carries the drops", depend on β?

**Input.** `pythia-410m` seed 0, the 18 grid steps (`a1a.STEPS`), the 7 v1 prompts, the 25 raw unit
states, one float32 pass (as `a5_seeds.one_pass`: `layernorm_to_sphere`, float32 Gram). mₖ, k = 1…24,
in float64 from that Gram. Tier 1; nothing registered; no label, no threshold.

**Known answer, refused if it fails.** ½ Σₖ≤24 mₖ/k! (β = 1) equals A5's stored `e1`
(`data/trackA/a5/2026-10-20-u1/seed0/records`) to ≤ 1e-4 relative at every state, and V at β = 1 equals
A5's V at every step. Truncation at k = 24 is checked: the k = 25 term is < 1e-9 of E at β = 5.

**Family (fixed here).** β ∈ {1, 2, 3.5, 5}, raw cloud only (the centred cloud and other seeds are not
read). Drops are A5's (relative fall > 1e-3 between states t−1 and t, t = 1…24).

| # | reading |
|---|---|
| Q1 | V_β by step, and the break date by `a3.d4a`, at each β |
| Q2 | at the drops of steps 128, 256, 512, 1000, for β = 1 and 3.5: ΔE_β = Δ(k = 1) + Δ(k = 2) + Δ(k ≥ 3); the share of drops where each term falls, the median share each carries, and the share of drops where the k = 1 term carries more than ½ (unit 5b's R6 (b) at each β) |
| Q3 | the profile: mₖ for k = 1…8 at states 0, 12, 24 and steps 0, 128, 512, 1000, 143000; and k̄ = Σ k tₖ / Σ tₖ (tₖ = the k-th term of E_β), the energy's mean order, by step and state |

**What would change a sentence.** The break's date moving off {256, 512} at β = 3.5; the k = 1 share
of drops falling below ½ at β = 3.5; k̄ rising with β by more than the profile's own step-to-step spread.
Otherwise the headline's β = 1 stands as a definition, not a measurement.

**Not covered.** Other seeds, other models, the centred cloud, the LN1 frame (A5's `e35` is that, beside),
any claim about why. **Budget** 1 unit, exit = Q1–Q3 read and written to `status-C.md`.
