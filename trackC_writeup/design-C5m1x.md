# C5 M1x — E_β's moment profile on the ten 410m seeds, three frames (frozen 2026-12-13, before any output)

**Opened 2026-12-13** on the user's "continue from state for at least 6hrs" (`docs/EXTENDED_STATE.md` X2, not Blocked;
the unit C5 M1's Parked item names). Tier 1, description; nothing registered; no label on any statistic.
Scan: none new (`lit-C5.md`, C5 M1's). Budget: **1 unit + close-out, one GPU run of ten seeds (≈ 1.5 GPU-h), no
re-runs.** Exit: Q1–Q3 read for all ten seeds and written to `status-C.md`, or a known answer refuses.

## The question

C5 M1 (`status-C.md` "C5 M1 on one page") read E_β on **seed 0's raw cloud**: the break at 512 at every β, and "the
mean's term (k = 1) carries most of a drop" holding at β = 1 (median share 0.8) but not at β = 3.5 (0.4), where the
k = 2 term carries 0.3 and the k ≥ 3 pile 0.3. The paper's §4.1 says the mean's term carries the drops (its β is 1).
**Is the β = 3.5 reading a seed-0 fact?** And the three columns M1 did not read: the other nine seeds, the token-centred
cloud (so the common direction is out), the LN1 frame (the frame the heads' β = 3.5 was measured in), and β = 5's shares.

## Input

`pythia-410m` seeds 0–9 (`a5_seeds.repo_for`), the 18 grid steps (`a1a.STEPS`), the 7 v1 prompts, one float32 eager pass
per (seed, step) with TF32 off (as `c5_m1_moments.one_pass`), checkpoints from `HDD_1TB/mets_data/hf` (all 18 steps of
all ten seeds are cached there). Per (seed, step, prompt), three Gram series, moments m_k = mean over all n² pairs of
⟨xᵢ,xⱼ⟩ᵏ, k = 1…24, in float64:

| frame | cloud | states | built as |
|---|---|---|---|
| raw | unit-sphere hidden states, all positions | 25 | `layernorm_to_sphere` of the float32 hidden state, float32 Gram upcast (C5 M1's, A5's e1's) |
| cen | the same, token-centred and re-normalised | 25 | `c2_aniso.centred(U float32)` (C2 unit 3's, float64) |
| ln1 | each block's unit LN1 frame, positions 1…n−1 | 24 (blocks 0–23; state 24 is post-final-LN, no block reads it) | `a1a.frame(h[L][1:], w, b, eps)`, float64 (A5's e35) |

E_β = ½ Σₖ β^(k−1) mₖ/k! with m₀ = 1; drops are A5's (relative fall > 1e-3 between consecutive states). β ∈ {1, 3.5, 5}.
The centred cloud's energy is on its own scale: C2 unit 3s found the 1e-3 rule about 30× stricter on E₁ᶜ than on E₁,
so **V on the cen frame is not the raw V** and is compared only with its own plateau (`a3.d4a`); the shares below are
shares of whichever drops the rule finds. **Not covered:** other models, the ln1 frame's centred version, any cause,
the shuffled-token null (an isotropic cloud's series would say how much of the pile is finite-n), β = 2.

## The reads (family fixed here; one table per frame × β, seeds as rows)

| # | statistic |
|---|---|
| Q1 | V_{frame,β}(step) summed over the 7 prompts, per seed; the `a3.d4a` date per seed; the count of seeds at each date |
| Q2 | at the drops of steps 128, 256, 512, 1000 (pooled over the seed's 7 prompts): the number of drops; the median share of ΔE carried by the k = 1, k = 2, k ≥ 3 terms; the share of drops where the k = 1 term carries more than ½. A seed with **fewer than 10 drops** at a cell is "thin" there and not read |
| Q3 | across seeds, per cell: min / median / max of the per-seed median k = 1 share, and the number of readable seeds with that median ≥ ½ |
| Q4 | the energy's mean order k̄ = Σ k tₖ / Σ tₖ at states 6, 12, 18 (last state for ln1) at steps 512 and 1000, per seed, β 1 and 3.5, raw and cen |

**The sentence's rule (placed, not calibrated; description).** Cell: raw, β = 3.5, step 512 (the break's date and the
case M1 flagged). Of the readable seeds, **"β = 1 only"** if ≥ 8 of 10 have a median k = 1 share < ½; **"holds at β = 3.5"**
if ≥ 8 have ≥ ½; **"mixed"** otherwise. 8 of 10 is a placed bar, not a measured one. If fewer than 8 seeds are readable
there the sentence is "not read". The other cells are described, not labelled.

## Known answers (the reader refuses unless all hold)

| # | check | refuses when |
|---|---|---|
| K1 | seed 0 raw moments against C5 M1's stored records (`data/trackC/c5m1/2026-12-11/records`): E₁ from the moments within A5's `ENERGY_TOL` of M1's, at all 126 records | outside, or a record missing |
| K2 | raw E₁ from the moments against the stored `e1` of C2 unit 3s (seeds 1–9, `c2u3s/2026-10-22-run`) and, for seed 0, A5's (`a5/2026-10-20-u1/seed0`): relative difference ≤ `ENERGY_TOL`; V at β = 1 equal | outside |
| K3 | cen E₁ from the moments against the stored `e1c` (seeds 1–9: `c2u3s`; seed 0: `c2u3/2026-10-22-run`) within `ENERGY_TOL` | outside |
| K4 | ln1 E₃.₅ from the moments against A5's stored `e35` (seeds 0–5 only: `a5/2026-10-20-u1/seed0`, `u2/seed1…5`; seeds 6–9 have no stored e35 and are read under the same code, said so) within `ENERGY_TOL` | outside |
| K5 | truncation: the k = 24 term < 1e-7 of E₅ at every record, all frames | larger |
| K6 | every record populated: shapes (25, 24), (25, 24), (24, 24), all finite, m₁ ≥ 0, |m_k| ≤ 1 for every k and m_k ≥ 0 for even k | any fails |

`ENERGY_TOL` is A5's (`a5_seeds.ENERGY_TOL`). `tests/test_trackC_c5_m1x.py` plants clouds (identical tokens, a common vector, powers of a Gram) and checks the moments,
the centring (a common vector's m₁ falls from 0.9 to < 1e-3), the populated-record refusals and the sentence's rule.

## Lean (written before any output, not a reading)

Raw β 3.5 at 512: **"mixed"** 45 %, **"β = 1 only"** 40 %, **"holds at β = 3.5"** 15 %. Seed 0 is `pythia-410m` itself and
the other nine share its schedule and data; M1's median shares (0.40 at 512, 0.43 at 1000) are far enough under ½ that most
seeds are likely on the same side, but the threshold of 8 of 10 is demanding. On the centred cloud the k = 1 term
carries less by construction (m₁ is the mean cosine, which centring removes to about 1e-5), so its share of a drop is expected below
the raw cloud's at every β; the ln1 frame is the least predictable.

## Worth challenging

1. **Three frames in one unit.** The alternatives were three units (raw seeds first), or raw + cen only. One run carries
   all three moment series for the price of one forward pass, and the question M1 left is whether the β = 3.5 reading
   survives *both* the other seeds and the common direction; splitting them would repeat the passes.
2. **8 of 10 as the bar** for "β = 1 only" / "holds". It is placed. A bar at 6 would label more seeds-mixed cases.
3. **cen's drop rule is the raw one (1e-3)**, which C2 unit 3s found about 30× stricter on the centred scale. Shares are
   therefore shares of the *steep* drops of the cen series; V_cen is reported with its own plateau and not compared with raw V.
4. **β = 2 is dropped** from M1's four β values (M1 found it between 1 and 3.5); β = 5 is kept for the shares M1 did not read.
5. **No shuffled null.** A cloud's finite-n series has a nonzero k ≥ 3 pile by construction (M1's "Not established"); what
   the pile is (X3) is a later design, and the isotropic null belongs there.

## No `tools.design_preflight` report (added 2026-12-13 after CodeRabbit on #482; this is an argued omission, not pre-freeze evidence)

CLAUDE.md asks a design to cite its preflight report's sha256 before it freezes, or argue the omission. None was run before this freeze. The unit is a description of shares and dates on ten seeds with a placed sentence rule over their medians (8 of 10); it scores no cell against a null and has no planted control whose detection could fail, so the tool's four populations (nulls, an unscored trained step, an unplanted control, a dosed control) do not map onto it. Its evidence of what the reader returns is its known answers (K1–K4, to 1e-15 against stored records).
