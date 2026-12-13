# C5 M1d — the energy's dates and drops without repeated tokens: a deduplicated cloud (frozen 2026-12-13, before any output)

**Opened 2026-12-13** on the user's "continue from state for at least 6hrs", as `docs/EXTENDED_STATE.md` X3c (a discovery parked by
C5 M1l and **followed here; said so to the user**: the user's question of 2026-12-12, two steps on). Tier 1, description; nothing
registered. Scan: none new (`lit-C5.md`). Budget: **1 unit + close-out, one GPU run of ten seeds (≈ 60 GPU-min), no re-runs.**
Exit: the rules below read, or a known answer refuses.

## The question

C5 M1l: on the token-centred cloud the drops of E_β's k ≥ 3 terms at β 3.5 are carried by pairs of tokens with the **same token id**
(share 1.02–1.04, the matched Gaussian 0.02), and on the raw cloud by 0.16–0.53. Identical tokens have identical embeddings at layer 0 and part
with context. The headline dates (the raw count's break at 512, the centred count's date at 1000) are counted on whole prompts that contain
many repeated ids. **Do the dates and the beyond-second-order drops survive a cloud with no repeated token?**

## The clouds (fixed here)

Per (seed, step, prompt), from the same forward pass as C5 M1x's:

| cloud | rows kept at every state | notes |
|---|---|---|
| **full** | all n | C5 M1x's own records (the known answer) |
| **dedup** | the first occurrence of each token id, in position order (position 0 is always kept) | n_u rows, the same at all 25 states |
| **sub** (the size control) | n_u rows drawn at random without replacement, repeats allowed, **3 draws**, the subset fixed per (prompt, draw) (generator seeded by the prompt's name and the draw) | what shrinking the cloud alone does |

Each is read in the **raw** and **cen** (centred over the kept rows and re-normalised, `c2_aniso.centred`) frames, moments m_k (k = 1…24) in float64
(CPU, as C5 M1x), E_β as C5 M1x. β ∈ {1, 3.5}.

## The reads (family fixed here)

| # | statistic |
|---|---|
| Q1 | V_β(step) summed over the 7 prompts, per seed, cloud type and frame; the date `a3.d4a(V)` (the sub arm: the mean V over its 3 draws, then the date) |
| Q2 | **the survival rule**, per frame and β, over the 10 seeds: evaluated in this order: **"not read"** if the dedup series has no plateau (`d4a` reads "no change") on ≥ 5 of 10 seeds; **"survives"** if the dedup date equals the full date on ≥ 8 of 10; **"moves"** if the dedup date differs from the full date on ≥ 8 of 10 (the dates are listed); else **"mixed"**. The same rule on the sub arm. **If the sub arm does not read "survives", size alone moves the date, and the dedup reading is confounded: the unit says so and does not read dedup as a cause.** |
| Q3 | the plateau level: the median over 1000 / 2000 / 4000 of V (dedup) over V (full), per seed, frame, β |
| Q4 | the beyond-second-order reading on the dedup cloud: C5 M1n's null with its surrogate and E_D rule (`c5_m1n.null_and_surrogate`, `excess`, `label`), centred and raw, β 3.5, steps 512 and 1000, seeds 0, 1, 4: the label per seed and the unit's sentence |

The primary cells: **cen β 1 and raw β 1** (the counts the paper's dates are read on; β 1 is the dates' definition) for Q2; **cen β 3.5** for Q4.

## Known answers (refused otherwise)

| # | check | refuses when |
|---|---|---|
| K1 | the full cloud's moments equal C5 M1x's stored records (`data/trackC/c5m1x/2026-12-13`) to 1e-9 relative, at every record | outside |
| K2 | n_u ≤ n, n_u ≥ 2; the dedup rows' token ids are all distinct; the sub arm has n_u rows; every set contains position 0 for dedup | any fails |
| K3 | **planted** (tests): a cloud whose only energy drop is a pair-of-identical-tokens decorrelation loses it under dedup and keeps it under sub; a cloud with no repeated ids is identical under dedup | any wrong |
| K4 | records populated, finite, shapes (25, 24) | any fails |

## Lean (written before any output, not a reading)

Raw β 1 (the break): "survives" 55 %, "moves" 30 %, "not read" 5 %, "mixed" 10 %. Cen β 1 (the centred date): "moves" 45 %, "survives" 35 %,
"mixed" 15 %, "not read" 5 %. Sub arm: "survives" 85 %. Q4 (cen β 3.5 dedup): "second order" 50 %, "graded" 25 %, "beyond second order" 25 %: if the same-id pairs carry
the whole excess, removing them should leave a cloud a Gaussian can reproduce. The dedup cloud has fewer tokens (about a third to a half), so its counts are noisier; the
sub arm is the control for that.

## Not covered

Why identical tokens part (attention, MLP, position), which token ids, other prompts than the 7 v1 ones, other models, the dates at other tolerances, the
shuffled-token null of the whole cloud, a dedup that keeps the *last* occurrence (the first is used: a choice).

## Worth challenging

1. **Dedup keeps the first occurrence**: the first occurrence of a token sits earlier in the prompt than its repeats, so dedup also shifts the position
   distribution of the kept tokens (earlier on average); the sub arm does not. A "moves" reading could therefore be position, not repeats; the unit says so.
2. **8 of 10 as the bar**, placed (as M1x).
3. **The sub arm's repeats within a subset** are fewer than the full cloud's (a random third of the tokens), so it controls for size, not for the *amount* of repeats; a
   half-dedup arm is not run.
4. **Raw β 1 and cen β 1 are the primary cells**, not β 3.5 (where M1l read), because the dates are the paper's claims and are defined at β 1.

## No `tools.design_preflight` report (added 2026-12-13 after CodeRabbit on #482; this is an argued omission, not pre-freeze evidence)

CLAUDE.md asks a design to cite its preflight report's sha256 before it freezes, or argue the omission. None was run before this freeze. The unit is a description of dates and counts under three arms, with a size-matched control built in; it scores no cell against a null (Q4 reuses C5 M1n's). Its evidence is K1 (moments equal C5 M1x's at 2520 records), K3's planted pairs series (dedup loses the drops, sub keeps them) and the sub arm.
