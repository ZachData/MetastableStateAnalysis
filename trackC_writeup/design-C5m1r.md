# C5 M1r — reconciling M1l and M1d: the full cloud with the same-id pairs masked (frozen 2026-12-13, before any output)

**Opened 2026-12-13** on `/challenge-pr` round 2 on #482 (finding 3: "M1l says same-id pairs carry the whole centred excess; M1d leaves 0.12–0.18
of E_D after dedup; nothing reconciles them"). This is the direct check parked as X3d, **in a better form than the first plan**: instead of
a pair split of the dedup rows, mask the same-id pairs out of the *full* cloud's moments and read C5 M1n's excess on what is left. Tier 1, description;
nothing registered. Scan: none new. Budget: **1 unit + close-out, one GPU pass on seeds 0, 1, 4 (≈ 8 GPU-min), no re-runs.** Exit: the rule below read, or a
known answer refuses.

## The question

Two numbers describe the centred cloud's k ≥ 3 excess at β 3.5, step 1000 (seeds 0 / 1 / 4):

| cloud | E_D | source |
|---|---|---|
| full | 0.82 / 0.91 / 0.87 | C5 M1n |
| one token per id (dedup) | 0.12 / 0.16 / 0.18 | C5 M1d |

C5 M1l's split says the full cloud's k ≥ 3 drop is carried by same-id pairs (share 1.02–1.04). If that is all there is, **the full cloud with those pairs
removed from the moments should read E_D ≈ 0.0**. If it reads ≈ 0.15 like the dedup cloud, the residual is real and in the other pairs (M1l's median shares hide
it). If it reads ≈ 0 and the dedup residual is not there, the 0.15 is an effect of dedup itself (re-centring over fewer rows, a different set of drops,
the position shift), not of the cloud.

## The masked cloud (fixed here)

For a prompt with token ids, S = {(i, j): i ≠ j, id_i = id_j}. The **masked moments** of a state's Gram G are
m_k^S = (1/n²) Σ_{(i,j) ∉ S} G_ij^k (the diagonal stays; the denominator stays n², so S's pairs contribute 0 to every term; E_β and its drops are computed from m^S as
from any moments). The **null and the surrogate** are C5 M1n's (common random numbers, 6 draws, `c5_m1n._draw`) with the *same* mask S applied to each draw's Gram
(so the null has no weight at the same index pairs either); the excess is `c5_m1n.excess(cell_of(real), cell_of(surr))` over all 7 prompts' masked drops.
Cloud and frames: **cen** (primary) and **raw**, centred over all rows as in C5 M1n (the mask does not re-centre); β 3.5; steps 512 and 1000; seeds 0, 1, 4; the
7 v1 prompts; one float32 pass.

## The rule (placed; description)

Per (frame, step), on the masked cell's E_D per seed, compared with the two references above (full: C5 M1n; dedup: C5 M1d):

| label | condition (per seed; the unit's sentence is the label shared by ≥ 2 of 3 seeds, else "mixed") |
|---|---|
| **"same-id pairs are all of it"** | masked E_D < 0.10 (M1n's "second order" band, \|E_D\| < 0.10) |
| **"a residual in other pairs"** | masked E_D ≥ 0.10 and within 0.10 of the dedup cell's E_D, or above it |
| **"between"** | 0.10 ≤ masked E_D, and it falls more than 0.10 below the dedup cell's | 
| thin cell | fewer than 10 masked drops: "not read" |

(M1n's own labels beside: "beyond second order" ≥ 0.20, "graded", "below the null".)

## Known answers (refused otherwise)

| # | check | refuses when |
|---|---|---|
| K1 | the unmasked moments of this pass equal C5 M1x's at every record (relative 1e-9) | outside |
| K2 | with an **empty mask** the pipeline reproduces C5 M1n's calibration (planted clouds: gauss \|E_D\| < 0.10, clusters ≥ 0.2; read before the real run: 0.047 and 0.384, M1n's own values) | outside |
| K3 | **planted** (identical-id pairs that part on top of a Gaussian-like wobble of their shared direction, 7 draws): E_D ≥ 0.2 unmasked and < 0.10 masked (read before the real run: 0.61 and −0.13; the first version had no wobble, so its masked series had no drops at all and the check was vacuous, and was replaced before any model ran) | any wrong |
| K4 | records populated, finite, shapes (25, 24), the mask's pair count = Σ over ids c(c−1) | any fails |

## Lean (written before any output, not a reading)

Centred, 1000: "same-id pairs are all of it" 40 %, "a residual in other pairs" 25 %, "between" 20 %, "mixed" 15 %. Centred, 512: as 1000 (M1n's full cells are 1.2–1.4,
the dedup ones are thin). Raw: "same-id pairs are all of it" 75 % (raw E_D is ≈ 0 already at 512; at 1000 it is +0.04 to +0.09).

## Not covered

Other prompts, seeds, β, other models; what the residual (if any) is made of (X3d would split it by class); the position shift of dedup (the mask keeps positions);
the E_D of the other two frames.

## Worth challenging

1. **The mask is not a cloud**: the masked moments are those of no point set, and the surrogate's draws are masked at positions that mean nothing to a Gaussian; the
   planted check K3 tests it on a series with a known answer, not on a real one.
2. **0.10 and "within 0.10 of dedup" are placed**, as M1n's bars.
3. **A mask on the same pairs of both the cloud and its null** removes the null's weight there too; so the excess is "over a null that also has no same-id pairs", which is the
   question asked, not the original one.

## No `tools.design_preflight` report (added 2026-12-13 after CodeRabbit on #482; this is an argued omission, not pre-freeze evidence)

CLAUDE.md asks a design to cite its preflight report's sha256 before it freezes, or argue the omission. None was run before this freeze. The unit reads C5 M1n's E_D on masked moments. Its evidence is K2 (the empty mask reproduces M1n's calibration, 0.047 / 0.384) and K3's planted parting pairs on a wobbling base (0.61 unmasked, −0.11 masked), a two-point dose (planted and unplanted); no dosed curve was produced.
