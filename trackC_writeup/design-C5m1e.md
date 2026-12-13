# C5 M1e — which feature of dedup leaves 0.15 (frozen 2026-12-13, before any output)

**Opened 2026-12-13** from C5 M1r's Parked (i) (`docs/EXTENDED_STATE.md` X3e, a discovery **followed here; said so to the user**). Tier 1,
description; nothing registered. Scan: none new. Budget: **1 unit + close-out, one GPU pass on seeds 0, 1, 4 (≈ 12 GPU-min), no re-runs.**
Exit: the rules below read, or a known answer refuses.

## The question

At the centred cloud, β 3.5, step 1000 (seeds 0 / 1 / 4), C5 M1n's excess E_D reads 0.82 / 0.91 / 0.87 on the full cloud, **0.12 / 0.16 / 0.18** on the cloud with one
token per id (C5 M1d), and −0.01 / −0.04 / +0.01 on the full cloud with the same-id pairs masked out of its moments (C5 M1r). The masked and the dedup readings
remove the same pairs and differ by 0.1–0.2. **What does dedup change besides the pairs?** Three candidates, each with its control:

| candidate | what dedup does | arm |
|---|---|---|
| re-centring | the kept rows are centred over *their own* mean, not the full cloud's | **dedup_fc**: the dedup rows of the full-centred cloud (the full mean removed, rows already unit; no re-centring) |
| fewer rows | n falls to the dedup size n_u (38–57 % of n) | **sub**: a random subset of n_u rows (M1d's draw 0), centred over itself |
| position | the first occurrence of an id is earlier in the prompt than its repeats | **head**: the first n_u positions, centred over themselves |

Each arm is a unit-row cloud of n_u rows at every state; the **full** arm (all rows, centred over itself) is the known answer (C5 M1n's cell).

## The reads (family fixed here)

Per arm, step (512, 1000), seed (0, 1, 4): C5 M1n's pipeline unchanged (`null_and_surrogate`, common random numbers, 6 draws, the same generator seed as M1n's for the
same (seed, step) so the full arm's draws are M1n's; `drop_stats`, `cell_of`, `excess`, `label`): the excess E_D over the surrogate at β 3.5 over all 7 prompts' drops,
the label by M1n's bars (≥ 0.20 "beyond second order"; |E_D| < 0.10 "second order"; ≤ −0.10 "below the null"; else "graded"), "thin" below 10 drops. Raw is not read (no centring).

## The rule (placed; description)

On the **step 1000** cells (512 is thin for dedup, reported beside), per arm, E_D over the 3 seeds, read against the full arm's:

| arm | "holds" | "removes it" |
|---|---|---|
| **sub**, **head** (a size or a position control) | E_D ≥ 0.50 on ≥ 2 of 3 seeds ("size / position alone leaves the excess") | E_D < 0.20 on ≥ 2 of 3 ("size / position alone removes it"); else "partly" |
| **dedup_fc** | E_D < 0.10 on ≥ 2 of 3 and the dedup cloud's (C5 M1d) E_D ≥ 0.10 on the same seeds ("re-centring makes the 0.15") | E_D ≥ 0.10 on ≥ 2 of 3 ("not the centring": the 0.15 stays with dedup_fc) |

The unit's sentence names the candidate that is **sufficient** by these cells, if any, else "none alone".

## Known answers (refused otherwise)

| # | check | refuses when |
|---|---|---|
| K1 | the **full** arm's E_D equals C5 M1n's cell on every (seed, step) (same moments, same draws) | differs by more than 1e-9 |
| K2 | the full arm's moments equal C5 M1x's; the dedup arm of C5 M1d: dedup rows of `dedup_fc` are the same rows as M1d's dedup rows (token ids all distinct) | any differs |
| K3 | **planted**: a series with identical-id pairs parting on a wobbling base, with the base centred by a full-cloud mean that is large: the arm builders (dedup_fc, sub, head) produce unit rows, n_u rows, and dedup_fc differs from the self-centred dedup | any wrong |
| K4 | records populated, finite, shapes (25, 24) | any fails |

## Lean (written before any output, not a reading)

dedup_fc: "re-centring makes the 0.15" 30 %, "not the centring" 70 % (the same-id mask does not re-centre either, and it reads ≈ 0: if the mask's null at the cloud's own
mean reads ≈ 0, dedup_fc, which also has no same-id pairs, should too; what differs is the null at n_u rows, and the drops). sub and head: "holds" 55 %, "partly" 30 %, "removes it" 15 %.
So the most likely reading is **"none alone"** (the 0.15 is a joint effect of fewer rows and a different drop set), 45 %.

## Not covered

Raw frame, β ≠ 3.5, step 512 (thin), other prompts, a position-matched control that keeps the same *ids* but moves positions, a dedup that keeps the last occurrence.

## Worth challenging

1. **dedup_fc uses the full-cloud's mean on a half-cloud**: the cloud's mean over n_u rows is not zero, so the null's `mu` is non-zero; that is the point, but it is a different object from the masked one.
2. **head is not a position-matched control** for first-occurrence dedup (which keeps tokens from all over the prompt but biases them early); it is the bluntest early-position control.
3. **The bars (0.50 / 0.20 / 0.10) are placed**; the full arm's 0.8–0.9 and dedup's 0.12–0.18 bracket them.

## No `tools.design_preflight` report (added 2026-12-13 after CodeRabbit on #482; this is an argued omission, not pre-freeze evidence)

CLAUDE.md asks a design to cite its preflight report's sha256 before it freezes, or argue the omission. None was run before this freeze. The unit compares four arms through C5 M1n's pipeline against fixed bars; its evidence is K1 (the full arm's E_D equals C5 M1n's to 0.0), K2 and K3's builder checks. It has no planted dose curve of its own (M1n's, post hoc, is the nearest).
