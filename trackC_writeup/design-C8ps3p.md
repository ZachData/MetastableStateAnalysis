# Track C — design: C8′ (s3p), which part of m (EXTENDED_STATE X6b)

**Read 2026-12-16 09:12: "graded", at the edge of "either"** (`status-C.md` "C8′ (s3p)"). **Opened 2026-12-16 06:00** (frozen at `cd513f72`, 06:06; queue launched 06:06) under the user's "continue from state for a minimum of 8hrs". The row (X6b, `docs/EXTENDED_STATE.md`
§2) says it is blocked on nothing. It is a new question with its own design, not a re-run of (s3m). Tier 1, causal,
**description**: nothing is registered, and the sentences below fix in advance how each outcome is worded.
Scan: `lit-C8s.md`, "Added 2026-12-16" (no source swaps one layer type's Adam moment). Budget: **1 unit plus a
close-out, four runs (≈ 2.9 GPU-h) and their records (≈ 16 GPU-min); no re-runs, no patching.** Exit: the read is
written, or a check refuses. Trainer `c8ps3p_train.py`, reader `c8ps3p.py` and their tests are **pushed before
any update**.

## The question

(s3m) read **"the pairing is in the first moment"**. A0's 256 weights, with B_K's 256 v and T288_3's 288 m, keep
0.06 of the early overshoot's counted excess (S_M 0.31 per item against S_E 5.00). **Which tensors' m carries it:
the attention weight matrices' (query-key-value and output: the OV turn's own parameters, C10) or the MLPs'?**
The answer decides whether the carried direction (s3d, s3m) is a property of attention, linked to X19's question of
what the optimizer is doing at the turn, or of the MLPs, which write the raw energy drops at 1000 (C5 M1ae).

## Runs (fixed here; (s3m)'s recipe, one group's m swapped)

As (s3m) (`design-C8ps3m.md` "Runs"): order 3 (seed 2, `perm_sha256` `f35f66d80f48`) and BK_3's recipe; the optimiser
starts from **B_K's 256 state** (sha256 prefix `2f00c06adeb6`); T288_3's 288 state (`9ba935b612d2`); step counter 256;
`Mets_hdd_storage/c8p/s3p/<run>`. **Groups** are `c8ps3f_beside.group_of_name` over the optimiser's own parameter order
(`optimizer_names`, the fixed order of CodeRabbit on #482). They are **attn**, the 12 attention weight matrices
(`attention.*.weight`); **mlp**, the 24 MLP tensors, weights and biases; and **other**, the 40 remaining tensors
(embeddings, LayerNorms, attention biases), which this unit does not swap.

| run | m at start | v at start | rate (× 1e-3 at update s) | trained | saves | ≈ GPU-min |
|---|---|---|---|---|---|---|
| **XMa_3** | T288_3's on attn, B_K's elsewhere | B_K's 256 | 1.58 at 257–272, then 1 | 256 → 352 | 272, 280–352 | 43 |
| **XMa0_3** | as XMa_3 | B_K's 256 | 1 | 256 → 352 | 280–352 | 43 |
| **XMl_3** | T288_3's on mlp, B_K's elsewhere | B_K's 256 | 1.58 at 257–272, then 1 | 256 → 352 | 272, 280–352 | 43 |
| **XMl0_3** | as XMl_3 | B_K's 256 | 1 | 256 → 352 | 280–352 | 43 |

The runs go in the order XMa_3, XMa0_3, XMl_3, XMl0_3.

**Checks (each refuses):**
- Both sources' sha256 prefixes match, checked before the mix.
- After the mix, the weights are A0's 256; every m tensor is T288_3's if its group is the run's and B_K's otherwise; every v tensor is B_K's; all bit for bit.
- The step counters are all 256.
- The group counts are 12 / 24 / 40.
- Each run's lr is its table's at every logged update.
- Each arm and its control share their 256 bytes and their first loss, and differ at 352.
- The reader's independent check matches each run's saved 256 weights against A0's 256 file (`c8ps3m.same_tensors`).

Each run's `meta.json` records both sources' full sha256, the swapped group, the group's parameter names and the
trainer's code. The reader refuses any other.

**Dry run 2026-12-16 (CPU, before the freeze; nothing trained):**
- `_start_state` for XMa_3 and XMl_3: the mix checks pass, with 12 and 24 tensors swapped, step 256, weights bit-equal.
- Σ‖m‖² shares (attn / mlp / other): B_K's 256 state 0.14 / 0.48 / 0.38; T288_3's 0.18 / 0.51 / 0.31. (Rounding: the mlp share is 0.4747, so 0.47. Noted after the read, `/challenge-pr` on #485 round 2, finding 5.)
- (s3v)'s calibration passes on the stored records: S_E 5.00, L reproduces (p″) and reads ≤ 0.50.
- (s3m)'s pinned S_M reads 0.3125 over 256 items.

## The read (fixed here, before any update)

The records come from (n2)'s producer unchanged, at 288, 304, 320 and 352. S is `c8ps1`'s count at τ 9.61e-05 (1e-4 and 3e-4 beside):
- **S_a** is the mean over items of S(XMa − XMa0).
- **S_l** is the mean over items of S(XMl − XMl0).

The bootstrap takes 5000 draws over items, seed 0. The calibration gate is (s3v)'s, unchanged (`c8ps3v.calibration`):
- the planted effect E and the planted null L against BK_3 must reproduce (p)'s and (p″)'s pinned per-item S;
- L must read ≤ 0.50.

The read refuses otherwise. S_E is (p)'s 5.00. S_M, (s3m)'s whole-m swap at 0.31, comes from its per-item S in `data/trackC/c8p/2026-12-15-s3m/read.json` (sha256 prefix `f1e7573e2fbe`, pinned in the reader).

**How each outcome is worded.** This is description; the first match wins; the bars are (s3v)'s 2.50 and 0.50, placed, not calibrated.

| S_a | S_l | written as |
|---|---|---|
| ≤ 0.50 | ≥ 2.50 | "attention's m carries the pairing: its swap alone removes the excess, the MLPs' does not" |
| ≥ 2.50 | ≤ 0.50 | "the MLPs' m carries the pairing" |
| ≤ 0.50 | ≤ 0.50 | "either group's swap removes it: both groups' m must be 256's" |
| ≥ 2.50 | ≥ 2.50 | "neither group's swap alone removes it: the pairing needs m across groups, or the unswapped 'other' tensors" |
| otherwise | | "graded": S_a / S_E and S_l / S_E with their CIs, and which is nearer S_M |

Beside the table:
- the paired D = S_a − S_l per item, with its CI;
- S_a and S_l each against S_M, paired;
- each run's own swap excess (XMa0 − BK_3, XMl0 − BK_3);
- the counts per state;
- the window loss (257–272) and the pre-clip ‖g‖ after it (273–288), against (s3m)'s XM and E;
- the share of ‖m‖² each group holds in T288_3's and B_K's states, so the reader can see whether a group's effect follows its share of the step.

**Lean** (before any update; not a reading):

| outcome | lean |
|---|---|
| graded | 35 % |
| MLPs | 30 % |
| attention | 15 % |
| neither | 15 % |
| either | 5 % |

The basis is that C5 M1ae has the MLPs writing the raw drops. The attention group is 12 tensors and the larger share of the carried-direction cosine ((s3g) beside: 0.61–0.63 against 0.37–0.38), which pulls the other way.

## Not established, by design

- Scope: one order, one run per arm, and 256 against 288 only.
- The **other** group is not swapped. "Neither" therefore cannot separate an interaction across groups from the other tensors' m.
- m acts through m / √v. "Attention's m" means it with B_K's v.
- The step counter is 256's in all four runs.
- Nothing finer than the group (which layer, Q/K/V against O) is tested. That is the next split if one group carries the excess.

## Worth challenging

1. **Two groups, not three.** Swapping "other" alone is a third pair of runs (≈ 1.5 GPU-h). It was left out to fit one session. "Neither" is worded so as not to over-read it.
2. **Flat controls again.** In (s3m) both half-swaps' own flat excess was ≈ 0 (+0.004, +0.012). Reading against BK_3 would halve the cost. The controls were kept because a group swap mixes two states' m within one model, which (s3m) did not do.
3. **The bars are (s3v)'s.** With S_M at 0.31, a group that carries the excess fully would read ≈ 0.3, and one that carries none would read ≈ 5. The placed bars sit far from both.

## No `tools.design_preflight` report (stated 2026-12-17, after output)

None was produced and the omission was not argued before the freeze, as `CLAUDE.md` requires (CodeRabbit on #486). What stood in its place, before any output: the known answers on E and L through the same reader, as (s3v)'s and (s3f)'s argued omissions. This note is written after the output and is not pre-freeze evidence; the lapse is `LESSONS.md` 6, 2026-12-17.
