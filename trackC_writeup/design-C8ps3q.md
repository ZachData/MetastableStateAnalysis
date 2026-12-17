# Track C — design: C8′ (s3q), does any change of m break the pairing? (EXTENDED_STATE X6d)

**Read 2026-12-16 11:02: "the content of the swapped m matters, not its size, and the other tensors' swap keeps it"**
(S_r 5.43, S_o 5.39 against S_E 5.00; `status-C.md` "C8′ (s3q)"). The lean put this at 15 %.

**Opened 2026-12-16 09:30** under the user's "continue from state for a minimum of 8hrs". X6d is blocked on nothing
(`docs/EXTENDED_STATE.md` §2). It is a new question with its own design, not a re-run of (s3p). Tier 1, causal,
**description**: nothing is registered, and the table below fixes in advance how each outcome is worded.
Scan: `lit-C8s.md` "Added 2026-12-16" covers it (no source perturbs one layer type's Adam moment).
Budget: **1 unit plus a close-out, two runs (≈ 1.45 GPU-h) and their records (≈ 8 GPU-min); no re-runs, no
patching.** Exit: the read is written, or a check refuses. Trainer `c8ps3q_train.py`, reader `c8ps3q.py` and their
tests are **pushed before any update**.

## The question

(s3p) read "graded", at the edge of "either". T288_3's 288 m swapped into the attention weights alone leaves 0.11
of E's counted excess, and swapped into the MLPs alone 0.03. Two readings fit, and (s3p) cannot separate them:
- **located**: the pairing needs 256's own m in both groups;
- **fragile**: any change of m this large breaks it, whatever its content (`/challenge-pr` on #485, round 2).

This unit asks which one holds, with two arms:
- **XMr**: a **random** change to the MLPs' m, of exactly the size of (s3p)'s MLP swap, tensor by tensor.
- **XMo**: T288_3's m on the 40 **other** tensors (embeddings, LayerNorms, attention biases), which (s3p) did not swap.

## Runs (fixed here; (s3p)'s recipe, one change)

As (s3p) (`design-C8ps3p.md` "Runs"):
- order 3 (seed 2, `perm_sha256` `f35f66d80f48`);
- B_K's 256 state (`2f00c06adeb6`) and T288_3's 288 state (`9ba935b612d2`);
- step counter 256; v is B_K's 256 everywhere;
- rate 1.58 × the peak at 257–272, then 1;
- saves at 272 and 280–352;
- `Mets_hdd_storage/c8p/s3q/<run>`.

The groups are (s3p)'s (`c8ps3p_train.groups_of`, 12 / 24 / 40).

| run | m at start | ≈ GPU-min |
|---|---|---|
| **XMr_3** | on each MLP tensor i: B_K's m_i + δ_i. δ_i = z_i · ‖f_i − o_i‖ / ‖z_i‖, where z_i is standard normal from one CPU `torch.Generator` seeded 0, drawn in optimiser order, and f_i, o_i are T288_3's and B_K's m_i. B_K's m elsewhere | 43 |
| **XMo_3** | T288_3's m on the 40 other tensors, B_K's elsewhere | 43 |

So XMr changes each MLP tensor's m by exactly as much as (s3p)'s XMl did, in a random direction. ‖m_i‖ itself is
not matched: it is ≈ √(‖o_i‖² + ‖f_i − o_i‖²).

**No flat controls.** Each arm is read against BK_3, the flat run from B_K's own state. Four swap controls in (s3m)
and (s3p) read within ±0.012 of BK_3 (+0.004, +0.012, +0.012, −0.008), and (s3p)'s review (finding 2) asked that
this budget buy arms. A random δ's own flat effect is therefore not measured; see "Not established".

**Checks (each refuses):**
- Both sources' sha256 prefixes match.
- After the mix, the weights are A0's 256 bit for bit; v is B_K's bit for bit; step counters are 256.
- Off the run's group, m is B_K's bit for bit.
- XMo: on its group, m is T288_3's bit for bit, over 40 tensors.
- XMr: on its group, m equals the mix rebuilt from the seed, bit for bit (24 tensors). Each ‖m_i − o_i‖ / ‖f_i − o_i‖ is within 1e-4 of 1, recorded with each tensor's cos(δ_i, f_i − o_i). *(2026-12-17, CodeRabbit on #486: the output records the ratios' and cosines' ranges, the largest |cos| and the count, not each tensor's values. No tensor has ‖f_i − o_i‖ = 0 in either source, so no ratio is undefined: checked on the source files, minimum 2e-4.)*
- Each run's lr is the table's at every logged update. The reader's independent check matches each run's 256 weights against A0's 256 file.

Each run's `meta.json` records both sources' full sha256, the group, the mode, the parameter names, the seed and the
trainer's code. The reader refuses any other.

**Dry run 2026-12-16 (CPU, before the freeze; nothing trained):** `_start_state` for both runs passes the mix checks.
XMr_3 changes 24 tensors, with size ratios 1 ± 4e-9 and cos(δ_i, f_i − o_i) from −0.055 to +0.037. XMo_3 swaps 40.
Both have step 256 and bit-equal weights. Tests: 18 pass.

## The read (fixed here, before any update)

Records come from (n2)'s producer unchanged, at 288, 304, 320 and 352. S is `c8ps1`'s count at τ 9.61e-05, with 1e-4
and 3e-4 beside:
- **S_r** is the mean over items of S(XMr − BK_3).
- **S_o** is the mean over items of S(XMo − BK_3).

The bootstrap uses 5000 draws over items, seed 0. The calibration gate is (s3v)'s, unchanged (`c8ps3v.calibration`,
which also yields BK_3's counts); the read refuses unless it passes. S_E is (p)'s 5.00. (s3p)'s per-item S_l comes from
its record (`data/trackC/c8p/2026-12-16-s3p/read.json`, sha256 `d9fb2ca394ad`, pinned; **amended before any (s3q)
output**: (s3p) was re-read at 09:37 with a swapped-name check added to both readers, CodeRabbit on #485 round 3. Its
S values are identical, and the pin is now `d4e15de32922`).

**How each outcome is worded** (description; the first match wins; the bars are (s3v)'s 2.50 and 0.50, placed, not
calibrated):

| S_r | S_o | written as |
|---|---|---|
| ≤ 0.50 | any | "a random change of the swap's size in the MLPs removes it as the swap did: the pairing breaks under any change of m this large (fragile; (s3p) does not locate it)" |
| ≥ 2.50 | ≥ 2.50 | "the content of the swapped m matters, not its size, and the other tensors' swap keeps it: the pairing sits in the attention and MLP m" |
| ≥ 2.50 | ≤ 0.50 | "the content of the swapped m matters, not its size, and the other tensors' m is needed too: every group's m must be 256's" |
| otherwise | | "graded": S_r / S_E and S_o / S_E with their CIs |

*Note 2026-12-17 (CodeRabbit on #486): S_r is counted against BK_3, not a flat run with the same random change, and there is one draw; the wordings above are read within that (`status-C.md` "C8′ (s3q)", Scope).*

Beside the table:
- the paired S_r − S_l (the random change against (s3p)'s swap, same tensors and sizes), with its CI;
- the counts per state (the step-352 bump of (s3p)'s finding 3: does it appear here?);
- the window loss (257–272) and the pre-clip ‖g‖ after it (273–288), against (s3p)'s, (s3m)'s and E;
- the cos(δ_i, f_i − o_i) and size ratios from the mix.

**Lean** (before any update; not a reading):

| outcome | lean |
|---|---|
| fragile (S_r ≤ 0.50) | 45 % |
| graded | 30 % |
| content, other keeps | 15 % |
| content, other needed | 10 % |

The basis: ‖f − o‖ is about as large as ‖o‖ (the carried-direction cosine between the two states is low: (s3g) beside,
XA 0.16–0.26), so δ rewrites the MLP update's direction for the window's first ≈ 10 updates much as the swap did.

## Not established, by design

- One order, one run per arm, one random draw (seed 0). A second seed would show the spread over draws.
- No flat control. A random δ might shift the flat run by itself (unmeasured); the read assumes it does not, on four earlier swaps' evidence.
- ‖m‖ is not matched, only the change. XMr's m is larger than either state's.
- A random δ is Gaussian per element. Real m is not, so "random" here means this one null.
- XMo swaps the embeddings with the rest of "other". If it removes the excess, which of the 40 tensors matter is not split.

## Worth challenging

1. **Random δ instead of F256's m** (the review suggested F256's matched foreign m as sharper). A matched foreign m
   asks "does another real 256 m break it?". A random one asks "does any change of this size?". The second is the
   fragility question as worded. F256's m mixes both, because it has real structure from another order.
2. **MLPs, not attention, for the random arm.** The MLP swap removed the most (0.03), so a random change that does
   *not* remove it there is the strongest evidence for content. Attention's 0.11 is closer to the bar.
3. **Reading against BK_3 without flat controls.** This halves the cost. It is weakest for XMr, whose perturbation is
   new in kind.

## No `tools.design_preflight` report (stated 2026-12-17, after output)

None was produced and the omission was not argued before the freeze, as `CLAUDE.md` requires (CodeRabbit on #486). What stood in its place, before any output: the calibration reproducing (p)'s S and (p″)'s per-item S through the same reader. This note is written after the output and is not pre-freeze evidence; the lapse is `LESSONS.md` 6, 2026-12-17.
