# Track C — design: C8′ (s3t), F256 / G256 split by m and v (X6c; X6's seventh and last unit)

**Opened 2026-12-17, pushed 09:42:17** (commit `0acbb386`; the first update at 09:42:23; times from the push log, corrected after #487 review 1) on the user's in-session answer to Blocked 241: "X6 extended to a 7th unit, on the record",
and asked which, "X6c, start now". Tier 1, causal, **description**: no label is registered. Scan: none new
(`lit-C8s.md`; (s3m)'s scan found no paper that swaps one Adam moment between checkpoints). Budget: **1 unit +
close-out, then X6 closes; four runs (≈ 2.9 GPU-h) and their records (≈ 16 GPU-min); no re-runs, no patching.**
Exit: the read written, or a check refuses. Trainer `c8ps3t_train.py` and its tests are **pushed before any update**;
the reader `c8ps3t.py` and its tests are **pushed before any record is made** (a departure from (s3m), which pushed
both first: the wording below is fixed now, so the reader can add no choice; Worth challenging 3).

## The question

A0's 256 weights under a foreign-but-matched 256 Adam state keep 0.19 of E's excess with F256's state ((s3f), S_F
0.97) and 0.59 with G256's ((s3g)). (s3m) put the 256-against-288 pairing in the **first moment**. **Is the F-against-G
spread in their m too?** (s3m) Parked (ii): could change "the amount through depends on the state" into "on its m".

## Runs (fixed here; (s3m)'s recipe, both moments foreign)

Order 3 (seed 2), BK_3's recipe (`c8pn2_train`: A0's 256, n_micro 512, compiled, bf16 autocast), each update's own
batch on order 3, `Mets_hdd_storage/c8p/s3t/<run>`. The optimiser starts from **v's source's whole 256 state with its
m replaced, tensor by tensor, by m's source's** (`c8ps3m_train.mix`, unchanged); step counter 256. Sources:
F256 `Mets_hdd_storage/c8p/s3f/F256/state256.pt` (sha256 prefix `1b50632026ff`), G256 `…/s3g/G256/state256.pt`
(`2fcad48e4259`), as X19f's gate recorded them (`status-C.md` "X19f").

| run | weights at start | m at start | v at start | rate (× 1e-3 at update s) | trained | saves | ≈ GPU-min |
|---|---|---|---|---|---|---|---|
| **XFG_3** | A0's 256 | F256's | G256's | 1.58 at 257–272, then 1 | 256 → 352 | 272, 280–352 | 43 |
| **XFG0_3** | A0's 256 | F256's | G256's | 1 | 256 → 352 | 280–352 | 43 |
| **XGF_3** | A0's 256 | G256's | F256's | 1.58 at 257–272, then 1 | 256 → 352 | 272, 280–352 | 43 |
| **XGF0_3** | A0's 256 | G256's | F256's | 1 | 256 → 352 | 280–352 | 43 |

Order of runs: XFG_3, XFG0_3, XGF_3, XGF0_3. The diagonal is (s3f)'s XF / XF0 (F's m and v) and (s3g)'s XG / XG0.

**Checks (each refuses):** both sources' sha256 prefixes, step 256, arm name and `done.json` before the mix; after
the mix every weight equals A0's 256 bit for bit, every m tensor its m source's, every v tensor its v source's,
every step counter 256 (`c8ps3m_train.check_mix`); each arm and its control share both sources (`check_table`);
each run's lr exactly its table's; each run's saved step-256 weights equal A0's step-256 file (the reader, as
(s3m)'s `check_a0_256`). Each run's `meta.json` records both sources' full sha256 and the trainer's code.

## The read (fixed here, before any update)

Records by (n2)'s producer unchanged, S by `c8ps1`'s count at τ 9.61e-05 (1e-4 and 3e-4 beside), summed over 288,
304, 320, 352, per item over `val`'s first 256 items, exactly as (s3m). Write S_xy for m from x, v from y, each
S(arm − its flat control): **S_FG** (XFG − XFG0), **S_GF** (XGF − XGF0); the diagonal S_FF (XF − XF0) and S_GG
(XG − XG0) per item from (s3f)'s and (s3g)'s records (digests pinned in the reader). On the 2 × 2:

- D = S_GG − S_FF (the spread to explain); Δm = ½[(S_GF − S_FF) + (S_GG − S_FG)] (moving m from F's to G's, averaged
  over v); Δv = ½[(S_FG − S_FF) + (S_GG − S_GF)]; Δm + Δv = D exactly; I = S_GG − S_GF − S_FG + S_FF.
- **share_m = Δm / D**, CI from 5000 bootstrap draws over items (seed 0, the same draws for every quantity).

**How it is worded (description; first match):**

| condition | written as |
|---|---|
| D's CI includes 0 | "the two foreign states' spread is not separated on these items: no split read" (Δm, Δv beside) |
| share_m's CI lies above 0.5 | "the spread between the two foreign states is mostly in their first moment" |
| share_m's CI lies below 0.5 | "the spread is mostly in their second moment" |
| otherwise | "not separated: m and v each carry part" (share_m with its CI) |

Beside: I with its CI (an additive 2 × 2 puts it near 0); each cell's S / S_E (S_E (p)'s 5.00); each arm's own swap
excess against BK_3 (XFG0 − BK_3, XGF0 − BK_3); per-state counts; each run's logged loss and pre-clip ‖g‖ over
257–272 and 273–288 against XF's, XG's and E's. (The carried-direction cosine of each mixed state, as (s3g)'s beside, was listed in the 09:42 push and **dropped in the reader's push (09:57:48), before any record**: it needs (s3g)'s separate beside script; Parked.)

**Lean** (before any update; not a reading): mostly m 45 %, not separated 35 %, mostly v 10 %, no split read 10 %.

## Not established, by design

One order, one run per cell (run noise unmeasured here; order R's re-run pair moved S by 0.18 at most, against a
D of ≈ 2.0); the diagonal's runs are 3–4 days older, under (s3f)'s and (s3g)'s own trainers (same recipe, other code
hashes), so the 2 × 2 mixes code versions; m and v are not independent inside Adam (the update is m / √v), so "in
m" means "this m with this v"; the step counter is 256's in all four; two foreign states, not a distribution.

## Worth challenging

1. **The cross cells, not each foreign m with B_K's own v.** Each foreign m under B_K's v (as (s3m)'s XM) would ask
   whether a foreign m alone reproduces its whole state's value; the cross design completes a 2 × 2 whose diagonal is
   already measured, so the split of the spread is read from four cells with no new reference. Rejected the other
   because its contrast (foreign m against own v) is (s3m)'s question again.
2. **Flat controls** for each arm, as (s3m) (the swap alone moves the counts in (s3v)): the 2.9 GPU-h.
3. **The reader after the trainer.** Pushing the reader before any record, not before any update, let the runs start
   ≈ 40 min sooner (the user asked for runs going by about 1 PM). The rule is fixed in this file; the reader only
   implements it and is reviewed against it.
4. **share_m against 0.5** is a placed bar (the midpoint), not calibrated; with D ≈ 2.0 and item CIs of ≈ ± 0.3 per
   cell, "not separated" is likely unless one moment carries most of it.

## Amended 2026-12-17: the diagonal re-run (the user's, on #487's review finding 4; before any record)

The review noted that the read's CI resamples items only, while each cell is one run: a re-run pair on order R moved S
by up to 0.18, which is ≈ ±0.09 in share_m at D ≈ 2, and the diagonal cells come from older trainers. Of the three
options offered (a margin beside, a caveat only, a re-run), the user chose **re-running one diagonal pair**:

- **XFF_3 / XFF0_3**: F256's whole Adam state on A0's 256 weights, (s3f)'s cell, trained by `c8ps3t_train`'s
  own loop through `c8ps3u_train.py` (which adds the two rows at call time and leaves `c8ps3t_train` and its hash
  untouched). Queued after the four runs; ≈ 1.4 GPU-h past X6c's 2.9.
- **gap** = mean S_FF(re-run) − mean S_FF((s3f)): one re-run of one cell, so run noise plus the old trainer's code.
- **Allowance** on share_m: a = |gap| / |D|. Δm weighs four cells by ½, so with independent noise of sd σ per cell
  sd(Δm) = σ ≈ |gap|/√2. Taking |gap| is conservative by √2, and it also covers the code difference.
- **Wording, amended (first match).** D's CI includes 0 → "no split" (unchanged). share_m's CI above 0.5 + a → "mostly in
  their first moment"; below 0.5 − a → "mostly in their second moment"; above 0.5 but not by a → "leans to the first
  moment on items, by less than the re-run allowance: not separated from run noise" (and the mirror for v);
  otherwise "not separated: m and v each carry part". With a = 0 the table is the one above.
- **Beside:** the gap with its item CI, and the whole summary with S_FF taken from the re-run instead of (s3f) (a
  code-matched diagonal).

Not established by it: one re-run is one draw of the run noise, and it is on F's cell only; G's cell and the
off-diagonal cells are assumed to carry the same noise. A gap near 0 says the old and new code agree on this cell,
not that run noise is small in general (on the same seed and order, the trainer may be close to deterministic).

The reader also re-checks the library's `val` prefix hash in `read`, as `arm_records` does (#487 review finding 8:
the diagonal is paired with the new cells by position).

## Reader, pushed 2026-12-17 09:57:48, before any record (training under way since 09:42)

`c8ps3t.py`, tests `tests/test_trackC_c8ps3t.py`: the rule's synthetic gate (a planted 2 × 2 with the spread all in
m, all in v, and half each reads `IN_M`, `IN_V`, `BOTH`, with share_m within 0.1 of the plant and I's CI across 0;
a planted null reads "no split"). The diagonal loads from the pinned records as S_FF 0.973 and S_GG 2.934 (the
recorded 0.19 and 0.59 of S_E). The read itself also re-runs (s3v)'s calibration (E and L against BK_3) and
refuses if it fails.

