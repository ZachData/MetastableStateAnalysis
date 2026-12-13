# Track C — design: C8′ (s3f), a foreign-but-matched Adam state (Blocked 232 (a))

**Opened 2026-12-12** on the user's "continue from state for at least 6hrs", taking Blocked 232's
recommendation **(a)** after (d) ("Recommend (d), then (a)"); **recorded "(a) taken, the user to confirm"**.
(b) and (c) stay in 232. **Written and pushed with its trainer `c8ps3f_train.py`, reader `c8ps3f.py` and
their tests before any update.** Tier 1, causal, one fixed label, one order, one factor. Scan: none new
(`lit-C8s.md` covers it; no paper found there swaps an optimiser's state between runs). Budget: **1 unit +
close-out; one rebuild and two arms (≈ 2.1 + 1.5 GPU-h, ≈ 15 min records); no re-runs, no patching.**
Exit: R_f read, or a check refuses.

## The question

C8′ (s3v) read "both needed": XA_3 (A0's 256 weights under T288_3's Adam state at 288, 1.58 × peak at
257–272) gives S 0.46 against E's 5.00 (XA0_3 its flat control); XB_3 (288's weights under B_K's 256
state) gives S 0.18 against L's 0.09. The close-out says what it does **not** establish (`status-C.md`
"C8′ (s3v)"): whether "both needed" is a property of the *pairing* of 256's weights with 256's own state,
or of *any* mismatch — a foreign state may damp the excess, e.g. a momentum that does not point along the
weights' own gradient. T288_3's 288 state is both foreign (another time, other weights) and later.

**The control.** Give A0's 256 weights an Adam state that is foreign but matched: the state a *rebuild of
A0 on another data order* holds at its step 256 (same init, same 256 updates of the same rows, same
recipe, only the order in which the rows meet the updates differs). It is the same age as 256's own,
built by the same procedure, and not made from A0's batches.

- **If S_F stays high** (the excess survives a foreign but matched state) the damping XA saw is not "any
  mismatch": it is something 288's state has that a same-age foreign one lacks (age, or its weights'
  path), and "paired with its own state" stays standing for the *time-matched* part only.
- **If S_F is low** (like XA's) any foreign state damps it: "both needed" read the swap, and the
  early excess needs A0's *own* batches' state, not a state of the right age.

## Runs (fixed here; order 3 for the arms, as XA's)

| run | weights at start | Adam's state at start | rate (× 1e-3 at update s) | trained | saves | ≈ GPU-min |
|---|---|---|---|---|---|---|
| **F256** (the rebuild) | Pythia-70m step 0 (A0's init) | fresh | `lr_pythia(s − 1)` (A0's) | 0 → 256 | `state256.pt` (the whole state), `ckpt/step256` | 120 |
| **XF_3** | A0's 256 (`c8_causal._init_state`) | F256's at 256 | 1.58 at 257–272, then 1 | 256 → 352 | 272, 280–352 | 43 |
| **XF0_3** | A0's 256 | F256's at 256 | 1 | 256 → 352 | 280–352 | 43 |

**F256's data order:** the rows of iterations 0–255 (`rows[0 : 256 × 1024]`), permuted by
`np.random.default_rng(SEED_F).permutation`, **SEED_F = 3** (orders 1 and 2 are BKR's and BK_3's; any
seed ≠ the identity would do, placed before any update); update s takes the (s − 1)th block of 1024
(`c8pm_train.order(3, window=(0, 256))`, `batch_of`, `check_hook`, which refuses an identity order, a
non-bijection, or a block equal to A0's at any iteration). Recipe: A0's (`c4_train.build`, `make_opt`,
`step_once`, `lr_pythia`; n_micro 512, compiled, bf16 autocast, float32 master), the log, resume and
divergence guards of `c8ps3v_train` (loss window kept in `resume.pt`). F256's own weights are **not**
used by any arm; they are kept to describe how far a second run of A0's recipe lands from A0's.
XF_3 and XF0_3 are `c8ps3v_train`'s XA_3 and XA0_3 with F256's state in place of T288_3's: the same
batches (order 3's, `mt.batch_of(rows, perm, s − 1)`), start bytes, rate table, saves, `check_swap` (every
weight and every m and v tensor bit-equal to its source, the step counter the source's).

## The gate before any arm (fixed here; computed on CPU from `state256.pt` and A0's `resume.pt`)

"Matched" must be measured, not named. XA's state (T288_3's at 288) had Σ√v +3.6 % against 256's and
per-tensor √v ratios with median 1.04 (MLPs), 1.16 (attention), 1.28 (embeddings, final norm) (design
(s3v)). F256's state must read, against A0's own at 256 (`c4pdf_bk._moments`):

| check | rule | refuses when |
|---|---|---|
| step counter | every tensor's `step` is 256 | any other |
| finite | every m and v tensor finite | any non-finite |
| Σ√v ratio | F256 / A0 in [0.85, 1.15] | outside (XA's was 1.036) |
| per-group median √v ratio | MLPs and attention weights each in [0.8, 1.25] | either outside |
| loss | mean logged loss over F256's updates 245–256 within 0.15 of A0's | outside |

If it refuses, **no arm runs** (the foreign state is not matched; the unit closes at "the rebuild is not a
matched state" with the measured ratios, and a different foreign state is a new design, the user's). Beside
(not rules): the cosine of F256's m with A0's per parameter group (a foreign m shares the batches'
common signal and not their noise, so it is expected well below 1); ‖Δw‖ of F256's 256 from A0's 256
over ‖A0's 256 − init‖; both runs' logged loss at 256.

## The read (fixed here, before any update)

Records by (n2)'s producer unchanged (`c8pn2._record`, `val`'s first 256 items), S by `c8ps1`'s count at
τ 9.61e-05 (1e-4 and 3e-4 beside), summed over the four states at offsets 32, 48, 64, 96 from 256: 288,
304, 320, 352, for XF_3 against its own flat control XF0_3. 5000 bootstrap draws over items, seed 0.
S_F = mean over items of S(XF − XF0). S_E = 5.00 (pinned, (p)); S_A = 0.46 (XA's, (s3v), pinned in
`data/trackC/c8p/2026-12-09-s3v/read.json`).

**R_f (point values; first match wins):**

| label | S_F | reading |
|---|---|---|
| "keeps" | ≥ 0.5 S_E (2.50) | a foreign but matched state still lets the overshoot bite: XA's damping is not "any mismatch" |
| "damps" | ≤ 0.1 S_E (0.50) | a foreign matched state damps as XA's did: "both needed" read the swap |
| "graded" | otherwise | S_F / S_E reported, beside S_A / S_E = 0.09 |

"robust" if every corner of the CI gives the same label. The bars are (s3v)'s (carry 0.5, none 0.1 of S_E;
the 0.50 floor is 2.7 × the largest same-recipe re-run difference in S seen, 0.18).
Beside, each with its CI: S(XF0 − BK_3) (the foreign state's own excess over the true state's flat run, as
(s3v) read XA0's); S(XF − BK_3); S_F − S_A (paired over items); per state, the share of items above 0, τ
1e-4 and 3e-4; each run's logged loss and pre-clip ‖g‖ over its window and the 16 updates after, against its
control's, E's and XA's (as (s3v)'s `_logs_beside`).

**Calibration (known answers on the real design points, in the tests and the reader's checks):** the
reader, run with (BKd158_3, BK_3) at 288–352, reproduces (p)'s pinned per-item S exactly (mean 5.00); with
(BKLd158_3, BK_3) at 320–384 it reproduces (p″)'s (mean 0.086), as `c8ps3v.calibration` does, and refuses
otherwise. R_f on planted values: 5.0 "keeps", 0.09 "damps", 1.5 "graded", 2.5 "keeps", 0.5 "damps".

**Lean** (before any update; written down, not a reading): "graded" 35 %, "keeps" 35 %, "damps" 30 %. XA's
momentum is a carried direction (cos 0.92 with its first step, (s3d)); a foreign m shares the batches'
common signal with A0's own but not their noise, so it points less along its own weights' gradient than
256's did, which pushes toward "damps"; the weights' sharpness (≈ 8× at 256, (r)) and Adam's v, near
equal for the same-age states, push toward "keeps". No stronger lean is honest.

**Not established by design:** one foreign state (one order, SEED_F 3), so "keeps" does not show every
foreign state keeps and "damps" does not show every damps; m and v come together (232 (b) separates
them); the arm is time-matched and procedure-matched, not weights-matched (the state belongs to F256's
weights, not A0's); one order for the arms and one factor; run noise unmeasured on these arms (order R's
re-run pair moved S by 11 %). It is the weights/state *pairing* that is tested, not a mechanism.

**No `tools.design_preflight` report**: its populations do not map onto a label on two arms' S (as
(s3v), (s1′i)); the known answers above are the evidence of what the reader returns on E and L, and the
gate above is the evidence that the state is matched.

## Worth challenging

1. **A rebuild on another order as "foreign but matched".** The alternatives were a *different step's*
   state (not matched in age), another order's state *from the window* (such as T288_3's at 280 or 296:
   the same recipe but later, and not at 256), or a synthetic state (a shuffled or scaled copy of A0's
   own m and v, which tests the statistic and not the pairing). The rebuild is the one control that is
   procedurally A0's own state, at its age, from other batches; its price is 2 GPU-hours and a
   numerical gate.
2. **The gate's bands.** [0.85, 1.15] and [0.8, 1.25] are placed from XA's own ratios (1.036; medians
   1.04, 1.16), not from a null; a foreign state that lands outside is refused, not read.
3. **One seed.** A second order would double the rebuild; a "graded" reading is the case where it
   would matter, and is Parked then.
4. **XF's controls are its own flat run.** As (s3v): the swap alone may move the counts; XF0 costs 43
   GPU-min and keeps the read paired.

## Where it stands

**Closed 2026-12-13 05:24: R_f "graded", robust (S_F 0.97 [0.75, 1.22]).** Numbers: `status-C.md` "C8′ (s3f)".
The text below is the 2026-12-12 14:30 state, kept as written.

### Before the close (2026-12-12 14:30; moved here from STATE)

- **Done:** F256 (A0 rebuilt on order seed 3, 256 updates, 1.9 GPU-h); its matched-state gate **passed**
  (Σ√v ratio 1.015, group medians **MLP 1.017 / attention 1.026** (the gate printed 1.016 / 1.021 on the wrong groups: `status-C.md`
  "Correction to the gate's labels"), loss difference 0.004; beside, corrected: carried-direction cosine with A0's 0.38 / 0.61 by group,
  ‖w256_F − w256_A0‖ / ‖w256_A0 − init‖ 0.118); XF_3 trained 256 → 352 (43 min).
- **Stopped by the user's shutdown:** XF0_3 at update 345 of 352; `resume.pt` at 336 (saves 280, 288, 304,
  320, 336 on disk). Nothing has been recorded or read.
- **To finish:** `Mets_hdd_storage/c8p/s3f_resume.sh` (resumes XF0_3, ≈ 5 min; `check-rebuild`; records for
  both arms ≈ 10 min; `c8ps3f read`), run from `Mets-work` on `claude/s3f-1212`. **Do not edit
  `c8ps3f_train.py`**: its hash is in every run's resume state and `meta.json`.
- **Then the Stop protocol:** a `status-C.md` section and row, `STATE`, `cost_log` row, PR with "Worth
  challenging", `/challenge-pr`.

## Note after the run (2026-12-13, `/challenge-pr` round 7, finding 5)

The calibration sentence above ("in the tests and the reader's checks") was done in the reader's checks on the real records (`read()` reproduces (p)'s 5.00 and (p″)'s 0.086); the tests cover the rule's arithmetic only (planted R_f, CI corners, the failed-check refusal, the table). `c8ps3f_beside.py` is outside `code_sha()`; its record names it by file name.
