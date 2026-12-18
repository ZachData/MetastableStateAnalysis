# Track C — design: C8′ (s3h), a third foreign-but-matched Adam state (EXTENDED_STATE X1c)

**Closed 2026-12-18 13:27 at its budget: R_h "keeps" (robust), rank rule "rank broken"** (`status-C.md` "C8′ (s3h)").
**Opened 2026-12-18 09:57** on the user's choice in session ("X1c third foreign state"). **Frozen as proposed by the user
2026-12-18 ~11:40 (Blocked 250, "Freeze as proposed"), H256 at step ≈ 220, before the gate and before any arm.** The
reader and rank rule are `c8ps3h.py` (written after the freeze, before the gate; `predict` writes `predict.json` once,
refusing if an arm has started). Tier 1, causal, one order for the arms, one factor. Scan: none new (`lit-C8s.md`). Budget:
**1 unit + close-out: one rebuild and two arms (≈ 1.9 + 1.4 GPU-h, ≈ 10 min records and gate); no re-runs.** Exit:
R_h and the rank rule read, or a check refuses.

## The question

(s3f) and (s3g) put two matched foreign states of A0's age at S 0.97 and 2.93 (0.19 and 0.59 of E's 5.00); (s3v)'s
later state at 0.46. Beside (post hoc), S ran in the order of the states' **carried-direction cosine** with A0's own
(mean over groups: XG 0.55 > XF 0.51 > XA 0.21) and not of √v correlation. Three points make a rank, not a law
(`status-C.md` "C8′ (s3g)", Parked (i)). X1c asks whether a fourth state falls where its cosine puts it.

## Runs (s3g's, with the order seed 5; code `c8pforeign_train.py --state H`)

| run | weights at start | Adam's state at start | rate | updates | ≈ GPU-min |
|---|---|---|---|---|---|
| **H256** (the rebuild) | Pythia-70m step 0 | fresh | A0's `lr_pythia(s − 1)` | 0 → 256, rows of iterations 0–255 permuted by seed 5 | 115 |
| **XH_3** | A0's 256 | H256's at 256 | 1.58 at 257–272, then 1 | 256 → 352, order 3 | 43 |
| **XH0_3** | A0's 256 | H256's at 256 | 1 | 256 → 352, order 3 | 43 |

`c8pforeign_train.py` is `c8ps3g_train.py` with the letter and seed as an argument (s3g Parked (i), `/challenge-pr` on
#483 finding 7), plus three bindings s3g lacked (CodeRabbit on #483, findings 6–7): `state256.sha256` beside the state,
the gate records it and is write-once, each arm checks the file against the gate's digest and writes it into `meta.json`.
**Gate before any arm:** s3g's bands unchanged (Σ√v ratio in [0.85, 1.15]; MLP and attention median √v ratios in
[0.8, 1.25]; step 256; finite; loss over 245–256 within 0.15 of A0's). If it refuses, no arm runs and the unit closes at
"the third rebuild is not a matched state".

## The read (fixed here, before any update)

**(i) R_h**, s3g's rule: S_H = mean over items of S(XH − XH0) (records by (n2)'s producer, `c8ps1`'s count at τ 9.61e-05
over 288, 304, 320, 352; 5000 bootstrap draws over items, seed 0), labelled by the bars ("keeps" ≥ 2.50, "damps"
≤ 0.50, "graded" otherwise; "robust" if every CI corner gives it).

**(ii) The rank rule, the new statistic.** After the gate and **before either arm trains**, the carried-direction
cosine of H256's state against A0's own (`c8ps3f_beside.compare`, groups through the optimiser's order, mean over the
MLP / attention / other medians: c_H) is computed and written to `predict.json`. Its rank among c_A 0.21, c_F 0.51,
c_G 0.55 places a predicted interval for S_H between the neighbouring states' S (S_A 0.46, S_F 0.97, S_G 2.93; open
at the ends):

| outcome | reading, written now |
|---|---|
| S_H's CI inside the predicted interval | **"rank holds"** on four states: S follows the carried direction's cosine (still a rank, one order per state) |
| S_H's CI wholly outside it | **"rank broken"**: the three-point order was not the cosine's; the spread is state-specific in another way, or noise |
| otherwise | **"unclear"** |

If c_H ties a neighbour within 0.02 (the MLP / attention difference between F and G was ≤ 0.02), the interval is the
union of the two neighbouring intervals.

Beside (description): S(XH0 − BK_3); S(XH − BK_3); per-state counts; window loss and pre-clip ‖g‖ against E's, XF's,
XG's, XA's; √v correlation by group; the four states' S against both closeness measures.

**Calibration (as s3g):** the reader reproduces (p)'s pinned S (5.00) and (p″)'s (0.086), else refuses; the rank rule
on planted c and S values in the tests.

**Lean** (before any update): R_h "graded" 55 %, "keeps" 25 %, "damps" 20 %; rank rule "rank holds" 35 %,
"unclear" 40 %, "rank broken" 25 % (a second order of one recipe gave XF and XG nearly equal cosines, 0.51 / 0.55, and
S threefold apart, so the cosine may not resolve a fourth).

**Not established by design:** three states of one recipe and age, one order each; m and v together (232 (b)); one
order and one factor for the arms; run noise unmeasured (order R's re-run pair moved S by 11 %); a four-point rank is
not a dose-response; the cosine mixes m and v.

**Preflight** (`design_preflight`, argued): the instrument is s3g's (trainer logic, gate, reader) with its outputs
known (S_F, S_G reproduced by their own records); the new parts are the parameterisation (tests compare state H's
tables, rates, saves and gate logic with s3g's) and the rank rule (pure tests).

## Worth challenging

1. **The rebuild runs before the freeze** (it produces no S and no cosine is read until after the gate); the arms and the
   read wait for it. If the design is rejected, ≈ 1.9 GPU-h is spent for nothing.
2. **c as the mean of three group medians** is s3g's post hoc summary; fixing it now makes it a prediction, but the
   choice of summary was made after seeing three points.
3. **Bars and S_A reused** (XA's state is 288, a different age and lineage); dropping XA leaves a two-point interval.
