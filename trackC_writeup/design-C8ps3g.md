# Track C — design: C8′ (s3g), a second foreign-but-matched Adam state (EXTENDED_STATE X1b)

**Opened 2026-12-14 ~06:00** on the user's "continue from state for a minimum of 8hrs" (STATE "Next" names X1b; its
cost row says "nothing; a new design (the user's call: it extends a closed unit)"; **recorded "taken on
`continue`, the user to confirm"**, as (s3f) was). Tier 1, causal, one fixed label, one order for the arms, one factor.
Scan: none new (`lit-C8s.md` covers it). Budget: **1 unit + close-out; one rebuild and two arms (≈ 2.1 + 1.5 GPU-h,
≈ 15 min records, ≈ 15 min gate and checks); no re-runs, no patching.** Exit: R_g read, or a check refuses.
Written and pushed with its trainer `c8ps3g_train.py`, reader `c8ps3g.py` and their tests **before any update**.

## The question

(s3f) read XF (A0's 256 weights under F256's 256 state, F256 = A0's recipe rebuilt on order seed 3): S_F 0.97
[0.75, 1.22] = 0.19 of E's 5.00, "graded" (XA's 0.09). One foreign state. Two readings of 0.19 are open
(`status-C.md` "C8′ (s3f)", Parked (i)): **(1)** a foreign state of A0's age lets ≈ 0.1–0.3 of E's excess through
whatever the foreign order is, so "a foreign state removes ≈ 80 %" is a statement; **(2)** 0.19 is that state's
value, and another order could land near "keeps" (2.50) or near "damps" (0.50), so it is one draw.

**The control.** The same rebuild with **SEED_F = 4** (orders: A0's own = the identity, BKR's = 1, BK_3's = 2,
F256's = 3; any seed outside these would do, placed before any update), then the same two arms:
XG_3 (A0's 256 weights, G256's state, 1.58 × the peak over 257–272) and XG0_3 (flat control). Everything
else is (s3f)'s: batches (order 3's), start bytes, rate table, saves, `check_swap`, S's four states, τ.

## Runs (fixed here; (s3f)'s table with the seed changed)

| run | weights at start | Adam's state at start | rate (× 1e-3 at update s) | trained | ≈ GPU-min |
|---|---|---|---|---|---|
| **G256** (the rebuild) | Pythia-70m step 0 | fresh | `lr_pythia(s − 1)` | 0 → 256 | 120 |
| **XG_3** | A0's 256 | G256's at 256 | 1.58 at 257–272, then 1 | 256 → 352 | 43 |
| **XG0_3** | A0's 256 | G256's at 256 | 1 | 256 → 352 | 43 |

G256's rows: iterations 0–255's `rows`, permuted by `np.random.default_rng(4).permutation` (`c8pm_train.order`, with
its hook refusing an identity order, a non-bijection, or a block equal to A0's).

## The gate before any arm (the same bands as (s3f)'s; computed on CPU)

Σ√v ratio in [0.85, 1.15]; per-group median √v ratio (MLP, attention weights) in [0.8, 1.25]; every `step` 256;
finite; loss over updates 245–256 within 0.15 of A0's. **One difference, a correction and not a rule:** (s3f)'s
gate labelled the optimiser's tensors by `named_parameters()`'s order, which is wrong (`status-C.md` "Correction to
the gate's labels"); this copy takes the names in the optimiser's own order (`c8ps3f_beside.optimizer_names`) and
keeps LayerNorm weights out of "attention" (`group_of_name`). The gate's bands do not move. If it refuses, **no arm runs**
and the unit closes at "the second rebuild is not a matched state".

## The read (fixed here, before any update)

As (s3f): records by (n2)'s producer unchanged, S by `c8ps1`'s count at τ 9.61e-05 over the four states
288, 304, 320, 352, S_G = mean over items of S(XG − XG0), 5000 bootstrap draws over items, seed 0. **R_g labels S_G by
(s3f)'s bars** ("keeps" ≥ 2.50, "damps" ≤ 0.50, "graded" otherwise; "robust" if every CI corner gives the label).
**The new statistic is the paired comparison with the first state**: D = S_G − S_F per item (S_F pinned from
`data/trackC/c8p/2026-12-12-s3f/read.json`, 0.97; same items, same bootstrap), "separated" if D's CI excludes 0.

| outcome (first match) | reading, written now |
|---|---|
| R_g = "graded" and D not separated (**agrees**) | 0.19 is **typical of two matched foreign states of age 256** (one order each): "a matched foreign state lets ≈ 0.2 of E's excess through" is a statement about two draws |
| R_g = "graded" and D separated | both let some through, **the amount depends on the state** (0.19 is one value of a spread); beside, the closeness of the three states (below) |
| R_g = "damps" | XF's 0.19 was the leakier of two; a foreign matched state mostly damps (≤ 0.10 of E's) |
| R_g = "keeps" | XF's damping was one state's; a foreign matched state can keep the overshoot |

Beside (description, no rule): S(XG0 − BK_3) (the swap's own excess); S(XG − BK_3); S_G − S_A (XA's 0.46 per item);
the per-state counts; both runs' logged loss and pre-clip ‖g‖ over the window and the 16 updates after, against
XF's, E's and XA's; **the closeness of the three foreign states to A0's own** (√v correlation and carried-direction cosine
by group, `c8ps3f_beside.compare`, groups through the optimiser's order) set beside their S: three points, a rank, not a
dose-response.

**Calibration (as (s3f)):** the reader's `calibrate` reproduces (p)'s pinned S (mean 5.00) and (p″)'s (0.086), and the
reader refuses otherwise; R_g on planted values (5.0 keeps, 0.09 damps, 1.5 graded, 2.5 keeps, 0.5 damps) and the paired
comparison on planted shifts are in `tests/test_trackC_c8ps3g.py`.

**Lean** (before any update; not a reading): "agrees (graded, not separated)" 40 %, "graded and separated" 25 %,
"damps" 25 %, "keeps" 10 %. The closeness numbers (XF's state was *closer* to A0's than XA's, and let more through) point
toward a spread that tracks closeness, so a separated D is not a surprise; a second order of the same recipe
and age should land nearer to F256 than to T288_3 in closeness, hence the weight on "graded".

**Not established by design:** two states (two orders, SEED_F 3 and 4), so "every matched foreign state" is
still an extrapolation; m and v come together (232 (b)); time- and procedure-matched, not weights-matched; one order
and one factor for the arms; run noise unmeasured on these arms (order R's re-run pair moved S by 11 %, 0.18 at most),
so a "separated" D of < 0.18 would be inside the one noise estimate we have; the S-against-closeness rank has three points.

## Worth challenging

1. **Two modules copied, not a parameter.** `c8ps3g_train.py` and `c8ps3g.py` are `c8ps3f_train.py` and `c8ps3f.py`
   with the seed, names and roots changed (and the gate's two label fixes). The alternative was to give the (s3f) modules a seed
   argument; that changes their hashes, which sit in every (s3f) run's `meta.json` and `read.json`, so the first
   state's record would stop naming its own code. The price is ≈ 700 duplicated lines.
2. **The rule's "agrees".** Same label and D's CI containing 0. The alternative (a tolerance band on S_G / S_F) would
   be placed, not calibrated; D's CI is over items only, so "not separated" at 256 items is a weak statement about run
   noise, which is unmeasured.
3. **One more state is not "any".** Two orders cannot separate "typical" from "two lucky"; a third would. The
   unit stops at two because it is one rebuild each (1.9 GPU-h).
4. **Bars reused.** 2.50 and 0.50 are (s3v)'s, placed not calibrated; reusing them keeps S_G comparable with S_F.
