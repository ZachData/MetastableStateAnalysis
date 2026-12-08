# Track C — design: C8′ (s2′b), (s2)'s gradient statistics on the first data order

**Opened 2026-12-07** on the user's "continue on state for 5hrs" (STATE Blocked 226 (e); carried at
(s2′)'s close as (s2′b)). Claude's pick, the user's to overrule. Tier 1. Scan: `lit-C8s.md` (as (s2)).
Code `c8ps2b.py`, a wrapper that runs (s2)'s `c8ps2.train` unchanged on order 1 (tested in
`tests/test_trackC_c8ps2b.py`). **This design is pushed before any update.**

## What it is for

(s2′) read the calm on every stored arm in one statistic, ‖g‖, because only ‖g‖ is logged off
(s2)'s three runs; (s2) saw ‖g‖, c_g (successive-gradient cosine) and B_simple (the noise scale)
move together on order 3. `/challenge-pr` on #473 showed κ is a contrast with a twin still in its
restart bounce. This unit asks whether, on another order, the early arm's lower ‖g‖ comes with the
same two signatures: **c_g up (the twin alternates, the arm less) and B_simple up (noise-dominated)**.

## The runs

`c8ps2.train` unchanged (its `step_stats` is `c4_train.step_once` line for line, plus the
statistics), with the wrapper setting: the data order to order 1 (`c8pm_train.order(None)`: the
identity over the window, so each batch is C4's own, `c4_train.batch_of`; checked batch by batch),
the originals to order 1's runs, and a new root `Mets_hdd_storage/c8p/s2b`.

| run | recipe | its original | updates | ≈ GPU-min |
|---|---|---|---|---|
| T1 (twin) | B_K's: the peak, flat, from A0's 256 with B_K's moments | `c4pdf/BK` (re-run `c8/u2/BK2`) | 257–320 | 29 |
| E1 (early) | B_K↑'s: 1.5054 × peak over 257–272 | `c8/u3/BKup_c1.5054` | 257–320 | 29 |

No late run: (s2′) read order 1's late arm in ‖g‖, and the budget is ≈ 1 GPU-h. Saves at 288 and
320 (weights and v), none read here.

## The read (fixed here)

W_in = 262–272 (as (s2′)). On E1 against T1:

- κ = mean ln(‖g‖_E1 / ‖g‖_T1) over W_in (as (s2′));
- Δc_g = mean c_g(E1) − mean c_g(T1) over W_in;
- β = ln(median B_simple(E1) / median B_simple(T1)) over W_in (medians: B_simple is a ratio of
  two noisy estimates and swings by orders of magnitude update to update).

**R_co**, in order: a check failed → descriptive; κ ≥ −0.269 ((s2′)'s τ) → **"no calm on the
re-run"**; Δc_g > +0.1 and β > 0 → **"c_g and B_simple go with ‖g‖"**; exactly one of them →
**"one goes with ‖g‖"** (named); else **"‖g‖ only"**.

On order 3 (s2), the same quantities over 262–272 read κ ≈ −0.74 (medians 1.1 against 2.3), c_g
+0.12 against −0.41, B_simple 5.9 against 3.2: R_co's first class. The lean is that order 1 reads
the same.

**Checks** (a failure makes R_co descriptive):
1. **The batches are C4's:** for every update 257–320, the wrapper's batch equals
   `c4_train.batch_of(rows, s − 1)` bit for bit.
2. **The re-runs are their recipes:** loss at 257 equals the original's to `c8pop_twin.LOSS0_TOL`;
   mean |loss − original| over 257–288 within 3 × that of BK2 against BK over the same span, for T1
   and E1; lr as each recipe at every update (1e-9 relative); logged ‖g‖ equals `step_once`'s
   pre-clip `grad_norm` (1e-5 relative).
3. **κ reproduces (s2′)'s B_K↑ value** (−0.471) within 0.01 (the early window's re-run pairs agree to
   ≤ 0.003).

**Beside (described):** Δc_g, β and Δf over 258–272 ((s2)'s W_E); the per-span medians of (s2)'s
table (258–261, 262–272, 273–288, 290–304, 305–320) for T1 and E1; the twin's c_g over 290–304
(does order 1's twin also alternate at the peak?).

**Seen before.** (s2)'s order-3 statistics (above); (s2′)'s ‖g‖ ratios for B_K↑ and B_K (κ −0.47).
Not seen: any c_g, f or B_simple on order 1.

**Lean:** "c_g and B_simple go with ‖g‖" ≈ 65 %, "one goes" ≈ 25 %, "‖g‖ only" ≈ 10 %.

**Exit and budget:** R_co read; 1 unit with the close-out; ≈ 1 GPU-h.

**Not established by design:** the late arm's c_g and B_simple off order 3; any order but 1 and 3;
that the signatures cause anything.

## Worth challenging

1. **A wrapper with monkeypatched globals** around `c8ps2.train`, as (s1′b), to keep (s2)'s file
   byte-identical; it also patches `c8pn2_train.order3` and `c8pm_train.check_hook` in-process (the
   hook refuses an identity permutation by design, so check 1 replaces it with a positive check).
2. **No late run.**
3. **β on medians**, not means; **Δc_g's 0.1** is (s2)'s placed threshold.
4. **The twin's re-run bar is BK2** (`c8_train`'s re-run of BK), a different module from BK's.
