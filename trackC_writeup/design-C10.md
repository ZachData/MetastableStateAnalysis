# Track C — design: C10 U1, the heads' operator turn across models, seeds and schedules

**Opened 2026-12-10** (05:40). The statistic, the cells' list and the leans are the user's freeze of
ROADMAP §8 C10 (Blocked 230, "freeze as written", 2026-12-10 05:15). This file fixes what that text left
to the code: the grids, the tie rule, when a date is readable, and L3's comparison. **Pushed with the
reader and its tests before any C10 output.** Tier 1, descriptive, weights only (no forward pass), CPU.
Scan: `lit-C10.md`. **Budget: 1 unit + close-out. Exit: the table below read on every cell, or a
known answer refuses.**

## The question

On 410m seed 0 the median head's attractive share of its OV operator falls from 0.48 (128) to 0.09
(512) and 0 (1000–2000; 62 % of heads exactly repulsive at 1000, `PROJECT.md` §3.12 A). On 70m's
harness arm A0 it only dips (0.514 → 0.40, C9 U2b). Is the turn (i) a size effect, (ii) dated by the
schedule as the token-level break is, (iii) a recipe property shared by seeds?

## The statistic (frozen, Blocked 230)

Per head h and checkpoint s: **E2_h(s)**, the attractive energy fraction of the head's d_head × d_head
OV core, Σ|λ|² over Re λ > 0 divided by Σ|λ|² (`c9_u2.attractive_fraction` on `c9_u2.head_cores`,
the producer of C9 U2a, unchanged). Over all heads of all layers:

- **m(s)** the median of E2_h(s); **z(s)** the share of heads with E2_h(s) = 0 exactly (no eigenvalue
  with Re λ > 0).
- **d = 0.5 − min_s m(s)**, the turn's depth; **s\*** the step of the minimum, **the first such step on
  a tie** (410m's m reads 0 at more than one step).
- Beside: z(s\*), max_s z(s), m(0), and m on the run's whole grid.

**Readable date (fixed here).** s\* is read as a date only if the head-bootstrap 95 % interval of m(s\*)
lies wholly below that of m(0) (5000 draws over heads, `np.random.default_rng([20261210, run index])`).
Otherwise s\* is "no dip". No placed constant: the run's own init is the reference.

## The cells (fixed here; 37 runs, every grid as stored)

| family | runs | grid | where |
|---|---|---|---|
| 70m released | `pythia-70m` (seed 0), `-seed1` … `-seed9` | the 18 PolyPythias steps 0, 2, 4, …, 512, 1000, 2000, 4000, 8000, 16000, 32000, 54000, 143000 | `HDD_1TB/mets_data/hf` |
| 70m long ramp | `pythia-70m-warmup01` | the same 18 | same |
| 70m harness (C4) | A0, F, A0′, F′ | C4's 29 states 0–4000 | `HDD_1TB/mets_data/c4`, `c4pc` |
| 70m flat, part peak (C4′ (d)) | F½ (`Fh`), F⅒ (`Ft`) | their 77 steps 0–1000 | `HDD_1TB/mets_data/c4pdf` |
| 160m released | `pythia-160m`, `-seed1` … `-seed9` | the 18 | `HDD_1TB/…/hf`, `Mets_hdd_storage/hf` |
| 410m released | `pythia-410m`, `-seed1` … `-seed9` | the 18 | `Mets/data/hf` (seed 0), `HDD_1TB/…/hf` |

Seed 0's extra released steps (1, 7000, …) are not read, so every released run has the same grid.
The harness arms stop at 4000 and F½, F⅒ at 1000: their minimum is over their own window.

## The leans (frozen, Blocked 230; how each is read, fixed here)

| lean | text | reads "holds" when |
|---|---|---|
| L1 | d < 0.3 on every 70m run | d < 0.3 on all 17 70m runs (seeds 0–9, warmup01, A0, F, A0′, F′, F½, F⅒); else the runs over it are named |
| L2 | d > 0.4 on all ten 410m seeds | d > 0.4 on all ten |
| L3 | on 70m the minimum's date moves with the schedule as the break's does | (i) warmup01's s\* is later than every 70m seed's s\* (the break: 2000 against 1000, C6, C4′ U1) and (ii) F's s\* is earlier than A0's, and F′'s than A0′'s (the break: earlier with no ramp, C4, C4′ (c)). "Unread" if any of these dates is not readable; else "fails", naming (i) or (ii) |

160m is description: no lean was frozen on it.

## Known answers (each refuses)

1. **The producer.** On A0, A0′ (every step) and 410m seed 0 (its 18 steps), every head's E2 equals C9
   U2a's stored `e2` (`data/trackC/c9/2026-11-26-u2a/weights`) to 1e-12. Seed 0's 70m loader (a
   snapshot directory) is the harness loader's (`c4_read.load_local`), so one path reads every run.
2. **The reader on planted series, on every real grid:** E2 drawn at 0.5 ± 0.1 per head at every step
   reads d ≈ 0 and "no dip"; the same with every head moved to 0.1 at one planted step reads d ≈ 0.4,
   s\* that step, readable, at each grid step past 0; two equal minima read the first.
3. **410m seed 0's quoted series:** m(128) 0.48, m(256) 0.39, m(512) 0.09, m(1000) = 0 and z(1000)
   0.62, to the two digits quoted (ROADMAP §8 C10, `PROJECT.md` §3.12 A).
   **Amended after its first run (2026-12-10 06:10, before any read):** it refused at m(256) 0.3846 against
   "0.39". The ROADMAP's two digits are a double rounding, 0.3846 → `PROJECT.md` §3.12 A's 0.385 → 0.39;
   rounded once, 0.3846 is 0.38 (CodeRabbit on #478). Known answers 1 and 2 had passed (the producer equal to C9's per-head records, max
   difference 0.0). The check now compares with §3.12 A's three-decimal row (0.481, 0.385, 0.094,
   0.000) within 0.0005; z(1000) as before. The E2 records keep the code they were written under
   (the change touches `known` and the read's provenance only); `read.json` names both codes.

## Not established by design

Descriptive: no null distribution for d, no test across families. One statistic of each head's
residual-space core, energy-weighted; the token-space OV circuit (Elhage et al.'s count) is not read.
Grids differ by family (29 and 77 states against 18), so dates compare within a family only; L3's (ii)
pairs share a grid. The harness arms stop at 4000, so a minimum after 4000 is not seen there. What the
turn does for induction, and patching OV between arms, are C10's later units, not this one.

## Worth challenging

1. **The readable-date rule.** It is mine, not frozen text: a run whose median never leaves its init's
   band gets no date, so L3 can read "unread" rather than a date picked from noise.
2. **The 18-step common grid for released runs**, dropping seed 0's extra steps, so a minimum is not
   found on seed 0 only because it was sampled more often.
3. **L3 as signs of order**, not sizes: the break's dates are on coarse grids, so only "later" and
   "earlier" are claimed for it.

## U2: the late reversal and the flat arms (Blocked 231 (a), (d); description)

**Opened 2026-12-10 12:30** on the user's "continue from state", taking 231's recommendation ((a) and
(d) first; (c), the OV-patching design, after). Recorded as "(a), (d) taken, the user to confirm"; (b)
and (c) stay in Blocked 231. **Written before any U2 number was computed.** Tier 1, description, no
lean, nothing registered. Input: U1's stored E2 records only (`data/trackC/c10/2026-12-10-u1/e2/`, code
`893b86238b7f`, read-only); no forward pass. Reader `trackC_writeup/c10_u2.py`. **Budget: 1 unit**
(this, with its writing). **Exit:** both tables below filled on every named run, or a known answer
refuses. Bootstrap: 5000 draws over heads, `np.random.default_rng([20261210, 2, part, run index])`.

**(a) The late reversal** (U1 Parked (i)). Runs: the 31 released runs (70m × 10, warmup01, 160m × 10,
410m × 10) on the 18-step grid. Per run, with s\* as in U1:

| quantity | definition |
|---|---|
| r | the first grid step after s\* with m(s) > 0.5; "no reversal" if none |
| m_end, its interval | m(143000) and its head-bootstrap 95 % interval; **"above ½"** iff the interval lies wholly above 0.5 |
| share_end | the share of heads with E2 > 0.5 at 143000 |
| turned back | among heads with E2(s\*) < 0.5, the share with E2(143000) > 0.5 |
| from the dip | among heads with E2(143000) > 0.5, the share with E2(s\*) < 0.5 |
| per layer (beside) | each layer's median E2 at s\* and at 143000 |

The reading per family: how many runs read "above ½", and r's range. No null is claimed for
"turned back" (a head's E2 at two steps 142k updates apart has no exchangeable reference here).

**(d) No turn without a ramp.** Pairs that share init and data order (C4, C4′ (c), C4′ (d)): (F, A0)
and (F′, A0′) on C4's 29 steps; (F½, A0) and (F⅒, A0) on the steps the D grid shares with C4's
(≤ 1000). Per pair and shared step s, Δ_h(s) = E2_flat,h(s) − E2_ramp,h(s) on the same head, and the
median of Δ with its **paired** head-bootstrap 95 % interval (heads resampled once for both arms).
A step **separates** iff that interval excludes 0. Per pair: the separated steps and their sign; the first
step where Δ separates above 0 ("flat more attractive"); each arm's max m and its step.
**Known answers (each refuses):** (K1) at step 0, Δ_h = 0 on every head of every pair (shared init);
(K2) on A0 against itself + 0.1 at one planted step, only that step separates, above 0; against
itself, no step separates.

**Not established by design:** why 70m and 160m reverse (no forward pass, no loss read); whether the
flat arms' rise is the schedule's (one init, one order per pair, two pairs on the full window).
(d) is paired by construction, so it is not U1's unpaired readability rule (L3 stays "unread"; 231 (b)
is the user's).
