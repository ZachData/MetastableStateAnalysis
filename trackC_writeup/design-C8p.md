# Track C — design: C8′ (a) + (b), the late-overshoot control and the collapse's depth

**Opened 2026-11-30** by Blocked 186 (a), the user's ("Blocked 186 → (a)"). ROADMAP §8 C8′ (a) and
(b); C8's close-out carried both (`status-C.md` "C8 on one page", Parked 5 and 6). Scan:
`lit-C8p.md`. Rules and constants: `c8p_rules.py` (its docstring is the full rule). Code: `c8p.py`.
Tests: `tests/test_trackC_c8p.py`. Both pushed before any C8′ output.

## What it is for

C8 left one lean and one post hoc pattern, each with a cheap test:

| item | the open question | what would move |
|---|---|---|
| (a) | On A0's trained 256, kept moments with a 16-update 1.51× overshoot gave a transient (P-SCH10). Is it the overshoot's **timing** (right after the branch), or only a higher rate with kept moments? B_K reaches B_P's total drift by 320 at 1e-3 with none, which leans to timing. | §3.90's "the first 16 updates' drift decides it" keeps or loses "first" |
| (b) | On U4's seven arms, KU's minimum (the unigram collapse's depth) splits transient arms (0.13–0.61) from controls (0.68–1.41). Post hoc. Does it hold on arms U4 never measured? | (v) "broken" outright, or broken in timing and held in depth |

## U1, (a): the late-overshoot control (GPU ≈ 1 h; tier 1)

- **BKL**: B_K's recipe (A0's 256, A0's rebuilt moments, 1e-3) with B_K↑'s factor `C_LATE` = 1.5054
  over updates 289–304 instead of 257–272, then 1e-3 to 384. Saves 256 + C4′'s offsets ≤ 128, as
  B_K and B_K↑. The factor is checked against U3's `place.json`.
- **Why 289–304:** it starts on a saved state (288) that B_K reaches with no transient, 32 updates
  after the branch, so B_K↑'s window (onset 280) is over. It ends early enough that a lag like B_K↑'s
  (onset 23 updates after the overshoot starts) lands at ≈ 312, inside rule T's sight (≤ 368).
- **Why the same c, not a re-placed one:** the test is "the same overshoot later". Its drift
  differs because the state differs, and that is reported beside (`inc_L` over B_K↑'s first-16
  increment), not matched.
- **H-late** (before rule T is read): BKL's 288 → 304 drift exceeds B_K's by more than BKL and B_K
  already differ at 288 (GPU non-determinism through 32 identical-recipe updates).
- **R_late** (rule T at each gated τ, then over them): a transient at every τ → "not early"; none
  at every τ → "early"; otherwise "mixed: no label". An onset ≤ 288 is a refusal (BKL is B_K's recipe
  there). Empty gate → refused.
- **Lean:** "early" (B_K's drift catches B_P's by 320 with no transient). So the control is likelier
  to confirm the lean than to surprise; it is still the only arm that separates the two readings.
- **Not registered** (D2): one arm and a lean already in hand.

### U1 as frozen (2026-11-30, after `/challenge-pr` on #394, before any BKL record)

`c8p_fine.py` `361c0360a257` (`7d520d7`) wraps `c8p` unchanged (its hash is in P-SCH11):

| change | why |
|---|---|
| BKL saves and rule T reads 256 + C4′'s offsets ≤ 128 **and** 288 + the same offsets ≤ 96 | finding 2: on 256 + offsets alone the overshoot is seen at +0, +16, +32, so a transient as short as B_K↑'s at 3e-4 (24 updates) would show only if it started at 312–320; now it is seen as B_K↑'s was, from +1 |
| every command uses the resolved root | finding 1: `hcheck` stored the resolved arm directory and `records` the symlinked one, so `read-late` refused every record |
| "early" with `inc_L / inc_up` < 0.6837 reads "early or too small: not told apart" | finding 5: 0.6837 is B_K's drift at 272 over B_K↑'s (U3 `place.json`), a share of the overshoot's drift that already gave none at the branch |

The first BKL run (256 + offsets only, `Mets_hdd_storage/c8p/u1/`) was stopped at ≈ 340, before
any `hcheck` or record. It is not read. The fine run writes to `c8p/u1f/` and
`data/trackC/c8p/2026-11-30-u1f/`.

## U2, (b): the collapse's depth (GPU ≈ 10–20 min; registered or declined by you first)

- **Arms** (none measured by `c8_stats`): F′ and A0′ (C4′ (c)'s replicate pair on order π, ≤ 1000),
  F¹′ (F¹'s second replicate, ≤ 128), F_w (≤ 128), BKO (A0's 256 at A0's rate with kept moments,
  to 384), B_K↑ (to 384) and B_O to 1000 (B_O's 257–512 were in U4; 528–1000 are new).
- **Measure:** `c8_stats.measure_state` unchanged, on U4's `tables.npz` (sha checked) and U4's eval
  rows. KU_min over the arm's states (branches over states > 256).
- **Labels** from the readings on file (U1's `reference.json` for F′; C4′ (d)+(f) U3b's
  `rep2/reference.json` for F¹′ and `reading_k.json` for BKO; U3's `reading_fw128.json` for F_w,
  B_K↑ and B_O). A0′ has no rule-T reading on file, so `read-depth` computes it on its records cut at
  1000, as U1 did for F′. "transient" at every gated τ, "none" at none, left out otherwise.
- **Rule:** θ = 0.64844, the midpoint of U4's gap (F⅒ 0.6122, A0 0.6846). R_depth "holds" if every
  labelled arm is on its side, "does not hold" if any is not, "refused" under 5 labelled arms.
- **Order in code:** `measure` refuses until `c8p_entries.json` "depth" is committed as a registered
  id (with the registry committed) or as "declined".
- **Lean, and why it may fail:** A0′ replicates A0, whose 0.6846 is 0.036 above θ; a replicate on
  another order could fall either side. F⅒ (0.6122) shows a transient arm can sit near θ too.

### U2's draft entry (yours to register or decline before `measure` runs)

- **Statement:** On pythia-70m, for the seven arms F′, A0′, F¹′, F_w, BKO, B_K↑ and B_O-to-1000
  (`c8p_rules.DEPTH_ARMS`, states `c8p.depth_states`), each arm with a transient by rule T at every
  gated τ (9.61e-5, 1e-4, 3e-4) has KU_min < 0.64844, and each arm with none at every gated τ has
  KU_min ≥ 0.64844, where KU is the mean KL from the model's next-token distribution to C4's unigram
  table over C4's first 8 held-out rows (`c8_stats.measure_state`) and θ is U4's gap midpoint.
  That is, a deep enough unigram collapse goes with a transient (R_depth "holds").
- **H0:** some labelled arm is on the wrong side of θ.
- **Falsifier:** R_depth "does not hold". "refused" (fewer than 5 labelled arms, or a state not
  populated) scores nothing.
- **Lean and its source:** post hoc on U4's seven arms only (finding 2 on #391); weak.
- **Not in the entry:** er_mid's minimum (beside: it is in C4's records on several of these arms,
  so partly seen), KB.

## Exit condition and budget

**C8′ (a)+(b) closes when** R_late is read or refused with the cause named, and R_depth is read
or refused (or its entry declined and it is read at tier 1). **Or at the budget.** **Budget: 2 units
+ close-out.** GPU ≈ 1.3 h. **Disk:** BKL ≈ 4 GB to `Mets_hdd_storage/c8p/u1/` (the folder holds
114 GB, under its 250 GB cap); records and readings to `data/trackC/c8p/`.

## Carried in

| item | from | here |
|---|---|---|
| the holes disclosed on #392 and #393 (`r_iv` on an empty gate, the records cache's trial identity, an orphaned checkpoint on resume, C4's row constants restated, `read` not checking the records' source, `hcheck` not naming its root, the registration gate not requiring a committed registry) | C8's Parked 15; CodeRabbit on #393 | each closed in `c8p.py` / `c8p_rules.py` (module docstring); the frozen U3 files are not edited |
| the two `c2_seeds` refusals | Blocked 181 (ii) (a) | **not triggered**: no tolerance arm is derived |
| C9's standing note (max over heads) | Blocked 180 (e) | not triggered |

## Decisions (taken by Claude on the user's "Blocked 186 → (a) … solve the next 4 problems"; yours to overrule)

- **D1, the late arm's shape.** (a) The same c over 289–304 (**taken**: "the same overshoot later";
  one arm). (b) c flat from 257 to 384 (tests "a higher rate" without timing, but mixes in more total
  drift). (c) Both (+1 h).
- **D2, registration of (a).** (a) Tier 1 (**taken**: one arm, a lean already in hand). (b) A draft
  entry for you.
- **D3, the depth rule's θ.** (a) U4's gap midpoint (**taken**: fixed before output, no free
  parameter). (b) A0's own minimum (puts A0′ at the edge by construction).
- **D4, U2's entry. Yours:** register (give the id) or decline. `measure` refuses until then.

## Worth challenging (for the PR)

1. **One late position (289–304) stands for "late".** A null result says "not 32 updates later",
   not "not at all later". A second position (e.g. 321–336) doubles the cost.
2. **The same c gives a different drift later.** If BKL's 16-update increment is much smaller than
   B_K↑'s first-16, "none" could mean "too small", not "too late". `inc_L / inc_up` is beside; it is
   not a gate, because matching it would need a new placement and a different factor.
3. **H-late's noise floor** is BKL against B_K at 288, one pair, not a spread.
4. **θ is a midpoint of a 0.07-wide gap from 7 arms.** Arms near it (A0′, any F⅒-like arm) decide
   the reading.
5. **The depth arms' labels come from five different readings**, all rule T at the same gated τ but
   produced by different units' readers; A0′'s is computed here for the first time.
6. **F′ and A0′ trained on order π**, while the unigram table is from C4's order (its first 64
   iterations). The unigram of 65 k rows is close to the corpus's, but not the rows these arms saw.
