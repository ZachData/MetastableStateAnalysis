# Track C — design: C8′ (k), the read without rule T's span cutoff

**Opened 2026-11-30** by Blocked 190 (a), the user's ("open C8′ (k) … U0 design with the statistic and
its two checks pushed before any computation"). ROADMAP §8 C8′ (k); carried by (j)'s close-out
(`status-C.md` "C8′ (j) on one page", Parked 1; `/challenge-pr` on #402, findings 2 and 3). Scan:
`lit-C8p.md` "Addendum: C8′ (k)". Rules, statistic, null, checks and labels: `c8pk_rules.py` (its
docstring is the full rule). I/O and the known answers: `c8pk.py`. Tests: `tests/test_trackC_c8pk.py`
(synthetic only). **All pushed before the statistic was computed on any record.** First pushed in
`440b936`; **revised after `/challenge-pr` on #403** (accept with changes, findings 1–4 taken, 5
answered on the PR), still before any computation.

## What it is for

(h) and (j) were decided by rule T, a presence rule with a 16-update span cutoff, by one prompt each:

| arm | step vs BKL's (absolute / ratio scale) | rule T on the grid matched by offset to BKL's |
|---|---|---|
| BKM ((h)) | 0.999 / ≈ 1.018 | "timing": 304 holds 4 of 7, run 280–304 spans 24 |
| BKX ((j)) | 0.982 / 1.001 | "none": 304 holds 3 of 7, run 280–288 spans 8 |
| BKL ((a)) | 1 / 1 | "none": never more than 3 of 7 |

So rule T cannot word "early" at BKL's size. (k) asks the same records a graded question: in the 80
updates after its overshoot, does an early arm leave more energy violations per prompt than BKL's leaves
in its 80? It decides how `PROJECT.md` §3.92's "early" is worded near BKL's size, and whether (l) runs.

## The statistic (D1)

- **Unit: the prompt** (V1, 7). Every arm reads the same 7, so the comparison is paired.
- **States: the six shared post-overshoot offsets** 24, 32, 48, 64, 80, 96 after each arm's branch
  (early arms 280–352; BKL 312–384). The overshoot is offsets 1–16; every arm is saved at these six.
- **S_a,τ(p)** = the number of transitions outside {T1, T2} that prompt p violates at τ, summed over
  the six states ("summed size"). Rule T's per-state matrix is this indicator summed over prompts, so
  S adds over states what rule T counts over prompts, with no majority bar and no span cutoff.
- **Per pair (A, B):** d(p) = S_A(p) − S_B(p).

## The null and the cell (D2)

- **Paired sign-flip, exact** (Fisher–Pitman on Σd). Two-sided p = share of the 2⁷ = 128 sign
  patterns with |Σ sᵢdᵢ| ≥ |Σd|. **α = 0.05.**
- **The joint null it needs** (#403, CodeRabbit; the first push said only "A and B exchangeable within
  each prompt", which is not enough): the seven d(p) are independent, each symmetric about 0, so the
  128 patterns are equally likely *jointly*. **Why it can hold here, and what that costs:** each arm
  is one trained run, so the test is conditional on the two arms' weights. The prompts are the random
  unit; the question is "over prompts, does arm A leave more violations than arm B", not "does recipe A
  leave more than recipe B". A shift shared by every prompt (a run-level effect) is, under this null, a
  real difference between the two arms and is meant to be detected. Whether a difference belongs to the
  recipe or to the run is the plumbing check's argument (below), not the test's. The 7 are V1's fixed
  prompts, not a random sample, so "independent over prompts" is the idealisation the p rests on.
- **The floor.** A prompt with d = 0 adds nothing under any sign, so p equals the test on the nonzero
  prompts, and its best case (all signs aligned) is p_min = 2 / 2ⁿ for n ≥ 1 nonzero; at n = 0 every
  pattern ties and p = p_min = 1. p_min ≤ 0.05 iff n ≥ 6.
- **Cell** (one pair, one τ): p ≤ α → "A higher" or "B higher" by the sign of Σd; else "not separated,
  resolvable" (p_min ≤ α: these |d| could have separated) or "not separated, unresolvable" (they
  could not). **This is an attainability check, not a power analysis** (#403, finding 3, correcting
  the first push's "the power check"): "resolvable" says only that 6 or 7 prompts moved; separating
  then needs all 6, or 6 of 7 with the dissenter small. So neither kind of "not separated" is read as a
  lack of effect.
- **Over the gated τ** (9.61e-5, 1e-4, 3e-4, from C4 U2's `gate.json`): one label at every τ → it; a
  mix of the two "not separated" kinds → "unresolvable" (the weaker); anything else → "mixed". τ 9.61e-5
  and 1e-4 gave identical counts on BKM and BKX before, so this may be two readings, not three.

## The two checks (fixed before the statistic, as ROADMAP §8 C8′ (k) asks)

| check | pair (A − B) | why it should read so | passes iff (over the gated τ) |
|---|---|---|---|
| **plumbing check** (the ROADMAP's "planted null") | B_K↑ − BKD | BKD repeats B_K↑'s recipe ((h): 1.64e-4 apart at 272; the same rule-T runs) | "not separated", either kind; marked "identical: plumbing only" if every d is 0 at every τ |
| **positive control** | B_K↑ − BKL | B_K↑ has a transient at every τ (C8 U3, P-SCH10), BKL none (C8′ U1) | "A higher" |

**Either fails → (k) is descriptive and words nothing** (R_k "descriptive: a control failed"), and (l)
is dropped. The positive control is the effect size to quote the read pairs against.

**What the first check can and cannot say** (#403, finding 2). (h) found BKD's rule-T runs equal to
B_K↑'s, so its per-prompt d is likely all or mostly 0, and the check then passes through "unresolvable":
it shows the arms are aligned by offset and the prompts matched, not that run-to-run noise is small
against the read pairs. That is argued instead: the null here is over prompts (which prompt carries
the difference), and (h) bounded re-run spread at 1.64e-4 of drift at 272, so the arms are near
deterministic given the recipe, and the prompt is the only unit with spread to test. A real
replicate-noise null would need a re-run with a different data order, which no arm has.

## The readings

| pair | role |
|---|---|
| BKM − BKL | read: early arm at BKL's absolute size |
| BKX − BKL | read: early arm at BKL's ratio-scale size |
| BKM − BKX | read: the two early arms, 1.8 % apart (#403, finding 1) |
| B_K − BKL; B_K↑, BKM, BKX − B_K | beside, never read (B_K has no overshoot: the no-overshoot level) |

**R_k** (tier 1), when both checks pass:

| BKM − BKL | BKX − BKL | R_k | §3.92's "early" becomes |
|---|---|---|---|
| A higher | A higher | "early above late at BKL's size, on both scales" | stated at BKL's size on both scales, as a graded difference, not one prompt |
| A higher | not separated, and BKM − BKX "A higher" | "early above late at BKL's absolute size only" | rule T's flip reproduced without the cliff: "early" holds at BKM's size, and BKM is separated from the 1.8 % smaller step |
| A higher | not separated, BKM − BKX not "A higher" | "BKM above late; BKX separated from neither" | stated for BKM's size only; whether a 1.8 % smaller step loses it is not shown (the first push's row claimed it with no BKM − BKX pair: #403, finding 1). **Hole** (CodeRabbit on #404, found after U1, not on its path): BKM − BKX "B higher" also lands here, where "separated from neither" is false; not edited (hashed), disclosed in `status-C.md` "C8′ (k) unit 1" |
| not separated | not separated | "not separated at BKL's size, on 7 prompts" | not established at BKL's size on this read; not "no effect"; (l) by R_l |
| B higher in either | | "late above early in at least one arm" | withdrawn at this size |
| anything else | | "mixed: no label" | unchanged, disclosed |

**R_l** (ROADMAP §8 C8′ (l); revised on #403, finding 3): R_k "not separated" → "(l) eligible", with
the reason, "ties" (either read pair unresolvable) or "dissenting prompts" (both resolvable). The
first push dropped (l) on "resolvable", which would have read too few prompts as no effect. Any other
R_k → "(l) dropped". Eligible is not run: (l) costs ≈ 1.2 GPU-h and stays the user's call. (l) adds
states, not prompts: it helps only if the tied or dissenting prompts violate somewhere on the finer
states. More prompts would need new records on the kept checkpoints (a forward pass per arm and state);
that is not in (k) or (l) and is Parked to the close-out.

**Beside, never read:** S per prompt, arm and τ; the same pairs over every shared offset 1–96 (the
overshoot window included, where the arms differ by construction); per prompt, how many of the six
states hold any outside violation.

## Before the statistic: inputs and known answers (`c8pk.py`)

1. Each arm's records match the fingerprint of the reading that described them: B_K↑
   `c8/2026-11-29-u3/reading_fw128.json`, BKM and BKD `c8p/2026-11-30-h/reading.json`, BKX
   `c8p/2026-11-30-j/reading.json`, BKL `c8p/2026-11-30-u1f/reading_late.json`. B_K
   (`c4pdf/2026-11-24-u3b/BK`) has no fingerprint on record; it is taken here (beside only).
2. **Known answer 1:** the per-prompt matrices summed over prompts equal `c4_close.per_transition`
   (rule T's input) on every arm, state and gated τ.
3. **Known answer 2:** BKX's per-state "top" on its 21 states equals (j)'s `reading.json` at every τ.

Any miss refuses before S is computed.

## Lean

From counts already described: BKX holds a majority at 4 of the 6 states at τ ≤ 1e-4, BKL never more
than 3 of 7 at any state. So "A higher" for both read pairs is the lean. The risk is the floor: with
small integer counts, two zero-d prompts make a pair unresolvable. The lean is not a reading.

**The positive control may fail** (#403, finding 4). It has to separate at every gated τ, so 6 of 7
prompts (or all 6 nonzero) must point B_K↑'s way at each. Rule T saw B_K↑'s transient in 4–5 of 7
prompts per state; S sums over six states, so a prompt outside the majority at some states can still
score above BKL, but a prompt with no outside violation on either arm gives d = 0. The control failing
is plausible, and then (k) is descriptive by the rule, with the reason named (a dissenting prompt or
ties).

## Exit condition and budget

**(k) closes when** both checks, R_k and R_l are each read or refused with the cause named. **Budget:
1 unit + close-out** (this U0 is the opening: writing and code). U1 runs `c8pk read`: CPU, minutes,
since it reads saved JSON records only (no forward pass). Tier 1, not registered (D4).

## Decisions (Claude's, each yours to overrule)

- **D1, the statistic.** (a) Summed size over the six post-overshoot offsets (**taken**: graded, one
  number per prompt that depends on no other prompt). (b) The count of the six states with any outside
  violation (beside: coarser, saturates at 6). (c) A per-prompt count on the arm's majority
  transitions (rejected: the majority depends on the other prompts, so the prompt stops being an
  exchangeable unit). (d) A threshold-free cluster integral over bars, TFCE-like (rejected: 6 states
  give no extent to integrate; the scan's nearest analogue).
- **D2, the null.** (a) Paired sign-flip, two-sided, α 0.05 (**taken**). (b) One-sided in the predicted
  direction (floor 1/128, more power; rejected because "late above early" must be readable). (c) An
  unpaired permutation of 14 values (rejected: ignores that each prompt is read in both arms).
- **D3, the states.** (a) Offsets 24–96 (**taken**: the six after the overshoot, the "6 shared states"
  of (j)'s close). (b) 1–96 (beside).
- **D4, registration.** (a) Tier 1 (**taken**: post hoc on counts already described). (b) A draft entry.

## Worth challenging (for the PR)

1. **The first check is plumbing.** If BKD's records equal B_K↑'s, d = 0 for every prompt and it
   passes by construction: it checks the arms' alignment, not run-to-run noise (renamed and argued
   on #403, finding 2). No other replicate pair exists on these offsets.
2. **Seven prompts.** p's floor is 1/64 two-sided; one prompt with the other sign or two with d = 0
   can decide a pair. "Unresolvable" names this, but it is still the binding limit, and more states
   ((l)) do not add prompts.
3. **Summed size is not coherence.** Rule T asks that the *same* transition be violated by a majority;
   S counts violations per prompt wherever they fall. An arm with scattered violations can score as
   high as one with a shared transient. Rejected D1 (c) would keep coherence at the cost of the unit.
4. **Two read pairs at α each, with no correction.** The "both scales" and "not separated" rows are
   intersections (conservative); "absolute only" is one separated of two (≈ 0.1 chance of one false
   separation under a joint null if the pairs were independent; they share BKL, so less clear).
5. **Across τ, a single disagreement gives "mixed".** Strict by design, as rule T's "every gated τ".
6. **The null is conditional on the arms' weights** (CodeRabbit on #403). One run per arm, so a
   separation says these two trained arms differ over prompts; reading it as the recipe rests on (h)'s
   1.64e-4 re-run spread, one replicate. A recipe-level test would need replicate runs per arm.
