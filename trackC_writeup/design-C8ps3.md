# Track C — design: C8′ (s1′a) the six MLPs, and (s2″) the Hessian's spectral density

**Opened 2026-12-07** on the user's "continue from state for five hours", after (s1) and (s2) closed
on #472 (same session, same PR). Claude's pick, the user's to overrule. Tier 1, description with
placed rules. Two small units carried at (s1)'s and (s2)'s close (ROADMAP §10 45). Code `c8ps3.py`
(rules in it, tested in `tests/test_trackC_c8ps3.py`). **This design is pushed before any output.**

## (s1′a) the six MLPs as their own partition

(s1) read "concentrated in MLP" by kind and "mixed" by block. Which MLPs? Partition **P_MLP**: groups
M0 … M5, `gpt_neox.layers.b.mlp.*` (the rest of the model held as each hybrid's base). Same arm,
twin, states, items, forward path, in/out construction, σ, ν, CIs and **R_loc** as (s1)
(`c8ps1.read_rules` unchanged). 12 hybrids × 4 states × 256 items (≈ 35 GPU-min).

Checks (a failure makes the read descriptive): the builder (M0 … M5 disjoint, covering every MLP
parameter once; in(all six) equals (s1)'s in(MLP) state dict exactly); (s1)'s known answer re-run
through this file (A at 288, 8 items, exact); S_A equal to (p)'s pinned S.

Beside: per-transition excess per hybrid; Σσ against (s1)'s σ_MLP 0.80 (additivity within the MLPs).

**Lean:** "mixed" ≈ 45 % (as by block: each late MLP writes its own transition on an upstream
stream), "jointly needed" ≈ 35 %, "concentrated" ≈ 10 %.

## (s2″) the Hessian's spectral density at the onsets (the user's saddle-vs-minimum question)

Stochastic Lanczos quadrature on U2's fixed batch (`c8_sharp.hvp_fn`, raw H, float32): one
Rademacher probe (seed 0), **m = 40 steps with full reorthogonalisation** (vectors kept on the CPU),
Ritz values θ_i and weights τ_i = (first component of the i-th eigenvector of T)². States: 256; T
272, 288, 304; E 272, 288; L 304 ((s2)'s saved weights). ≈ 2 GPU-min a state.

Per state: λ_top, λ_bottom; with δ = 0.01 λ_top, **N₋ = Σ τ_i [θ_i < −δ]**, N₊ = Σ τ_i [θ_i > δ],
and the **negative share ν₋ = N₋ / (N₋ + N₊)** (the non-flat mass that is negative).

**R_saddle** (fixed here), at 272 and at 288: ν₋(E) ≥ 2 ν₋(T) at both → **"the early arm's state is
more saddle-like"**; ν₋(E) ≤ ½ ν₋(T) at both → **"less saddle-like"**; else **"comparable"**. A
check failed → descriptive.

Checks: λ_top within 3 % of (s2)'s `power` λ at the same state (100.4, 22.1, 12.8, 11.5, 10.8, 10.6;
T 304 has none and is not checked); on a planted symmetric matrix of known spectrum (unit test) the
same code's ν₋ and λ's are recovered.

Beside: every state's Ritz values and weights; ν₋ of the twin from 256 to 304 (does the twin itself
move from saddle-like to minimum-like?); L's at 304 against T's.

**Lean:** R_saddle "comparable" ≈ 50 %, "less" ≈ 30 % (the early arm is flatter at 272), "more" ≈ 20 %.

**Not established by design:** one probe, 40 steps (the bulk near 0 is not resolved, so δ cuts it;
a density over the bulk is not read); one batch; one order.

**Exit and budget:** R_loc on P_MLP and R_saddle read; 1 unit for both, with the close-out.

## Worth challenging

1. δ = 1 % of λ_top as the "flat" line, placed; with one probe the weights below it are noise.
2. One probe: SLQ's weights have variance ∝ 1/probes; ν₋ may move by tens of percent with another.
3. P_MLP holds attention at the base's: the in(M_b) hybrids test one MLP on the twin's attention.

## Added after the read: no `tools.design_preflight` report (CodeRabbit on #472)

`CLAUDE.md` asks a design to cite its preflight report's sha256 before it freezes; this one does not,
and no planted null or planted effect was run through (s1′a)'s and (s2″)'s rule before it was fixed (as (p⁗)'s D6,
#470). The rule's labels are tier 1 descriptions; the checks (builder, known answer, reproduction)
are the only gates. Retrospective, not a calibration: what the rule can reject is not shown.
R_saddle's δ is the case #472 round 2's finding 1 met (`LESSONS.md` 6).

## (s2‴) added before its output: ν₋'s probe-to-probe spread at 272 (#472 review 2, finding 1)

Descriptive, no rule. Three more Rademacher probes (seeds 1, 2, 3; `c8ps3s.py slq --seeds 1 2 3 --jobs
T272 E272`, else as (s2″)) on T 272 and E 272, into `slq_probes.jsonl` beside `slq.jsonl`. Per probe:
ν₋ at δ = 1 % of λ_top (as (s2″)) and at an **absolute δ = 0.1** (the same cut for both states, ≈ 0.5 %
and 0.9 % of their λ_top); λ_bottom. Reported: the four probes' values side by side and whether E's ν₋
is below T's in all four at each δ. 6 × ≈ 4 min. Exit: the table in `status-C.md`; 0.25 unit.

## (s2⁗) added before its output: the same spread at 256, 288 and 304 (carried at (s2‴)'s close)

**Opened 2026-12-07** on the user's "continue on state for 5hrs" (STATE Blocked 226 (e), "more SLQ
probes"). Claude's pick, the user's to overrule. Tier 1, descriptive. **Pushed before any new probe.**

**Why.** At 272 the E/T comparison of ν₋ reverses between a cut of 0.05 and 0.1, stably over four
probes ((s2‴)); 288 and the late pair at 304 rest on one probe, and 256 (the shared start) too. The
question is whether the reversal is 272's alone, and whether the late arm's larger negative share at
304 (0.50 against 0.20 at one probe) holds across probes.

**Runs.** `c8ps3s.py slq --seeds 1 2 3 --jobs T256 T288 E288 T304 L304 --out <s2>/slq` (unchanged; it
appends to `slq_probes.jsonl` and skips what is there): 15 probes × ≈ 4 min.

**The read** (`c8ps2q.py`, tested in `tests/test_trackC_c8ps2q.py`; fixed here): from each stored
tridiagonal, ν₋ at three cuts, |θ| > 0.05, |θ| > 0.1 (absolute, the same for both states) and
|θ| > 1 % of λ_top ((s2″)'s); per pair (E272/T272, E288/T288, L304/T304) and cut, a sign count over
the four probes: **"arm below in all four"**, **"arm above in all four"** or **"mixed"**; per state
and cut the probe range of ν₋. The 272 pair is (s2‴)'s, re-read by the same code as a check (it
reproduces (s2‴)'s table to the second decimal, verified on the stored rows before this push;
`probes_reading.json` holds all three pairs). No rule label beyond the counts.

**Check.** All four probes of a state on the one batch (`batch_sha256`), no duplicate or missing probe
(the reader refuses); every λ_top across a state's probes within 3 % (as (s2″)'s check against
`power`).

**Seen before.** Every seed-0 value ((s2″)'s table) and the 272 probes. Not seen: seeds 1–3 at 256,
288, 304.

**Lean:** E288/T288 "below in all four" at 0.1 and 1 % (seed 0: 0.22 against 0.32) ≈ 60 %, and at
0.05 the reversal recurs ("above" or "mixed") ≈ 50 %; L304/T304 "above in all four" at every cut
≈ 55 %.

**Exit and budget:** the counts and the table in `status-C.md`; 0.5 unit; ≈ 1 GPU-h.

**Not established by design:** which cut the user's saddle question means; the bulk's mass
(N₋ + N₊ ≪ 1 at 40 steps) beyond four probes; one arm per timing, one order.

*(After the probes: the first `read` was refused by `write_record`, its `require=` naming the
string-valued "pairs", which `populated` does not count. Fixed by requiring "states" and "spread"
(the numbers the counts are made from); no computation changed. The runner's report had printed
each new probe's ν₋ at 1 % and at 0.1 before the fixed read ran; the read's counts are the code's,
pushed with the fix and a test that runs `main` end to end.)*

## (s2⁵) added before its output: a cut-free negative share on the stored tridiagonals (carried at (s2⁗)'s close)

**Opened 2026-12-07** on the user's "continue on state for 5hrs" (STATE Blocked 226 (e), (s2⁵) carried
at (s2⁗)'s close; (s1′c) was the recommendation, but BKM_3's re-run saved only its 256 state, so it
needs a re-run with saves first, ≈ 3 GPU-h in all, more than the session has left; *wrong, found
2026-12-08: the re-run saved every state 256–352, `design-C8ps1c.md`*). Claude's pick, the
user's to overrule. Tier 1, descriptive; CPU seconds. **Pushed before η₋ is computed on any state.**

**Why.** At four probes ν₋'s arm/twin sign turns on the cut at every state ((s2⁗)): a hard cut lets
one Ritz value near it decide. Weighting each Ritz value by its size removes the cut.

**The statistic** (`c8ps2r.py`, tested in `tests/test_trackC_c8ps2r.py`): per probe,
**η₋ = Σ_{θ<0} τ|θ| / Σ τ|θ|** over the 40 Ritz values θ and their weights τ (the probe's estimate of
the share of tr|H| that lies in negative directions). Per state the four probes' values, mean and
spread; per pair (E272/T272, E288/T288, L304/T304) `c8ps2q`'s sign count over the four probes.
Input: the same 28 stored probes as (s2⁗) (`slq.jsonl`, `slq_probes.jsonl`, hashed in the record).

**The read (fixed here, descriptive):** a pair whose count is "below" or "above in all four" reads that
way on η₋; "mixed" reads "not separated at four probes". No threshold on the size.

**Seen before.** Every ν₋ at three cuts and every λ_bottom, λ_top ((s2⁗)); η₋ on no state.

**Lean:** E272 and E288 "below in all four" ≈ 60 % (λ_bottom smaller raw and scaled); L304 "above in
all four" ≈ 50 % (its λ_bottom/λ_top is 1.15× the twin's).

**Exit and budget:** the counts in `status-C.md`; 0.25 unit; no GPU.

**Not established by design:** η₋ is dominated by the largest |θ| on each side, so it weighs the
extremes the Lanczos run resolves, not the bulk near 0; it is a share of tr|H|, not "saddle-likeness".

## (s2⁶) added before its output: resolve the bulk with a longer Lanczos run (carried at (s2⁵)'s close)

**Opened 2026-12-07** on the user's "continue on state for 5hrs" (STATE Blocked 226 (e), (s2⁶) carried
at (s2⁵)'s close; the user's own saddle question, 2026-12-07). Claude's pick, the user's to overrule.
Tier 1, descriptive. **Pushed before any long run.** Code `c8ps2s.py` (tests `tests/test_trackC_c8ps2s.py`).

**Why.** At m = 40 one to three Ritz values lump the whole bulk ((s2⁵)), so no statistic on those
tridiagonals reads the shape near 0.

**Runs.** m = **150** Lanczos steps, (s2″)'s probe (seed 0) and batch, at **T 272, E 272, T 288,
E 288** (the early pair, where the saddle question was asked); ≈ 15 GPU-min a state. **No
reorthogonalisation**: full reorthogonalisation at m = 150 would keep 150 × 70M float32 ≈ 42 GB in RAM
(the machine has 31 GB). The three-term recurrence's Gauss quadrature stays accurate in finite
precision (lost orthogonality adds "ghost" copies of converged extremes, which split their weight
without moving the density; Paige; Meurant and Strakoš 2006); on a planted 7-value spectrum the plain
run recovers every value to 2e-3 in float32 (the test). Placed: m, the states, σ.

**The read (fixed here, descriptive):** per state, the Ritz values θ and weights τ, smoothed by a
Gaussian of **σ = 0.01**; the smoothed negative share beyond |λ| > δ, **ν₋ˢ(δ) for δ = 0.01, 0.02, 0.05,
0.1**; η₋ ((s2⁵)'s); the number of Ritz values in [−0.1, 0.1] (against m = 40's); λ_bottom, λ_top. Per
pair (E272/T272, E288/T288) and statistic, the arm "below" or "above" the twin (one probe, no count).
**Bulk resolved** if each state has ≥ 10 Ritz values in [−0.1, 0.1]; if not, the shares are reported
as not resolved either.

**Checks** (a failure makes the read descriptive of the long runs alone): the first 10 α and 9 β equal
the stored m = 40 run's (`slq.jsonl`, same probe and batch) to 1e-3 relative (the recurrences are the
same until orthogonality is lost; float32 HVPs on GPU here against CPU-side arithmetic there);
λ_top within 3 % of the stored one.

**Seen before.** Every m = 40 quantity ((s2″)–(s2⁵)). Not seen: any m = 150 coefficient.

**Lean:** bulk resolved ≈ 60 %; given resolved, E below T in ν₋ˢ at every δ at 288 ≈ 55 %, at 272 ≈ 40 %
(m = 40's 272 reversal is the reason for the lower lean).

**Exit and budget:** the table in `status-C.md`; 0.5 unit; ≈ 1 GPU-h.

**Not established by design:** one probe per state; σ placed; the bulk's resolution at 150 steps on
70M directions is not guaranteed (hence the "resolved" gate); one arm, one order.

