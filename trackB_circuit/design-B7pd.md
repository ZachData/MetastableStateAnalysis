<!-- trackB_circuit/design-B7pd.md -->
# Track B — design: B7′ (d), does the newline sink flip M1's β on the code and LaTeX prompts?

Opened 2026-12-05 on Blocked 222 (a), taken on the user's "keep working" (theirs to overrule).
Row: `docs/ROADMAP.md` §7 B7′, carried item (d) (B7′'s close, `status-B.md` "B7′ on one page").
Scan: `trackB_circuit/lit-B.md` "B7′ (d)". Math: `tools/math_checks/b7pd_drop.py` (2 checks pass). Tier 1,
description. **Not frozen: closed at unit 0 after `/challenge-pr` on #464 ("Closed at unit 0" below); nothing was fitted with a key dropped.**
Everything below is fixed before any M1 β is fitted with a key dropped.

## What it asks

A2 unit 2 (`trackA_force/status-A.md` "A2 unit 2, the β refit at 143000") found M1's per-head β
negative at most mid layers on `hdbscan_code` and `latex_monograph` only (stored record: 136 and
181 of the 256 heads in layers 5–20 below −5; A2's status says "of 368", #464 nit), positive on the five prose prompts; that is the 2026-10-16 correction (B2a's
"sign bias" is those two prompts). B7′ found that from 8000 those two prompts' sink is a newline
(unit 2's `sinks`; at 143000 `L15H7` puts 0.93–1.00 of its condensed rows on it). **(d) asks
whether M1's negative β on those two prompts goes away when their sink keys are dropped**, as B7′
drops them, against dropping the same number of other keys. Done-when: the reading per prompt at
143000 after the gate passes.

## Objects, fixed here

| object | definition |
|---|---|
| input | step 143000 (A2's step); per v1 prompt, A1a's stored `activations.npz` and `attentions.npz` (`a1a.run_dir`), the LN1 rows as `a2_beta.rows_of`; the sink keys S_q = B7′ unit 2's `step143000.json` `sinks[q].keys[].key` (`hdbscan_code` 2 keys, `latex_monograph` 1; positions in the attention's coordinates) |
| fit | `a2_beta.m1_heads`' call per head (`b2a.fit`, M1 at full D, position 0 out), with a key set K dropped: K's attention set to 0 and each row renormalised over the remaining keys ≥ 1, and K masked out of the model's softmax (math check 1: the masked softmax is the full one renormalised, so the fit is M1 conditioned on not attending K) |
| heads | layers 5–20 (A2's "mid layers"), 16 heads each: 256 per prompt |
| statistic | per prompt, **neg(K)**: the number of the 256 heads with β < 0 after dropping K (a fit that does not converge is counted and left out) |
| random drops | per prompt, 20 sets R of \|S_q\| keys drawn uniformly from keys 1 … n − 1 not in S_q, seeds `seed_for("B7pd", q, r)` |

## The reading, fixed here

**Family:** the two prompts at 143000 (2 readings). Per prompt: **"the sink drop moves M1's sign"**
when neg(S_q) < min over the 20 random sets of neg(R) (strict); else "not shown". Under the null
that S_q is like any |S_q| keys, the rate is at most 1/21 (math check 2). **Beside:** neg(∅),
neg(S_q), the random sets' range; whether neg(S_q) falls to the prose prompts' range of neg(∅);
`L6H4`, `L15H7` and B2a's 14 heads' β before and after; the same on the five prose prompts with
their own S_q (and at 8000, 54000 if the stored arrays are there, no reading).

## The gate, fixed here (before any real S_q drop is fitted)

| arm | plant | pass |
|---|---|---|
| GR | no drop (K = ∅) | every head's β on all 7 prompts equals A2 unit 2's stored `m1_heads` (`data/trackA/a2_beta_2026-10-16/`) to 1e-6 |
| GN | on each prose prompt, 5 further random sets (seeds 20–24, \|S_q\| keys, \|S_q\| ≥ 1) each read as if it were S_q against the 20 | "moves" in ≤ 25/21 + 2√(25·(1/21)(20/21)) ≈ 3.3 of the 25, i.e. ≤ 3 |
| GE | on each prose prompt, a planted sink: mid-layer heads' rows i ≥ k get A′ = (1 − w)A + w·e_k, w = 0.5, k drawn from keys 8 … n/4 (seeded); then S = {k} | where the plant raises neg(∅) by ≥ 20 heads, "moves" on ≥ 80 % of those prompts; if the plant raises it on fewer than 3 prompts, GE is "no power to plant" and the reserve raises w to 0.8 once |

A failed GR or GN stops the unit; the reserve may revise once (the user hears of it).

## Exit condition and budget

- **Exit:** the two readings with neg counts and the random range, after GR, GN and GE pass; or a
  recorded refusal after the reserve.
- **Budget: 1 unit + reserve + close-out.** Unit 0: this design, the scan, the math check.
  Unit 1: `b7pd_newline.py`, the gate, the read (GPU, M1 fits: A2's 7 × 384 took 5 min; this is
  ~ (1 + 20 + 25 + plants) × 256 per prompt, est. under 1 h).

## Fences

- M1 at full D only (U = I); A1a's `fe_full` is not refitted (its sign was already positive).
- Dropping keys removes them as partners, not as queries; the newline's own row stays.
- A sink is dropped where its mass is; "moves" says the negative β is carried by those keys'
  attention, not why M1 reads a large sink as negative β (the scan: sinks act as key biases).
- One step, 7 prompts; 410m untied.

## Closed at unit 0 (2026-12-05, after `/challenge-pr` on #464)

The review (findings 1–2, 5) read A2's stored per-head M1 β and B7′'s sink lists, already-seen
records, not (d)'s output, and showed the family above is decided before any fit. Re-counted here
(`refit_step143000.json`, `step143000.json`; a sink head = mean attention on S_q over rows after it
≥ 0.25, R2's quarter):

| prompt | S_q | mid heads β < 0 | sink heads: β < 0 / < −5 | other heads: β < 0 / < −5 | position-0 mass (median head) |
|---|---|---|---|---|---|
| `hdbscan_code` | 3 (`plot`), 34 (`\n`) | 231 / 256 | 154 / 154, 110 | 77 / 102, 26 | 0.40 |
| `latex_monograph` | 10 (`\n`) | 231 / 256 | 156 / 170, 143 | 75 / 86, 38 | 0.35 |
| five prose prompts | 0–3 keys | 7–31 / 256 | 0–1 heads | 0–2 below −5 | 0.60–0.73 |

**So the newline cannot account for the two prompts' negative M1 β as a whole:** the heads that
barely attend it are negative too (25 % and 44 % below −5, against < 1 % of any prose prompt's), so
no drop of S_q brings neg(S_q) to the prose range, and the rank rule against uniform random keys
(which carry almost no mass) would read "moves" if one head changed. The null arm GN compared random
sets with random sets and could not fail (finding 1); the planted sink undid itself on dropping
(finding 4); `hdbscan_code`'s S_q is not only the newline (finding 5).

**Decision (Claude's, on the delegation; overrulable):** close (d) here with the table above as its
description. **Carried, unscheduled:** whether the sink heads' own β is carried by the sink, a
refit of the sink heads only against each head's top-mass non-S key dropped (mass-matched), with the
index asserted against the recorded mass (finding 6), a β < −5 threshold (finding 3) and the
row-weighting stated (finding 7). Beside, unread: these two prompts put less mass on position 0
(0.35–0.40 against 0.60–0.73), as if the newline takes position 0's role.
