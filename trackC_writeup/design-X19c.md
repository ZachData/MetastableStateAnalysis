# X19c — undo the turn by replacement, not deletion (design, FROZEN 2026-12-20 16:20)

**Closed 2026-12-21: refused at the gate** (the planted half K′ + ½D, ρ_NLL 0.786, reads "not replaced" because the
random-span nulls, sharing ≈ 39 % of the span, return 0.84–0.86; as computed without the gate, "replaced" at 0.915; the attractive sign −0.23; at k = 10 the span beats every null): `status-C.md` "X19c on one
page". The code placed what this design left open (calibration set, PC centring, null seeds) in
`trackC_writeup/x19c.py`'s docstring before any output.

**Frozen by the user 2026-12-20 ≈ 16:15 (Blocked 254), as recommended: D1 (a), D2 (c), D3 (a), D4 (a), D5 (c), D6 as
written** (`docs/state_log.md` "Decided 2026-12-20 16:15"). No run, no output, no code at the freeze.

**Drafted 2026-12-20** on the user's 05:07 spare-time pick "Draft X19c design" (`docs/state_log.md` "Decided 2026-12-20
05:07"). Tier 1,
unregistered. Proposed budget: 1 unit + close-out (≈ 1–2 GPU-h on the 3080). Exit: the reading at the scored cell(s), or a
known answer or the gate refuses.

## The question

C10 U3 flipped every head's repulsive eigenvalues to attractive (arm t) at step 1000 of `pythia-410m` seed 0. It broke the
model: v1's NLL rose from 4.38 to **8.54 nats** (40 size-matched controls 4.46–4.52), and copying (S2's G) fell from 8.21
to −0.39. U4 found that flipping single layers 7–12 cuts G by 2.5–6.1 % beyond size-matched edits at almost no NLL cost.
X19a‴ and X19a⁗ read what the turned heads write: against the layer input's principal span, almost uniformly over PCs
1–10, fading smoothly to about 0.6 of that depth by PCs 41–50.

**If the turn's job is "write against the data's span", then removing the turn and writing a hand-built span projection
of the same strength in its place should give back most of what the flip took away.** The share that comes back is how
much of the turn that description explains. What does not come back is what the description misses (the user's "undo it
completely to prove nothing else is going on"; `EXTENDED_STATE.md` X19c).

## The arms (per edited head, in U3's core coordinates)

Notation: K is the head's core (`s2.head_frame`: K = Bq Cqᵀ in Q's 2k coordinates); K′ is U3's flip (`c10_u3.arm_t_eig`);
D = K − K′ is what the flip removes; U is an orthonormal basis of the replacement span, expressed in the same coordinates
(Qᵀ U, re-orthonormalised); P = (QᵀU)(QᵀU)ᵀ.

| arm | the head's core | what it is |
|---|---|---|
| base | K | the model |
| t | K′ | U3's flip (the damage) |
| r | K′ − c·P | **the replacement**: the flip plus a repulsive projection on the span |
| r⁺ | K′ + c·P | sign control: the same projection, attractive |
| n_j (j = 1..20) | K′ − c·P_j | null: P_j projects onto a random span of the same rank, drawn in Q's coordinates, with the same c |
| d | K′ + D = K | known answer: must equal base within U3's tolerance (1e-4 relative) |

**Recovery** (on each readout X: v1's NLL, and G): ρ_X = (X_t − X_arm) / (X_t − X_base). ρ = 1 is full return, 0 is none,
and < 0 is further damage.

## Decisions (the user's; recommendations marked)

- **D1 the span U.** (a) **the top-k principal directions of the layer's value input (the LN output that K acts on),
  computed once on a calibration set disjoint from v1's prompts** (static, causal: the hook stays U3's). (b) Each prompt's
  own top-k directions, computed inside the forward pass (closest to what X19a‴/⁗ measured, but acausal: a span built from
  later tokens leaks them into earlier positions' writes, so a fall in NLL could be leakage; it also needs a new hook).
  **Recommend (a).**
- **D2 rank k.** (a) **k = 50** (X19a⁗: "reaches 50"); (b) k = 10 (X19a‴); (c) both, with 50 scored and 10 beside.
  **Recommend (c).**
- **D3 weighting inside the span.** (a) **uniform** (P a plain projection; X19a‴'s "uniform span"); (b) X19a⁗'s measured
  fade (weights 1, 0.9, 0.79, 0.67, 0.60 over the bands of ten PCs; fitted post hoc on 410m seed 0's own heads, so
  beside only). **Recommend (a) scored, (b) beside.**
- **D4 the strength c, per head.** (a) **energy-matched**: c is set so that E‖cPx‖² = E‖Dx‖² over the calibration
  tokens' value inputs x (matched size, no fit to D's direction). (b) least squares: c = argmin E‖(D + cP)x‖² (the best
  single scalar per head; it reads D's alignment with the span, but it is 384 fitted numbers). **Recommend (a) scored,
  (b) beside.**
- **D5 where.** (a) **all heads at step 1000** (U3's arm; the NLL gap of 4.16 nats is large enough to read a share);
  (b) U4's layers 7–12 at 1000, one layer at a time, scored on G (their NLL rise is below 0.005 nats, so ρ_NLL is noise
  there); (c) both, (a) scored first. 4000 beside, in both. **Recommend (c)** (≈ 1.5 GPU-h).
- **D6 the reading** (for (a); for (b) per layer, on G). Placed bars: **"replaced"** if ρ_NLL ≥ 0.8 and r's NLL is below
  all 20 nulls; **"partly replaced"** if 0.2 ≤ ρ_NLL < 0.8 and below all 20 nulls; **"not replaced"** otherwise. r⁺ is
  read beside: if r⁺ also recovers, the span's direction matters more than its sign. **Recommend these bars**; the
  alternative is to report ρ with the nulls' range and no label.

## Known answers and calibration (each refuses)

1. U3's known answers (i)–(v) at the step (the hook at the base core reproduces the model; read-back of K′).
2. Arm d reproduces base within 1e-4 relative on the logits (the wiring of an additive edit).
3. P is a projection: ‖P² − P‖ ≤ 1e-6 and its trace equals the restricted rank, on every head.
4. **Gate** (before arm r is read): a planted effect, r_pl = K′ + D (ρ = 1 by construction) and r_½ = K′ + ½D (an
   intermediate ρ), must read "replaced" and not "not replaced"; a planted null, one n_j in r's place, must read "not
   replaced" against the other 19 on 19 of 20 draws.

## Lean (placed, before any output)

"Partly replaced" 50 %, "not replaced" 35 %, "replaced" 15 %. Why: the write's cosine against each top PC is about
−0.14, against −0.08 for a random direction (X19a‴, X19a⁗), so a pure projection carries some of D but not all of it; and U3's flip also turns the complex
pairs (|Im λ| is kept but the real parts are flipped), which a symmetric P cannot write.

## Not established by design

One seed, one model, one step scored. The replacement is restricted to each head's own read/write coordinates (Q), as D
is. A "replaced" reading says a span projection is *sufficient* at matched strength on v1's prompts; it does not say
that the trained heads compute it that way. The calibration set's span is not v1's own span.

**Preflight** (`design_preflight`, argued; no report): it compares against a positive control (arm d and the planted
K′ + ½D) and a planted null (the random-span draws). The cells and the statistic (ρ_NLL at 1000 on all heads) are named
before any output. The rung (410m seed 0) is exploratory.
