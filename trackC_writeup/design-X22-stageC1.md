# X22 stage C at a natural dose (toy): the same question at α = 1, with a sign-keeping arm and a calibrated "same"

**Status: frozen 2026-12-31**, after `check` (step 0 only, below) and before any arm trained. Tier 1; nothing
registered. The user's pick (2026-12-31 05:14, "Design and run", `docs/state_log.md`), from `/challenge-pr` on #498
(`status-C.md` "X22 stage C (toy)" Parked (ii)). Scan: `lit-X22-stageC.md`; no new scan (a change of dose and two
arms on the same question). Code `x22_stagec1.py` over `x22_stagec.py`, unchanged; records
`data/trackC/x22/stagec1/`. CPU (the GPU trains the 160m `PiR` arm).

**Exit condition and budget: one unit.** The verdict below is read, or the unit closes on a refusal that says why.

## Why

Stage C at α = 8 read "against H-T" (`status-C.md`, 12-30). Its "not established" names a start of natural size and a
slowdown under T's resolution (≈ 12 %); the challenge asked for α = 1, a third arm that separates the edit's size from
its sign, and a planted small effect that says what "same" can see.

## Model, arms and what is reused

`x19t`'s `H8` toy, 1024 steps, as `design-X22-stageC.md`. α = **1**: the added part's Frobenius size equals the head's
own `‖O V‖`.

| arm | init | seeds | trained |
|---|---|---|---|
| `intact`, `null`, `halflr` | as stage C | 1–4, 5–8, 1–4 | **reused** from `data/trackC/x22/stagec/runs/` (checked, below) |
| `intact` seed 1 | as drawn | 1 | re-trained here: the known answer |
| `lr09` | as drawn, learning rate × 0.9 | 1–4 | here: the planted small effect |
| `sym` | `O V − c VᵀV` | 1–4 | here: treatment |
| `anti` | `O V + c VᵀJV` | 1–4 | here: control, the edit's size, no sign |
| `keep` | `(1 + α) O V` | 1–4 | here: control, the edit's size, the head's own sign |

**Reuse is checked, or refused** (`x22_stagec1.old_records`, `step0_checks`): `x22_stagec.py`'s fingerprint now
equals the records' `9b3c3b47b8d3`; `reading_gate.json`'s sha256 is the cited `a25d46ad443d…` and passed; each
reused record is of its arm with no dose; each one's step-0 held-out loss, recomputed now from the same init and
held-out batches, equals the recorded one (bar 1e-4); `stream.npy`'s digest equals `prep.json`'s, and every new record
carries it. A record of other code, dose or inputs is refused, never overwritten. Treatment arms do not train, and
`read` does not run, without all of that. The gate (`null` same/same, `halflr` more/less) is stage C's, passed; the
readouts, bars (T 32 steps, D 0.101, from the reused `intact`) and words are stage C's, unchanged.

Planted null fails if the reused `null` seeds 5–8 differ from `intact` by more than `intact`'s own spread on 3 of 4
pairs, on T or on D (stage C's rule; it read same/same on 12-30, so the bars are no narrower than seed-to-seed
variation). Added after the freeze, before any output, at the lint's request: it restates the reused gate.

**Known answer (refuses `read`):** the re-trained `intact` seed 1 has every held-out loss within 1e-4 of the reused
record's.

## The verdict

| verdict | when |
|---|---|
| confounded by the loss at step 0 | either pair below has step-0 held-out losses differing by more than 0.1 on ≥ 2 seeds |
| **against H-T** | `sym` against `anti` **and** `sym` against `keep`: T and D each **same** or **less** |
| **for H-T** | both pairs: T **more** and D **more** |
| split | otherwise |

**Treatment present (refuses):** `sym`'s step-0 fall share exceeds `intact`'s by ≥ 0.1 on every seed.

**What "same" can see:** `lr09` against `intact` on T. If it reads **more**, "same" excludes a slowdown of a 10 %
lower learning rate's size. If not, an "against H-T" is written "against H-T, T blind to lr × 0.9": no slowdown
beyond one evaluation interval, and the instrument does not see one of that size.

Beside, no word: `anti` against `keep`; D without the attractive-share invariant (stage C's post hoc, now stated
first); each arm's fall share at every core mark; E2 by layer at the start and end; T at 5.65; end loss.

**Lean (Claude's, before any training):** `lr09` T "same" 0.6 (its slowdown is probably under 32 steps on 3 of 4);
verdict "against H-T" 0.6, "split" 0.35, "for H-T" 0.05.

## Cannot say

Anything about Pythia (`status-C.md` Parked (i), X22-P). `keep` doubles every head's OV map, which changes the
function as much as the others' edits do in size, not in effect. At α = 1 `sym` already sets every head's attractive
share to 0 (below), so this dose is still a fully repulsive start by E2; a dose that only tilts the heads is below
this ladder's α, and is not run.

## Preflight and checks

`tools.design_preflight` omitted, argued as `design-X22-stageC.md`'s: fixed bars on per-run descriptive numbers over
four seeds, no resampling distribution; the planted null and effect are stage C's gate, reused, and `lr09` is a
second, smaller planted effect. Known answers: `tests/test_x22_stagec1.py` (the verdict's rule; `keep` adds α · O V)
and `tests/test_x22_stagec_smoke.py`.

Tried before the freeze: `check` only, step 0, no training (`check.json` sha256 `af5418842a2b`, re-made under the final code with the same numbers; the first, `405db9f3c840`,
was refused as stale by `train`, as it should be, after a beside readout was added to `read`). Reused step-0 losses
reproduced exactly (gap 0.0). Fall share at step 0: `intact` 0.002, 0.000, 0.000, 0.010; `sym` 0.205, 0.172, 0.180,
0.217 (present: +0.17 to +0.21); `anti` 0.000–0.002; `keep` 0.000 on all four. Every layer's median E2 at step 0: `sym` 0.00 everywhere; `anti` 0.41–0.67; `keep` equal to `intact` (0.38–0.60), as scaling does not change a
sign. Step-0 held-out loss 9.02–9.05 in every arm (no pair is confounded at step 0).
