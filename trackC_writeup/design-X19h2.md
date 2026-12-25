# X19h″ — the OV-sign edit at IOI's floor itself, against size-matched nulls (design)

**Opened 2026-12-20 05:07** on the user's in-session pick "X19h″ (Recommended)" (`docs/state_log.md` "Decided
2026-12-20 05:07"). **Frozen on that opening, the user to confirm, before any output** (this file's first commit).
Tier 1, unregistered; `pythia-410m` seed 0. Scan: none new (X19h's: Dahiya and Blondin, arXiv 2610.04119). Budget:
**1 unit + close-out (≈ 20 GPU-min; no re-runs)**; exit: the four readings, or a gate refusal.

## The question

X19h put 410m's below-chance IOI floor (accuracy 0.42 at 1000) inside the OV turn's plateau; X19h′ flipped the
copying heads fully attractive at **recovery** (3000–5000) and read "inside" both nulls, and its scope note says the
floor itself (1000, 2000) was not tested. **At the floor, does undoing the turn on the copying heads (or the floor-
selected heads) move IOI beyond what an edit of the same size does, on those heads or on other heads of their
layers?** And does an edit half the flip's size (the repulsion removed, not reversed) do so? Could change whether H4
("the turn makes the floor") stays a co-location of dates.

## Cells (fixed now)

Steps **1000 and 2000**, both read. Sets: **paper** (the 17 copying heads, `x19h.COPYING`) and **floor** (X19h′'s 17
heads selected at 2000 on the selection set, from its `select.json`, sha256 `cb227513c4de…`, unchanged). Edits:

- **t**, the flip (X19h′'s): every Re λ < 0 of the head's OV (in S2's frame) becomes −Re λ, Im λ kept
  (`c10_u3.arm_t_eig`).
- **z**, the half flip: K + ½ (K′ − K). Since K′ − K = U Q (Λ′ − Λ) Q⁻¹ Uᵀ, this sets every Re λ < 0 **to 0**, Im λ
  and every other eigenvalue kept: the repulsion removed, not reversed, at half the flip's edit.

Eight cells (2 steps × 2 sets × 2 edits). **Already seen:** X19h′'s beside read t at 2000 (paper +0.043, floor +0.038
against N1 and an N2 that was not size-matched); the 1000 cells, every z cell and every size-matched null here are
unseen.

## Nulls (fixed now; 40 draws each, per cell)

- **N1, same heads, random edit of the same size**: for t, U3's doubly matched control (`kind="ctl"`, seeds
  `seed_for("c10u3-ctl", step, draw, l, h)`, draws 0–39); for z, `s2.control_core` against K_z with seeds
  `seed_for("x19h2-ctl-z", step, draw, l, h)`. Each control's edit and resulting norm equal the arm's per head
  (U3's known answer (iv), 1e-6).
- **N2, the same edit on other heads, size-matched** (#489 round 3 finding 1, made primary here): per draw, one head of
  each member's layer outside the set (`x19hp.rnd_draws` with n = 40; draws 0–19 are X19h′'s), each drawn head's flip
  scaled by one factor α = edit_sum(set's edit) / edit_sum(draw's full flip) (`x19hp_n2s.scaled_cores`), so the
  draw's summed relative edit equals the set's edit's. α may exceed 1 (the draw's heads less repulsive than the set's);
  the α's are recorded.

## The statistic and the rule (fixed now)

Per config, on X19h's 400 read prompts (seed 19124, `15dc9e8d575e`): ld = logit(IO) − logit(S) at END; **Δ = mean
ld(config) − mean ld(hooked base)**. Per cell: **"raises"** if Δ_edit is above all 80 null Δs (N1 and N2), **"lowers"**
if below all 80, else **"inside"** (each side's false-positive rate ≤ 1/41 from either null alone). Per (set, edit),
over 1000 and 2000: "raises" / "lowers" / "inside" if both cells read it, else **"partial"** (named by its step).
**The headline, over the four readings:** "reaches IOI" if any reading is "raises" or "lowers" (named); "single cells"
if none does but some cell moves; **"not shown"** if all eight cells are inside. "inside" is "not separated from the
nulls", never "no effect" (power is not measured; below). Family: four readings, two sides; with the steps dependent
the false-reading rate is bounded only by ≤ 8/41 in all (≈ 0.005 if the steps were independent).

**Beside, no label moves:** accuracy and log p(IO) per config; Δ_edit's rank in N1 and N2 separately; the α's; the
ABBA/BABA split of Δ_edit; the edits' summed size; t and z against each other (is the half flip half the flip's Δ?).

## Gate and known answers (before the read; any failure refuses the step)

1. **Wiring:** the hooked base reproduces the unhooked ld, max |Δ| ≤ 1e-3, mean within 1e-4 relative (X19h′'s).
2. **X19h's record:** unhooked ld equals X19h's `ioi/step{1000,2000}.json` within 1e-3.
3. **Arms:** U3's (iii) on every used head (E2 1 after t, |Im λ| kept, T′ real); **z**: on every z-edited head the
   eigenvalues of Uᵀ K_z U have min Re λ ≥ −1e-6 ‖T‖ and |Im λ| kept within 1e-8 ‖K‖; (iv) on every control; (v)
   the hook's read-back of 20 heads' K′ within 1e-6 ‖K‖.
4. **X19h′ reproduced:** at 2000, Δ_t for both sets equals X19h′'s `step2000.json` within 1e-4 (the same pass).

## No `tools.design_preflight` report (argued before the freeze)

As X19h′: the rule is a rank against exchangeable draws, whose null rate is fixed by construction, so there is no null
band to calibrate; a planted dose would need an edit whose IOI effect is known, and none is. Power is not claimed.

## Lean (before any output; X19h′'s 2000 t cells seen)

Paper/t: inside 55 %, raises 30 %, lowers 15 %. Floor/t: inside 50 %, raises 35 %, lowers 15 % (H4: heads favouring
S through a repulsive map, flipped, should favour IO at the floor; at recovery the flip lowered ld instead). z: as t,
weaker. Headline: "not shown" 50 %, "single cells" 30 %, "reaches IOI" 20 %.

## Not established by design

One seed; our IOI set and templates; the floor set selected on direct writes at 2000 (not the paper's ablation
criterion, X19h″'s Parked third item, not run); one part of the spectrum (top-|Re λ| only) not edited; a size-matched
N2 with α > 1 pushes other heads past their flip; nothing about why the turn happens.

## Worth challenging

1. **z as the turn-sized edit.** "The turn undone at its own size" could mean restoring the init's E2 (≈ 0.5, half
   the negative eigenvalues reflected); z removes all of the repulsion and adds no attraction. Rejected the other:
   which half to reflect is a new choice with no known answer.
2. **Size-matched N2 as primary** (X19h′'s was unmatched): the round-3 finding. Matching by summed relative edit, not
   per head, follows `x19hp_n2s`.
3. **"partial" over two steps** is lenient: a cell beyond 80 draws at one step is named but is not a reading.

## Code and records

`trackC_writeup/x19h2.py` (`run`, `gate`, `read`); records `data/trackC/x19h2/2026-12-20/`. Re-run:
`python -m trackC_writeup.x19h2 run` (GPU), `gate`, `read`.
