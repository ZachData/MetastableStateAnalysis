# X19h′ — flip the copying heads' turn back during IOI's recovery (design)

**Opened 2026-12-19 15:43** on the user's answer "X19h′ causal flip (Recommended)"; nulls, the floor set's criterion and
the steps are the user's answers of 15:46 (`docs/state_log.md` "Decided 2026-12-19 15:43", "… 15:46"). Tier 1,
unregistered; `pythia-410m` seed 0. **Frozen before any output** (this file's first commit). Budget: 1 unit
(≈ 1 GPU-h); exit: the four cells' labels, or a gate refusal.

**Closed 2026-12-19 at its budget: "inside" for both sets** (`status-C.md` "X19h′ on one page").

## The question

X19h found 410m's below-chance IOI floor (1000–2000) inside the plateau where the median head's OV is fully repulsive,
and the paper's 17 copying heads (Dahiya and Blondin, arXiv 2610.04119, App. D.1) turning back first, from 3000, as
IOI recovers. That is a co-location of dates. **Does making those heads' OV fully attractive change IOI at
3000–5000, beyond what an edit of the same size, or the same flip on other heads, does?**

## Cells

Steps **3000, 4000, 5000** read; **2000** beside (no label moves). Two head sets:

- **paper**: the 17 copying heads (`x19h.COPYING`).
- **floor**: the 17 heads whose direct write at the last position most favours S over IO at step **2000**, on a
  **selection set** of 400 prompts drawn with seed 19125 (X19h's generator; the read set is X19h's seed 19124, so
  selection and reading share no draw). Direct write: each head's output at END (its pattern times its value write,
  `x19g2.head_writes`), read through the final LN with the scale frozen at the unhooked pass's END residual
  (L = W_U diag(γ_f) C, `x19g2.readout_matrix`); score = mean over prompts of (L o_h)[S] − (L o_h)[IO]. The
  17 highest scores. The overlap with **paper** is reported.

## The edit and the nulls (fixed now)

All under S2's hook (`trackS_subspace.s2.Hook`, every head's V path written in its frame), with C10 U3's machinery
(`c10_u3_run.arm_head`, `cores_for`):

- **t** (the flip): every eigenvalue of the head's OV (in its frame) with Re λ < 0 becomes −Re λ + i Im λ (`arm t-eig`),
  on the set's 17 heads; every other head at base.
- **N1, same heads, random edit** (20 draws): `kind="ctl"` on the same 17 heads, an edit of the same two norms in the
  same span (U3's control; its norms are known answer (iv)).
- **N2, same flip, other heads** (20 draws; *not size-matched: its edits are 1.4–2× the flip's, #489 round 3 finding 1; a size-matched N2 is a post hoc beside, `status-C.md` "X19h′ on one page"*): t on 17 heads drawn per draw within the set's own layers (one head of
  each member's layer, outside the set, without replacement; `seed_for("x19hp-rnd", set, i)`); the same draws at
  every step.

## The statistic and the rule (fixed now)

Per config, on the 400 read prompts: ld = logit(IO) − logit(S) at END, and **Δ = mean ld(config) − mean ld(base)**,
with base the hooked base cores. Per (step, set):

- **"raises"** if Δ_t is above every one of the 40 null Δs (N1 and N2); **"lowers"** if below every one;
  otherwise **"inside"**. Under exchangeability each side's false-positive rate is ≤ 1/41 for the pooled draws. *(Corrected after the read, #489 round 3 finding 2: N1 and N2 are different distributions, so the bound is ≤ 1/21 per side, from either null alone; no label changes.)*
- **The reading per set**, over 3000, 4000, 5000: "raises" if ≥ 2 cells raise and none lowers; "lowers" likewise;
  "inside" if ≥ 2 are inside; otherwise "mixed".
- "inside" is read as **not separated from the nulls**, never as "no effect": the rule's power is not measured
  (below).

**Beside, no label moves:** accuracy and its bootstrap CI per config; mean log p(IO) (the flip may break the model,
as U3's all-head flip did); Δ_t's rank among N1 and N2 separately; the 2000 cells; the ABBA/BABA split of Δ_t.

## The gate and known answers (before the read; a failure refuses the step)

1. **Wiring**: the hooked base reproduces the unhooked ld on every prompt, max |Δ| ≤ 1e-3 logits and mean ld within
   1e-4 relative (S2's frame is exact up to float32).
2. **Unhooked ld equals X19h's record** at the same step (3000, 4000, 5000; 2000) within 1e-3 (the same set, the
   same pass; batching by length must not move it).
3. **Arms**: (iii) E2 after the flip is 1 on every edited head, |Im λ| kept, T′ real (U3's tolerances); (iv) each
   control's norms equal the arm's; (v) the hook's read-back of 20 heads' K′ within 1e-6 ‖K‖.
4. **Floor set**: the per-head direct writes plus the dense bias rebuild the attention output at 3 layers within
   1e-4 relative (X19g″'s known answer (i)), at step 2000 on the selection set's first prompt.

## No `tools.design_preflight` report (argued before the freeze)

The rule is a rank against 40 exchangeable draws; its null rate is fixed by construction (≤ 1/41 per side; ≤ 1/21 as corrected, see "The rule"), so
there is no null band to calibrate. A planted dose would need an edit whose IOI effect is known, and none is: the
preflight's power would rest on an invented dose. So power is not claimed: "inside" is "not separated", and a
"raises"/"lowers" stands on the rank alone. This is the omission CLAUDE.md "Calibration gate" asks to argue; the
reader should weigh it.

## Lean (before any output)

Paper set: weakly "raises" (more attractive copying heads should copy the attended name; the paper's heads include
IO movers). Floor set: "raises", more clearly (heads whose write favours S partly through a repulsive map should,
flipped, favour IO). Either "lowers" would say the turn's repulsion was helping IOI at recovery.

## Not established by design

One seed; one IOI set and our templates; a flip to fully attractive is a large edit, not "the turn undone at its own
size"; the floor set is selected on direct writes at 2000, not on the paper's ablation; nothing about why the turn
happens.

## Code and records

`trackC_writeup/x19hp.py` (`select`, `run`, `gate`, `read`); records `data/trackC/x19hp/2026-12-19/`. Re-run:
`python -m trackC_writeup.x19hp select` (GPU), `run` (GPU), `gate`, `read`.
