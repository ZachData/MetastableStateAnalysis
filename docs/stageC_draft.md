# Init and transport, stage C: a draft, not frozen (2026-12-29)

For the user (picked 12-29, "Stage C design draft"). Nothing here runs or is registered. Plan:
`docs/PLAN_INIT_TRANSPORT.md` (X7, decision rule §6).

## The problem with X7 as written

X7 trains from starts that are and are not monotone at step 0, and asks whether the bad ones travel further. Since
it was written, three results make "monotone at step 0" a poor thing to vary:

| what was found | where | why it matters for X7 |
|---|---|---|
| Real step-0 checkpoints fall 1.6 times a model over 7 prompts, one layer on several prompts, drops under 1 % | `status-C.md` "X22 step 0", "stage A" | the treatment is a chance property of the draw and very small |
| Doubling the output scale barely moves the count | the same | scaled inits would not split into the two groups |
| From released 410m's own starts, seven updates remove the falls in every seed, and no seed has one at steps 8–64 (not measured from scaled starts) | `status-A.md` A5 | whatever the start, it is "monotone" almost at once |

A null from X7 would then refute nothing: two groups that hardly differ are expected to train alike.

## Options

| | what | cost | what it can settle |
|---|---|---|---|
| **A (recommended)** | close H-T: "not testable with this marker", one line in the plan. No training | none | nothing new; stops a run whose null would be empty |
| B | build bad starts on purpose (below), toy first | about 2 h CPU for the toy; 70m needs the GPU | whether a start that violates the theory's condition strongly is moved further |
| C | X7 as written, on 70m | several GPU runs after the 160m chain | little, for the reason above |

## B, sketched

- **Treatment.** At init, add to every head's output-times-value map a symmetric **negative** part of size α (the
  source theory's condition for energy to fall). α is chosen on the step-0 forward pass alone, to give a set number of
  falls, before any training.
- **Control.** The same size of **antisymmetric** part, which the theory's energy does not see to first order
  (to be checked on the forward pass: it must leave the step-0 falls alone, else there is no control).
- **Model.** The toy of `x19t` (4 layers, about 9 minutes a run of 768 steps); arms: intact, treatment, control; 4
  seeds.
- **Readouts, fixed in advance.** Steps to a held-out loss; distance travelled in per-head spectral invariants
  (`X8`'s, which do not depend on the basis).
- **Would count against H-T:** treatment and control take the same steps and travel the same distance.
- **What would still confound it.** Any large edit to the init changes training for reasons unrelated to the energy.
  The control matches size, not effect on the loss at step 0; report that loss beside, and treat a difference in it
  as a confound.

## Literature, one short scan (two searches, 12-29; search summaries only, nothing read)

| source | what the summary says | bears on |
|---|---|---|
| Giorlandino and Goldt, [arXiv 2505.24333](https://arxiv.org/html/2505.24333v3) | two failure modes at init (rank collapse, entropy collapse); collapsed inits fail to train | a strong treatment would likely be read as one of these; B would have to stay inside their trainable region |
| [arXiv 2206.03126](https://arxiv.org/pdf/2206.03126) (Noci et al.) | rank collapse starves the query and key gradients | the same |
| (both searches) | no paper found measuring distance travelled from init against init quality in transformers | B would not repeat one, on this thin a scan |

A phase that opens B needs a proper scan file first (`CLAUDE.md`).
