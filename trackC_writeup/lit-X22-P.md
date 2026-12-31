# X22-P (stage C on Pythia-70m) literature scan (2026-12-31, before `design-X22-P.md` is frozen)

Two web searches (standard mode), on top of `lit-X22-stageC.md` (12-30) and `docs/stageC_draft.md`'s two. Marks:
[S] search summary only; nothing was fetched or read. Queries: pretraining from a perturbed attention value/output
init, negative symmetric, whether training undoes it; token clustering and repulsive attention at init, trainability
of small language models.

| source | what the summary says | bears on |
|---|---|---|
| Trockman and Kolter, arXiv 2305.09828 [S] (mimetic initialization) | sets each head's value-times-projection product near **−I** (and query-key near +I) at init, no pretraining; reports that trained models' value-projection product often has a prominent **negative diagonal** | **the nearest precedent.** A start with a negative symmetric OV part is a published init that trains, and helps a little in their setting. So H-T's "a repulsive start is moved further or trains slower" has a prior against it from outside the project; the toy's "against H-T" (12-30) agrees. It varies the start toward −I, not a size-matched symmetric/antisymmetric pair, and reads accuracy, not distance from init or the energy |
| arXiv 2603.10055 [S] (training language models via neural cellular automata) | most of the benefit of NCA pre-pretraining is not recovered by the learning-free mimetic init; its gain is marginal at best | the −I start's effect on language models is small: X22-P's T may be expected "same" |
| Fedorov, Sander, Elie, Marion and Laurière, arXiv 2601.21942 [S] (Clustering in deep stochastic transformers, ICML 2026) | the randomness of value matrices at init prevents single-cluster collapse; a phase transition in temperature and dimension; random value init beats constant on CIFAR-10 | the init regime's effect on clustering; scales and randomness, not a signed part added to each head |
| arXiv 2601.22257 [S] (symmetry breaking in transformers) | the value-output sector has a rotational symmetry; proposes untrained batchwise biases | the invariants X22-P reads (spectra of O V) are the ones that symmetry leaves alone |
| arXiv 2505.24333, 2504.14697 [S] (already in `lit-X22-stageC.md`, `lit-X22.md`) | rank and entropy collapse as init failure modes; mean-field tokens converge to one point | a treatment must stay inside the trainable region; 70m at α = 1 does (the toy's step-0 loss was unchanged) |

**Not found:** a pretraining run on a language model that starts from a negative symmetric OV part and measures
whether training undoes it (the distance from init, or the heads' attractive share over training), against a
size-matched control. X22-P would not repeat one, on this thin a scan. **Worth reading before the freeze:**
2305.09828's own ablations (does −I persist through training; how far it travels), since a "persists" there would set
X22-P's lean.
