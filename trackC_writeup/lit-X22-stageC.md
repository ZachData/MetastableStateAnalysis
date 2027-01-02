# X22 stage C (the toy) literature scan (2026-12-30, before `design-X22-stageC.md` froze)

Three web searches (extended mode) plus one paper read in part through a fetch agent. Marks: [H] HTML read in part;
[S] search summary only. The two earlier searches are in `docs/stageC_draft.md` "Literature" (2505.24333, 2206.03126).
Queries: bad initialization, distance travelled from init and convergence speed; repulsive or negative value-matrix
initialization in training; clustering at init as a predictor of trainability, recovery of a perturbed OV circuit.

| source | what it does | bears on |
|---|---|---|
| Scardala, Agazzi, Romito and Bruno, arXiv 2612.46652 [H] (first and last parts verbatim; the middle as a model's summary) | infinite-width stochastic transformer at init: the sign of one quantity (MLP term plus `−σ_V²(d−1)/2d`) decides whether nearby tokens merge. Appendix H.2 trains 80 (MLP scale, σ_V) configurations on CIFAR-10; the summary says loss is lowest near the threshold (**not confirmed verbatim**) | the nearest work: init regime against trainability. It varies weight **scales**, not an added symmetric part against an antisymmetric one of the same size; no distance from init as far as read |
| Gao, Yang and Chen, arXiv 2609.28448 [S] (read in full earlier, `docs/readings/`) | V = −I drives tokens apart; negative eigenvalues of one value matrix are not enough for the mechanism | the treatment here is a symmetric negative part in every head, not V = −I |
| arXiv 2502.10927 [S] | symmetric attention initialization (query/key), no speed or accuracy gain on ViT | symmetry of QK, not of OV |
| arXiv 2602.23696 [S] | under AdamW a low-dimensional drift carries 60–80 % of the displacement from init | distance from init is dominated by a shared drift: read the control's distance beside, never the treatment's alone |

**Not found:** training from an init with a negative symmetric part added to each head's OV map, with a size-matched
antisymmetric control. So the unit does not repeat a result on this thin a scan. Ledger line: `docs/lit_ledger.md`.
