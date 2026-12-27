# X19d literature scan (2026-12-23, before `design-X19d.md`'s 70m pilot froze)

Five web searches. Every row is **[S]: search summary only, no abstract or full text read** (the summaries are a
search tool's, so treat a row's content as unverified). Queries: PSD or eigenvalue constraints on attention's
value/output maps during training; a penalty on OV eigenvalues and training without anti-copying heads; symmetric or
V = QᵀQ value matrices in trained language models; training-time clamping of attention circuits.

| source | what the summary says it does | bears on |
|---|---|---|
| Singh, Moskovitz, Hill, Chan, Saxe, arXiv 2404.07129 (ICML 2024), "What needs to go right for an induction head?" | clamps subsets of activations **during training** to find the subcircuits behind induction's phase change | the nearest method: a training-time intervention on attention circuits; it clamps activations, not OV's spectrum. R2 (induction's date under Π) reads like its timing results |
| arXiv 2605.18826, "The Routing and Filtering Structure of Attention" | builds an attention matrix as skew-symmetric minus a positive diagonal (every Re λ ≤ 0), trained to 355M without normalization | a spectral-sign constraint by architecture, on the score side and with the opposite sign |
| arXiv 2612.10548 (Dec 2026), "From Rest to Rotation: Antisymmetric Attention …" | mean-field dynamics with antisymmetric attention | theory; no trained LM |
| arXiv 2604.26085, "Spectral Selection in Symmetric Self-Attention Dynamics" | particle dynamics on the sphere with Qᵀ K = V = Vᵀ | theory under the constraint Geshkovski et al. assume; no trained LM |
| arXiv 2511.05743, in-context learning without copying | removes induction-predictable tokens from the loss; fewer, weaker induction heads | removing a circuit's training signal; the complement of removing a circuit's freedom |
| McDougall et al., arXiv 2310.04625 (again, `lit-X19p.md`) | negative heads suppress copying; asks whether they form beside copying heads | R3's substitute: what suppresses copying when heads cannot |

**Not found:** a language model trained with its OV maps held positive semidefinite, or with a penalty on their
negative-real-part eigenvalues. So the pilot repeats no known run as far as these summaries show. Ledger line: `docs/lit_ledger.md`.

## The two papers, read 2026-12-24 (after the 160m design froze, before any 160m output)

Read by a fetch agent from the HTML versions; Claude saw its report, not the pages.

| paper | how much was read | what it constrains | for X19d |
|---|---|---|---|
| 2404.07129 | verbatim to ≈ 57 % (to App. D.1.1); the rest only as a model-made summary | activations clamped during training of a 2-layer, width-64 model on an Omniglot in-context task; no weight or eigenvalue constraint | not done already. App. D.1.1: the subspaces a circuit uses depend on initialisation, so a constraint fixed in weight coordinates may not be neutral (a reason the sham arm is needed; one seed cannot separate it) |
| 2605.18826 | in full | the **query–key** matrix as skew minus positive diagonal (every Re λ ≤ 0), models of 7M–355M trained from scratch; OV untouched | not done already; nothing on OV or anti-copying |

**For the write-up:** cite 2404.07129 for training-time intervention, and say the constraint here is on weights
(OV's symmetric part), theirs on activations.

## Before the substitute readouts froze (2026-12-27)

Two web searches ([S]: what replaces negative heads under a training constraint; what a network learns when
copy suppression is ablated in training). Neither found a study of either. One hit read by a fetch agent (Claude saw
its report, not the page): Oskin, arXiv 2607.04319 (July 2026), "Legible-by-Construction", bounds each head's value
vector with a sigmoid and two penalties, leaving W_O free; it constrains no OV eigenvalue and reports no substitute.
**Not found:** any reading of what MLPs or LayerNorm do in place of negative OV eigenvalues.
