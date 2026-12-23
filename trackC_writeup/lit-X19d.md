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
negative-real-part eigenvalues. So the pilot repeats no known run as far as these summaries show. Before X19d's
result is written up, 2404.07129 and 2605.18826 need reading in full. Ledger line: `docs/lit_ledger.md`.
