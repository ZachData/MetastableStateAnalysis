# X22 literature scan (2026-12-28, before stages A and B froze)

Nine web searches. Every row is **[S]: search summary only, no abstract or full text read** (the summaries are a
search tool's, so treat a row's content as unverified). Queries: finite-width corrections to token cosines at init;
symmetries of transformer weight space across seeds; the unigram direction and early representation collapse;
particle models of attention with random weights; PolyPythias weight statistics; removing a common direction at early
checkpoints; 2601.21942 and finite width; Dinan–Yaida–Zhang; permutation equivariance of Adam.

| source | what the summary says it does | bears on |
|---|---|---|
| Dinan, Yaida, Zhang, arXiv 2304.02034, "Effective Theory of Transformers at Initialization" | statistics of preactivations at init for wide, deep Transformers, from the Roberts–Yaida–Hanin blueprint | G1: the general finite-width method exists. No summary names the energy E_β or a per-layer fall probability |
| Giorlandino, Goldt, arXiv 2505.24333 (again, `docs/lit-T.md`) | cosine similarity at init in the infinite-width and infinite-length limit; finite-size fluctuations discussed as a crossover | G1: no 1/width correction stated in the summary |
| Fedorov et al., arXiv 2601.21942 (again, `lit-1.md`) | random value matrices: depth limit is particles under a common matrix Brownian noise; finite token dimension stops single-cluster collapse | the noise that makes our finite-width falls is this noise, in a depth limit; no energy-per-layer test on trained checkpoints |
| arXiv 2603.10444 | activation anisotropy in LLM training is mostly a rank-one mean bias, removable by mean subtraction | X4: the shared vector; the summary is about trained-model instability, not energy |
| arXiv 2609.02959, "The Direction of Ignorance" | one unembedding direction encodes the unigram prior, learned early, across model families | X4/X5: §9.3's "expected next token" write is that prior's residual-stream face |
| arXiv 2503.09543 (PolyPythias) | 9 new seeds per size; consistent training dynamics; training maps from parameter statistics | X8: no spectrum invariants compared to the init's spread are named |
| arXiv 2602.16740 | attention score matrices compared across seeds; AdamW raises head seed stability | X8, beside |
| "Git Re-Basin" 2209.04836 / permutation line (summaries of equivariance papers) | training with elementwise optimizers is permutation-equivariant; with an exchangeable init the trained law is permutation-invariant; Adam is not rotation-equivariant | G2: the invariance argument is known. Cite it, do not claim it |

**Not found:** a per-layer spread of the init's interaction energy as a function of width; a weight-swap or
direction-removal test of why a real checkpoint's energy falls disappear in the first updates. Ledger line:
`docs/lit_ledger.md`.
