# C1 literature scan: what counts as a token cluster? (2026-12-24, before `design-C1.md` froze)

Three web searches. Every row is **[S]: search summary only, no abstract or full text read**, so treat a row's content
as unverified. The methods side (null models for one cluster, scale selection, HDBSCAN's defaults) was scanned for 1d
and is not repeated: `p1d_cluster_ensemble/lit-1d.md` §§1, 2, 7, 8, 10. Queries: null-model or significance tests for
clusters of hidden states; metastable token clusters against random-initialization baselines; density or spectral
clustering of hidden states with random-weights controls.

| source | what the summary says it does | bears on |
|---|---|---|
| arXiv 2506.00344; 2510.01591 | cluster hidden states as a tool (test-time scaling; verification), separability read by eye or downstream accuracy | the common practice the audit is about |
| arXiv 2607.03377, "Spectral Signatures of Large Language Models" | HDBSCAN and spectral pipelines on **weight** matrices, with a permutation test | a null, on a different object |
| arXiv 2610.16745, hidden-state geometry before attention sinks | compares activation summaries against Gaussian random projections and cross-prompt shuffles | a template for a null, not a cluster test |
| ICML 2026, "Clustering in Deep Stochastic Transformers" | theory: initialisation noise stops the collapse to one cluster | theory; no trained-model cluster test |
| arXiv 2512.01868, mean-field dynamics of transformers | long metastable multi-cluster states before collapse | theory |
| a LessWrong post on metastable states, and a summary of it | **the user's own blog 1** (July 2026), surfaced by the search | not outside evidence; its erratum is what C1 writes up from records |

**Not found:** a study that tests whether token clusters in a language model's hidden states exceed a null model
(Gaussian, matched-covariance, re-initialised or shuffled). A search, not a review: absence here is weak.

**What it changes:** nothing in the plan. C1 reports the repo's own nulls; it claims no priority.
