# X19t literature scan (2026-12-27, before the toy's design froze; also the refresh the user asked for)

Ten web searches and nine pages read by fetch agents (Claude saw their reports, not the pages). Marks: [H] HTML read
through a fetch agent; [S] search summary only. Questions: has anyone traced **why** OV maps turn repulsive in
training, or tested a cause; what is new since October on the energy break and induction timing.

## On the OV turn

| source | what it says | for X19t |
|---|---|---|
| McDougall et al., arXiv 2310.04625 [H] (copy suppression, GPT-2), appendices D and E | three untested theories for why negative heads form: (1) to stop over-confidence; (2) **to suppress early naive copying**, since seeing a word raises its later probability ("update property"); (3) to cancel the direct path under tied embeddings. Proposed test: whether negative heads form beside copying heads on checkpoints. "We do not know why language models form copy suppression components" | (2) predicts no turn on data where context carries no news about later tokens (i.i.d. unigram draws); (3) cannot apply to Pythia or to the toy (untied) |
| "Structure development in list-sorting transformers", arXiv 2501.18666 [H] | one layer, attention only: a head's OV diagonal turns negative late, on low-gap data or with 3+ heads; hedged cause: weight decay pushes a spare head down; **weight decay not tested**; no eigenvalues | the data distribution decides whether a negative head forms, in a toy |
| Wang et al., arXiv 2410.02984 [H] (refined LLC, 2-layer attention-only LM on Pile) | previous-token, current-token, induction and multigram heads; no suppression head or OV spectrum reported; no checkpoints released as far as the page says | no released toy run to measure instead of training one |

**Not found:** a training run that varies the data or optimiser and reads the OV maps' sign; a per-checkpoint OV
eigenvalue series besides ours (as at 12-10, `lit-C10.md`).

## The rest of the refresh

| source | what it says | changes for our claims |
|---|---|---|
| Yi, arXiv 2611.39030 [H] (Nov 2026) | causal attention, one fixed head: with distinct positive value eigenvalues, scores can hold tokens off the top eigenvector (up to three clusters); negative top eigenvalues not treated; no trained model | a "stable clusters" theorem that needs a positive spectrum; Pythia's OV is repulsive at the energy break's end. Read into `docs/PLAN_INIT_TRANSPORT.md` §2.3 already |
| Nguyen et al., arXiv 2611.18088 [H] (Nov 2026) | two clusters at ± the top eigenvector when λmax > 0; "generally false" when λmax ≤ 0; constructed parameters only | same: the sign of the spectrum is what their theorem turns on, and no paper reads it over training |
| Howe, arXiv 2609.19000 [H] (Jul 2026) | forecasts each seed's induction emergence from a previous-token trigger (30 synthetic-language seeds; Pythia and OLMo for ordering only); self-preregistered | bears on X19e (a registered prediction on an unseen model): a forecasting rule with a positive control exists; ours would have to beat "previous-token head first" |
| Xu, arXiv 2605.24059 [H] | spectral probe circuits (participation ratio of head outputs) on small models and Pythia finals; suppression heads explicitly not screened | none |
| Hu, arXiv 2612.38070 [H] (Dec 2026) | decompiled programs for induction across data mixes; no OV sign | none |
| Claims of "86 % of heads below a null" (a search summary) | not in the paper it was attributed to (2605.24059) | not used |

No paper found since October measures the energy break, or dates the OV sign, on a trained model.

Ledger line: `docs/lit_ledger.md`.
