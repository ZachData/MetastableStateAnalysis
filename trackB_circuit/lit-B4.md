# B4 literature scan (2026-12-30, for the proposed `design-B4.md`; nothing frozen)

Three web searches (two extended, one standard) and three papers read in part through a fetch agent. Marks: [H] HTML
read in part (a verbatim prefix, the rest a model's summary, noted below); [S] search summary only.

| source | what it does | bears on |
|---|---|---|
| Merullo, Eickhoff and Pavlick, arXiv 2406.09519 [H] | head-to-head channels from SVDs of OV / QK; causal tests zero one writer singular value or add a component vector, against random heads; Pythia-160m for path patching and checkpoints of an inhibition channel. **Reports no evidence of key composition for previous-token to induction** in its main text | the nearest work. No ablation of only the writer–reader shared subspace; the negative result makes "not shown" a live outcome for F1 |
| Wang, arXiv 2608.22007 [H] (most of it a summary) | a coupling coefficient over all head pairs with a spectrum-matched null, on 7 models with Pythia; community ablations and a pooled 2-D deletion against random ones; couplings tracked over Pythia's training | census-scale version of C6. No causal test of one writer–reader pair seen |
| Yamagiwa et al., arXiv 2601.10266 [H] (most of it a summary) | projection-kernel overlap of head subspaces against random orthogonal subspaces; validated against IOI head labels, not causally | C6's statistic in another form; "validated against labels" is what F1 replaces with a causal effect |
| Goldowsky-Dill et al., arXiv 2304.05969 [S] | path patching; induction keys fed by the previous-token head as a hypothesis class | F2's method |
| Makelov et al., arXiv 2311.17030 [S] | a subspace patch can move the output through a dormant path | the reason every patch here is a part of what `L5H2` actually wrote, never a chosen direction |
| arXiv 2611.05033 [S] | learned subspace interventions can report effects above whole-state patching | read each share against the whole patch, not alone |

**Not found:** a test of whether a weights-only K-composition score predicts, head by head, the causal effect of the
writer on the reader's attention, or how much of that effect lies in the scored subspace. Ledger line:
`docs/lit_ledger.md`.
