# C8′ (c) literature scan (2026-12-19, written **after** the unit closed; post hoc)

C8′ (c) froze (`design-C8pc.md`, `92016bc3`) without its own scan; it leaned on C8 U0's (`lit-C8.md`). This
scan was run after the reading and both besides, to check whether "λ_P on a small batch reads high" is known.
Two web searches (standard mode), marks [S] (search summary only; no abstract or full text read).
Queries: preconditioned sharpness / Adam / edge of stability / batch size; Hessian top eigenvector on rare-token
embedding rows.

| source | what it does | bears on |
|---|---|---|
| Cohen et al., arXiv 2207.14484 [S] (Adaptive gradient methods at the edge of stability) | the source of U2's 38/η threshold; full-batch λ_P equilibrates at it; on minibatches λ_P sits **below** the full-batch threshold, lower at smaller batch | U2's instrument is a fixed-batch λ_P, not the stochastic quantity; their direction (small batch → lower *full-batch* λ_P) is about training dynamics, not about measuring λ_P on a small batch |
| Andreyev and Beneventano, arXiv 2412.20553 [S] (edge of stochastic stability) | for SGD, what hovers at 2/η is the **mean over batches of the minibatch Hessian's top eigenvalue** ("batch sharpness"), which is always ≥ the full-batch sharpness | the direct prior for C8′ (c)'s Q2: a minibatch Hessian's top eigenvalue exceeds the full-loss one. Our 32 → 64 drop (2.5–3.7× → 1.6–1.9×) is that inequality seen on Adam's preconditioned version |
| arXiv 2610.27321 [S] (physics-inspired optimizers beyond EoS; Oct 2026, unverified) | minibatch Adam's preconditioned batch sharpness plateaus near ηλ ≈ 3–4 on a ResNet; no stability boundary established | the same quantity for Adam; not checked beyond the summary |

**Not found:** a report that the minibatch Hessian's top eigenvector sits on the embedding rows of tokens concentrated
in one sequence. So the beside's row finding is not known to these searches; the batch-size inequality is.
**Consequence for C8′ (c):** Q2's "minibatch-inflated" is the expected direction (2412.20553), not a new result. It
should be cited as such wherever C8′ (c) is written up; `status-C.md` "C8′ (c) on one page" points here.
