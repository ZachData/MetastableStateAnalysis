<!-- docs/LITERATURE.md -->
# LITERATURE — the cross-phase index

**Every phase now has a `lit-N.md`.** This file is the map, the shared method, the
cross-phase findings that no single phase's file could state, and the single ranked
queue of what to read.

**Produced 2026-09-16.** Extends `archive/docs/literature_scan_2026-09-10.md`, which covered
§3.12-V (the 7d/7e/8 territory) only and which remains valid — every one of its four
verdicts is confirmed or sharpened below.

---

## 0. The constraint this whole review was run under, stated first

**`arxiv.org`, `semanticscholar.org`, `openreview.net`, `huggingface.co` and every
other scholarly host are blocked by this session's egress proxy.** Not one abstract
page could be fetched. `WebSearch` runs server-side and works; `WebFetch` and `curl`
do not.

So **every arXiv id, author list, date and finding in every `lit-N.md` came from a
search engine's summary of a page**, which is weaker than an abstract and much weaker
than a paper. The marks used throughout:

| mark | meaning |
|---|---|
| **[S]** | a search engine's summary of the paper's page was read; the paper was not |
| **[N]** | id and title appeared in a result list only; no summary text was seen |

**Nothing is marked "read", because nothing was.** This is the same discipline
`archive/docs/literature_scan_2026-09-10.md` set, for the same reason, and it is not optional:
a search summary can misattribute a finding to the wrong paper, and at least one
attribution in these files is flagged as unreliable for exactly that reason
(`lit-1c.md` §5.3).

**Anyone with network access should work §5 top to bottom.** That is the highest-value
unblocked task in the project.

### 0.1 Amendment 2026-09-20 — `github.com` IS reachable, and it is a primary source

Measured this time rather than assumed, from a cloud session, and it changes how
future scans should be run. §5 item 18 guessed it (*"GitHub may be reachable where
arXiv is not — this is the fastest route"*) and the guess is correct.

| host | `WebFetch` from a cloud session |
|---|---|
| `github.com`, `raw.githubusercontent.com` | **reachable** — full README and source text |
| `arxiv.org` | blocked |
| `transformer-circuits.pub` | blocked |
| `huggingface.co` | blocked |
| `neuronpedia.org` | blocked |
| `WebSearch` (titles, snippets, summaries) | works |

**So a paper's companion-code repository is readable primary text even when the
paper is not**, and a finding taken from a README is not `[S]`. Worked in practice:
`p10_cluster_function/lit-10.md` §1 takes the Jacobian lens's defining equation, its
fitting corpus size, its API and its licence from `anthropics/jacobian-lens`'s README
and marks them **[R]**, while everything about the *published lens artifacts* stays
`[S]` because `huggingface.co` is blocked. **Try the companion repo before settling
for a search summary**, and use a third mark:

| mark | meaning |
|---|---|
| **[R]** | primary text was read — a README, source file or docstring, not a summary |

§5 item 18 should be read as a general method, not as one route to items 2 and 4.

### 0.2 Amendment 2026-10-22 — `arxiv.org` and `huggingface.co` are reachable from a local session

`WebFetch` of `arxiv.org/abs/…` and `arxiv.org/html/…` worked on 2026-10-18 and 2026-10-22, and
`huggingface.co` answered both its models API and `git ls-remote` on 2026-10-22, from the local
machine (`trackC_writeup/lit-C2-unit1.md`). So [A] (abstract) and [H] (HTML full text through a
fetch summary, 100 000 characters a read) are available marks; an [S] row is upgraded by reading
the page before a draft cites it. Re-check reachability from a cloud session before trusting this there.

---

## 1. The files

| Phase | File | State of the phase |
|---|---|---|
| 1 | `p1_mstate_tracking/lit-1.md` | Live, complete |
| 1b | `p1b_hemisphere/lit-1b.md` | Live, complete |
| 1c | `p1c_frames/lit-1c.md` | Live, not yet run against Pythia |
| 1d | `p1d_cluster_ensemble/lit-1d.md` | Scan 2026-09-25, before `design-1d.md` changed (the scale choice) |
| 1e | `p1e_energy_field/lit-1e.md` | Scan 2026-10-06, at 1e's opening |
| 2 | `p2_eigenspectra/lit-2.md` | Live, complete |
| 2b | `p2b_imaginary/lit-2b.md` | Live, mid-rewrite |
| 2d | `p2d_operator_activation/lit-2d.md` | Live, not run |
| 3 | `archive/p3_crosscoder/lit-3.md` | Archived |
| 4 | `archive/p4_mstate_features/lit-4.md` | Archived |
| 5 | `p5_single_mstate_analysis/lit-5.md` | Archived code, live notes |
| 5b | `p5b_manifold_steering/lit-5b.md` | Built, **never run** |
| 5c | `archive/p5c_unclustered/lit-5c.md` | No code, framing promoted |
| 6 | `p6_subspace/lit-6.md` | Rebuilt live |
| 7 | `p7_motifs/lit-7.md` | Live |
| 7d | `p7d_redundancy/lit-7d.md` | Active |
| 7e | `p7e_consolidation/lit-7e.md` | Active |
| 8 | `p8_scale_ladder/lit-8.md`; `p8_scale_ladder/literature-8.md` (2026-09-12, abstracts fetched; supersedes the 2026-09-10 scan) | Active |
| pre-index | `archive/docs/literature_scan_2026-09-10.md` | Scan 2026-09-10, §3.12-V; superseded by `literature-8.md` |
| pre-index | `archive/docs/literature_scan_2026-09-13.md` | Scan 2026-09-13, the self-repair thread before registration |
| 9 | — | Pre-design, **no scan yet**; `p9_metric_intervention/notes-9.md` §11 and `plan-9.md` §12 name the searches |
| 10 | `p10_cluster_function/lit-10.md` | Pre-design. **PARTIAL** — one question settled as **[R]** from companion code, the rest named in `notes-10.md` §12. Does not follow the shape below |
| Track T | `docs/lit-T.md`; `trackT_timaeus/status-T.md` "T1, the inventory" | The search log (abstracts only), then T1: 2402.02364 App. A.4.1 / F.1.1, 2507.21449 App. E, 2606.22389 from their arXiv HTML through a summarising fetch (sections named; not [R], no `docs/readings/` file); 2402.03698 abstract (withdrawn) |
| Track A | `trackA_force/lit-A.md` | Scan 2026-10-14, at Track A's opening |
| A2 | `trackA_force/lit-A2.md` | Scan 2026-10-16, at A2's opening |
| A3 | `trackA_force/lit-A3.md` | Scan 2026-10-19, before A3's design froze |
| C2, A5 | `trackA_force/lit-C2.md` | Scan 2026-10-18, before C2's inputs opened and A5 registered |
| Track B | `trackB_circuit/lit-B.md` | Scan 2026-10-13, at Track B's opening |
| B4 | `trackB_circuit/lit-B4.md` | Scan 2026-12-30, for the proposed `design-B4.md`: no causal test of a weights-only K-composition score head by head found |
| C2 unit 1 | `trackC_writeup/lit-C2-unit1.md` | 2026-10-22: full texts, a delta scan, a suite for Blocked 92 (ii); has [R] rows |
| C2′ | `trackC_writeup/lit-C2p-fulltext.md` | 2026-10-30: the draft's citations checked against the full texts in `docs/readings/`; has [R] rows |
| C4 | `trackC_writeup/lit-C4.md` | Scan 2026-11-09, before C4's design froze (the schedule intervention) |
| C4′ (a), (b) | `trackC_writeup/lit-C4p.md` | Scan 2026-11-15, before the design froze |
| C4′ (c) | `trackC_writeup/lit-C4pc.md` | Scan 2026-11-17, before the design froze (the replicate pair) |
| C4′ (d), (f) | `trackC_writeup/lit-C4pdf.md` | Scan 2026-11-23, before the design froze |
| C4′ (e), (g) | `trackC_writeup/lit-C4peg.md` | Scan 2026-11-23, before the design froze |
| C5 | `trackC_writeup/lit-C5.md` | Scan 2026-10-23, before C5's design froze (M2, massive-activation coordinates projected out) |
| C7 | `trackC_writeup/lit-C7.md` | Scan 2026-11-09, before C7 (i)'s design froze (Isobe et al.'s depth profile on 410m) |
| C9 | `trackC_writeup/lit-C9.md` | Scan 2026-11-25: does the developmental order hold across models and seeds |
| C1 | `trackC_writeup/lit-C1.md` | Scan 2026-12-24, search summaries only: no study found that tests token clusters against a null |
| C10 | `trackC_writeup/lit-C10.md` | Scan 2026-12-10: what turns the heads' operator repulsive; no per-checkpoint OV-sign series found |
| C8′ (c) | `trackC_writeup/lit-C8pc.md` | Scan 2026-12-19, **post hoc** (after the unit closed), every row [S]: 2207.14484, 2412.20553, 2610.27321; a minibatch Hessian's top eigenvalue exceeding the full loss's is known (2412.20553), the one-sequence embedding rows were not found |
| X19′ | `trackC_writeup/lit-X19p.md` | Scan 2026-12-17, before `design-X19p.md` froze: no OV non-normality or top-PC targeting over training found |
| X19t | `trackC_writeup/lit-X19t.md` | Scan 2026-12-27, before X19t's design froze, and the October-to-December refresh: no run that varies data or optimiser and reads the OV sign |
| X19d | `trackC_writeup/lit-X19d.md` | Scan 2026-12-23, before the 70m pilot froze, every row [S]: no training run holding OV non-repulsive found; nearest is training-time clamping (2404.07129) |
| X22 | `trackC_writeup/lit-X22.md` | Scan 2026-12-28, before stages A and B froze, every row [S]: the finite-width method (2304.02034) and permutation invariance are known; no per-layer spread of the init's energy and no weight-swap test found |
| X22 stage C | `trackC_writeup/lit-X22-stageC.md` | Scan 2026-12-30, before the stage C toy froze: nothing found that trains from a negative symmetric OV part with a size-matched antisymmetric control |
| X22-P | `trackC_writeup/lit-X22-P.md` | Scan 2026-12-31, for the proposed 70m design: mimetic initialization (2305.09828) starts the value-projection product near −I and trains; nothing found that measures whether training undoes such a start |
| S1 | `trackS_subspace/lit-S1.md` | Scan 2026-10-20, before S1's design froze (the shared-subspace atlas) |
| S2 | `trackS_subspace/lit-S2.md` | Scan 2026-10-21, before S2's design froze (what rotation does) |
| S4 | `trackS_subspace/lit-S4.md` | Scan 2026-11-08, literature and inventory before S4's design |
| S4′ | `trackS_subspace/lit-S4p.md` | Scan 2026-12-05, before S4′'s design froze (inputs re-checked; circuit-timing and looped-model papers) |
| Prompt library | `docs/lit-L.md` | Scan 2026-11-07, literature and sources |
| Track N | `docs/lit-N.md` | Scan 2026-11-08, before N1's design |
| Track C, C8 | `trackC_writeup/lit-C8.md` | Scan 2026-11-27, every row [S]: 2312.16903, 2309.14322, 2504.02507, 2502.02732, 2508.12837, 2506.13688, 1908.03265, 1910.04209 (§1, loss and grad-norm spikes); 2207.14484 (§2, adaptive EoS); 2402.11004 (§3); 2509.23024, 2602.15997 (§4). Findings and verdicts live there |
| Track C, C8′ | `trackC_writeup/lit-C8p.md` | Scan 2026-11-30, before C8′ (a)+(b)'s design froze, snippets only: 2506.04805, 2606.00888, 2304.09871 (the overshoot's timing); 2509.26643, 2510.24963, 2511.16893 (the unigram stage's depth). Addendum before C8′ (h)'s design froze: 2406.09405, 2110.04369, 2308.04014, 2403.08763, 2511.16893 (timing against size). Addendum before C8′ (j)'s design froze: 2308.04014, 2606.00888, 2503.02844 (re-warming), 2601.07524 (a detector against its threshold) |
| Track C, C8′ (s) | `trackC_writeup/lit-C8s.md` | Scan 2026-12-07, snippets only, nothing frozen on it: 2406.09405, 2207.14484, 2003.02218, 2410.23922 (the optimizer and the threshold); 2402.02364, 2410.02984, 2507.21449, 2606.22389, 2402.03698 (the LLC): all scanned before (lit-C4pdf, lit-C4pc, lit-C8, lit-T, lit-C2), re-read against C8′'s dose curves; new: 2501.17745 |

Each file has the same shape: what the phase rests on → finding-by-finding verdicts →
what survives → directions to grow → a verification queue → the search log.

**Every scan file has a row above**, added in the commit that adds the file (`lit-*.md`,
`literature-*.md`, `literature_scan_*.md`; lint rule `lit-index-row`). The reverse view, paper →
first cited, every file and scan citing it, strongest mark, is `docs/lit_ledger.md`, generated by
`python3 tools/lit_ledger.py` in the same commit.

---

## 2. What is scooped, ranked by how much it costs us

**Read this section before writing anything up.**

1. **Phase 1's developmental arc.** *Tracing the Representation Geometry of Language
   Models from Pretraining to Post-training*, **2509.23024** **[S]**, NeurIPS 2025 —
   **Pythia 160M–12B**, three-phase non-monotonic sequence: warmup collapse →
   entropy-seeking expansion → compression-seeking consolidation. That is
   `status-1.md`'s "collapse, recovery, overshoot, slow decline", which it calls "the
   phase's main new object". **Strike or rewrite that sentence.**
2. **7d's second-order interaction instrument.** *Conditional Co-Ablation (CoAx)*,
   **2607.01940** **[S]**, July 2026. The 2026-09-10 scan named it as the nearest
   scoop; it is real and it is what it feared.
3. **7d's "behavioural proxies fail" thesis.** *Pattern Selectivity is Not Task-Causal
   Structure*, **2606.05378** **[S]**, June 2026 — the thesis in those words. **The
   developmental half (selectivity inverts *during formation*) survives; the
   cross-model half does not.**
4. **Phase 1's raw-effective-rank defect, as a phenomenon.** *Attention Sinks and
   Compression Valleys in LLMs are Two Sides of the Same Coin*, **2510.06477** **[S]**,
   ICLR 2026 — massive activations *provably* produce representational compression.
5. **Phase 1b's cone-collapse result.** The anisotropy / common-direction literature
   has had it since NAACL 2021.
6. **Phase 2's OV sign spectrum.** Elhage et al. 2021's copying-head statistic
   `Σλ/Σ|λ|`. **The project already adopted the field's instrument** — §3.12-N4
   identified it and §3.12-O ran it across 384 heads and eight checkpoints — which
   `p2_eigenspectra/lit-2.md`'s first draft missed and has been corrected for.
7. **Phase 2b's S/A decomposition and the `exp(A)` orthogonality identity.**
8. **Phase 1c's Euler-discretisation construction.** Standard since ~2018, and
   **2604.23740** **[S]** does it on the sphere.
9. **7e's "SVD order is a poor proxy for importance".** FWSVD, **2207.00112**,
   ICLR 2022.
10. **Phase 7d's super-additivity.** The Hydra effect, **2307.15771**, 2023.

**Two framing statements are stale rather than scooped**, and both are in Phase 1:
metastability may no longer be an open problem (**2410.06833** **[S]**), and the
theory now has a causal-mask version (**2411.04990** **[S]**) that Pythia, being
decoder-only, should have been compared against all along.

---

## 3. What survives, ranked

1. **The measured-null discipline, and specifically the anisotropy correction.**
   §3.12-V3's ambient participation ratio of **22 of 1024** kills the isotropic `k/d`
   baseline that the adjacent subspace literature appears to use. This was the
   2026-09-10 scan's rank-2 survivor; it holds, and `lit-6.md` §3 shows the live Phase
   6 rebuild already depends on it.
2. **Causal membership over every head, with the demonstration that structural *and*
   behavioural proxies fail.** Still the strongest card, now narrowed by
   **2606.05378** to its developmental half — which is the sharper half. See
   `lit-7d.md` §4.1.
3. **Force-typed interaction edges** (`lit-7.md` §3.1). Every attention-graph paper
   found uses the attention weight as the edge; Phase 7 uses `A_ij · V x_j`, typed by
   sign and rotational channel. Novel in composition, from parts the field trusts.
4. **The `γ_β` residual as a null for a trained network** (`lit-1c.md` §2). The field
   builds ODE transformers; nobody uses the ODE as a baseline to subtract.
5. **`L11H14`'s anti-optimality** — bottom-`r` > matched-random > top-`r` at every
   rank, negative at `r = 1`. A strengthening of FWSVD, conditional on a read.
6. **The operator–activation pairing `PR_M`** (`lit-2d.md` §3), narrowed but not
   closed by a targeted search.
7. **The energy axis on a checkpoint trajectory** (`lit-1.md` §3.2). No neighbour
   found for `E_β` violations tracked across training.
8. **The heterogeneity contrast** — a rank-1 gain-ordered member and a full-rank
   anti-ordered one doing the same job (`lit-7e.md` §3.2).
9. **The ambient-budget inversion** — the set writes into directions the residual
   stream barely uses (`lit-7e.md` §4.3). Plausibly unoccupied, unproven.

---

## 4. The cross-phase finding no single file could state

Three phases independently produced **a clean, uniform null that turned out to be
forced by the instrument**:

| phase | the null | why it was forced |
|---|---|---|
| **2b** | `elim_rotation = 0.0` in 35/35 runs, ~1e-15 residual | `exp(A)` is orthogonal and the readout is a function of `X Xᵀ`, which orthogonal maps preserve exactly (`lit-2b.md` §3) |
| **3** | crosscoder decoder directions align with `V` at chance (0.484 / 0.501) | the sparse objective drives `Dᵀ D → I`, so alignment with any fixed subspace is chance by construction (`lit-3.md` §1) |
| **5** | two of six cluster-selection criteria contributing 0.0 on every model | `load_phase1_run` reads the wrong event schema and returns a shape with no `merges` key — silently, forever (`lit-5.md` §2) |

And two more where a **metric was confounded by a single token or a single frame
choice**: Phase 1's raw effective rank dragged toward 2 by outlier-norm tokens
(`lit-1.md` §3.1), and Phase 1's Fiedler classification made vacuous by thresholds
calibrated on a different architecture (`status-1.md` D2).

The generalisation, which the searches found nowhere:

> **An intervention whose readout is invariant under it returns a clean null at
> machine precision, and perfect cross-architecture uniformity is the tell.** A
> scoring function whose terms can silently evaluate to zero still returns a ranked
> list, and the ranking still looks like a selection.

**This project has five worked instances from five phases, with numbers.** It is the
most publishable thing the literature review found, it requires no new compute, and
no other group is positioned to write it because no other group has kept the failures
in the repository. It is also a natural companion to `claims/EVALUABILITY.md` and to
standing rule 4 ("refuse rather than degrade").

---

## 5. The unified verification queue

Every phase file has its own; this is the ranked cross-phase order. **Work it top
down from a machine with arXiv access.**

| # | Paper | Decides |
|---|---|---|
| 1 | **2607.01940** *Conditional Co-Ablation (CoAx)* | How much of 7d's interaction matrix is left. Score vs decomposition; seed-set vs full matrix; ceiling handling |
| 2 | **2606.02378** *When Do Attention Circuits Form?* | The selectivity screen (`lit-7d.md` §4.1), the Pythia-1B rung (`lit-8.md` §3), Phase 7's `sink` motif |
| 3 | **2509.23024** *Tracing the Representation Geometry…* | Whether Phase 1's arc is a replication, and **whether they normalise before RankMe** (`lit-1.md` §3.1) |
| 4 | **2606.05378** *Pattern Selectivity is Not Task-Causal Structure* | How much of 7d's headline thesis survives |
| 5 | **2410.06833** *Dynamic metastability in the self-attention model* | Whether "Problem 1 is open" must be retracted from `design-1.md` |
| ~~6~~ | **2411.04990** *Clustering in Causal Attention Masking* | **READ IN FULL 2026-09-20 — `[R]`. Two reading records, both primary: `docs/readings/2411.04990.md` and `p10_cluster_function/lit-10.md` §11 / `math-10.md` §7.** Thm 4.1 collapses all tokens to `x₁(0)` for arbitrary `Q, K`; the parking law is `Θ(β^((d−1)/2))` with the `d_eff` form as the paper's **own open conjecture** (`d₁ = dim L`); **Lemma C.1's exact count is distribution-free and saturates in `n`**, which is this project's carrying-capacity finding with a formula; **RMSNorm's diagonal is absorbable into `K, Q, V`**, so Phase 9's γ is not a read-side lever. **On 2d's gradient-flow framing the two records differ and `lit-10.md` §11.5 is the later one**: §4 says no gradient flow, but Lemma 5.3 says the causal dynamics **is a *sequential* gradient flow** with a per-particle energy — so Łojasiewicz fails and the per-token curvature claim survives. §B.3 also measures `albert-xlarge-v2`'s `V`-spectra, prior art for this project's V-attractive/V-repulsive split. Opens five pointers, **Castin–Ablin–Peyré 2024** the most consequential |
| 7 | **2510.06477** *Attention Sinks and Compression Valleys…* | Whether our normed-frame correction is a contribution (`lit-1.md` §3.1) |
| 8 | **2207.00112** FWSVD | Whether anti-optimality is a contribution (`lit-7e.md` §5.1) |
| 9 | **2511.16893** *Predicting the Formation of Induction Heads* | A free external adjudication on the formation window (`lit-7.md` §4.1, `lit-8.md` §4.1) |
| 10 | **2605.05115** *Manifold Steering…* | **Blocking for all of Phase 5b** |
| 11 | **2605.04279** *Gradient Flow Structure… Multi-Head Self-Attention* | Phase 2d's D1 referent and the aggregation problem |
| 12 | **2310.04625** *Copy Suppression* | The mechanism for 7d's super-additivity; Phase 2's repulsive subspace |
| 13 | **2607.24502** *Self-Attention Dynamics with Rotary Position Embeddings* | Phase 6's opening and Phase 2b's item 14 |
| 14 | **2601.10266** *Projection Kernel* head-subspace affinity | Whether the anisotropy correction is ours |
| 15 | **2604.23740** *Transformer as an Euler Discretization…* | Phase 1c's construction and the effective step size |
| 16 | **2307.15771** *The Hydra Effect* | The ~70 % restoration figure, for a like-for-like comparison |
| 17 | **2312.10794** *A mathematical perspective on Transformers*, **Bull. AMS 62(3) 2025** | Project-wide citation fix; whether theorem numbers moved |
| 18 | `github.com/skydancerosel/spectral-probe-circuits` | **Code, not a paper.** GitHub may be reachable where arXiv is not — this is the fastest route to items 2 and 4 |
| 19 | **2501.10573** *The Intrinsic Dimension of Prompts in Internal Representations of LLMs* | **READ 2026-09-20 — `[R]`.** Note the **v2 title change** (v1 was *The Geometry of Tokens…*). Supplies the **manifold** `d_eff` the parking law wants (kNN ID ≈ 7–15, not effective rank ≈ 225), a **graded block-shuffle null**, and ID↔surprisal at `ρ ≈ 0.6–0.8` on Pythia among four models. Code: `github.com/RitAreaSciencePark/token_geometry` |
| 20 | **2601.02932** *Data-driven Reduction of Transfer Operators for Particle Clustering Dynamics* | **READ 2026-09-20 — `[R]`.** `plan-9.md` §5.1's construction, built: concentrations → Diffusion Maps → Ulam → implied timescales / PCCA+ / TPT. Names the **translation-invariant Wasserstein** metric as necessary once centres drift, and — the load-bearing caveat — **its reversibility-constrained estimator must not be transported to a depth dynamics**; use singular values or the Schur decomposition |
| 21 | **2605.12765** *GUARD-IT: Inference-Time Unlearning via Gated Activation Redirection* | **READ 2026-09-20 — `[R]`.** Occupies the genus Phase 9 claimed. Its Eq. 8 is **norm-preserving but not a rotation**, and it **is** exactly invertible — so two thirds of `lit-10.md` §6's differentia fail. What survives: **state versus operator** (`lit-10.md` §14.1) |
| 22 | **2505.16831** *Unlearning Isn't Deletion* (ICML 2026) | **READ 2026-09-20 — `[R]`.** Four-regime reversibility taxonomy plus a four-diagnostic representation-level panel (PCA similarity/shift, linear CKA, FIM). **Any Phase 9 forgetting claim needs a relearning arm.** Carries a Davis–Kahan bound gating PC-direction readouts on the eigengap. Code: `github.com/XiaoyuXU1/Representational_Analysis_Tools` |

**Items 6, 19–22 were read as primary text on 2026-09-20** (the user supplied
PDFs; every scholarly host is still blocked from a session — see
`p10_cluster_function/lit-10.md` §0.1 for the egress table). The full reads are
`lit-10.md` §11–§15; this table carries only what is cross-phase. **Item 6 was
the project's top verification-queue entry and two phases depended on it.**

**2026-10-01: a user-supplied mean-field reading list** (61 arXiv ids, 39 new to the
repo) is cross-referenced in `docs/readings/meanfield_reading_list_2026-10-01.md`.
Its §4 ranks 8 PDFs to read, led by the theory of 1d's step-0 control (2604.01978)
and of position under causal attention (2605.09213). Those rows are not repeated here.

---

## 6. The cheap, high-value experiments this review surfaced

All of these are **re-analysis of artifacts already on disk, or weights-only**, and
none needs new forward passes unless marked.

| # | Experiment | Phase | Why |
|---|---|---|---|
| 1 | **Rényi-parking prediction** vs measurements at 27 checkpoints — **restated 2026-09-20**, see `p10_cluster_function/lit-10.md` §5: the law is `Θ(β^((d−1)/2))`, in **β and dimension, not in n**, and the 0.7476 constant does not appear. The two tests that survive are a position-indexed **anchor** test (free) and a log-log **slope** regression returning `d_eff` (`math-10.md` §5) | 1, 10 | A published quantitative theory prediction, never checked on a trained model. `claims/adjudications/` holds zero entries |
| 2 | **Re-report the developmental arc in the normed frame** | 1 | Turns a scooped finding into a frame correction on two published papers |
| 3 | **Formation-point equation** (batch size, context size) vs the measured `(512, 2000]` window, at 70m and 410m | 7, 8 | Free external adjudication; two rungs of evidence already exist |
| 4 | **`PR_M` / `coupling_efficiency` vs 7d's 384-head causal sweep** | 2d, 7d | The one instrument that could rescue a structural proxy for causal effect, after `‖OV‖_F` failed at r² = 0.001 |
| 5 | **The copying score vs `frac_repulsive`** (token basis vs residual basis) | 2 | The score itself is **already computed** — `PROJECT.md` §3.12-O, all 384 heads, eight checkpoints. What is uncrossed is the residual-basis column, which §3.12-N4 says need not share a sign. Both are on disk |
| 6 | **`schur` vs `svd` basis on `L11H14`** | 7e | Weights-only, already named in `archive/PROJECT-start-here.md`'s resume block, still unrun, and a stated hold sits on an instrument until it is done |
| 7 | **Selectivity screen vs causal membership, per checkpoint** (confusion matrix) | 7d | `lit-7d.md` §4.1 — the project's sharpest live disagreement with a published method |
| 8 | **Re-run `cone_collapse.py` with BOS excluded** | 1b | If universal cone-collapse is one token's norm, that is a publishable negative on our own result |
| 9 | **Run `border_vs_noise` and read it** | 1b, 5c | The Phase 5c boundary question has an answer waiting in a Phase 1b output |
| 10 | **Regress cluster membership on log token frequency** | 5c | The third story 5c never listed, and a confound for both it did |
| 11 | **Copy-suppression signature on 7d's compensating heads** | 7d | Turns a known phenomenon into a specific mechanism claim about our set |
| 12 | **The φ question** — antisymmetric fraction, QK vs OV halves | 6, 2b | Weights-only; closes an item handed over from the sister project |
| 13 | **Ordered-concept positive control for Phase 5b** (needs forward passes) | 5b | **Blocking.** Without it a negative result is uninterpretable |

---

## 7. What this review changes about the plan

- **`design-1.md` and `status-1.md` need edits**, not just annotations: the
  "Problem 1 is open" framing and the "main new object" sentence are both stale.
- **The rung policy needs a rule 4** — *a rung may be externally spent.* Pythia-1B is
  measured on the induction axis by two June 2026 papers. `lit-8.md` §3 proposes the
  amendment and argues it cuts in favour of keeping the reserve, with the registration
  recording what external measurements exist. **This is a human call.**
  **Pythia-1.4b is unaffected and is now the cleaner reserved rung** — prefer it for
  the first registration.
- **Phase 2d's sequencing gains a second reason to wait**, and D3 is the sub-experiment
  to descope if time is short.
- **Phase 5b must not run its main arm before its positive control.**
- **Phase 3 should not be reintroduced to re-test alignment at chance.** The null is
  explained; the live question is the sparse-vs-dense gap on a checkpoint axis.
- **§4 is a paper.** It costs no compute and nobody else can write it.
