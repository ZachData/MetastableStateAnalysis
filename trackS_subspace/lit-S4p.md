<!-- trackS_subspace/lit-S4p.md -->
# Track S — scan before S4′'s design (2026-12-05)

For `trackS_subspace/design-S4p.md` (U0). It adds to `lit-S4.md` (2026-11-08), which still holds;
only what is new or re-checked is here. Web search (three queries, result summaries only) and
the Hugging Face API (model lists, one dataset's file size). Grades as `lit-S4.md`: **summary** =
a search result's summary, not checked line by line; **listing** = a title or snippet only;
**confirmed** = an API answer read here. No paper's primary text was read in this unit.

## 1. Inputs, re-checked (confirmed, HF API, 2026-12-05)

| item | finding | bears on |
|---|---|---|
| HAPAX's extra seeds | `KeremSahin2210` still lists 5 models (`vanilla_1b`, `hapax_1b`, `hapax_1b_thresh_0.3`, `vanilla_2.8b`, `hapax_2.8b`): the two extra 1B seeds are **not released** | S4 U1 Parked 2 stays carried; H gets no second seed |
| `timaeus` | no model created since 2026-11-01 | no new released toy; S4′ trains its arms |
| `timaeus/dsir-pile-10m` | one file, `train.jsonl`, **16.6 GB** (`x-linked-size` 16,638,425,730) | the trained arms' text; one 75,000-step run at 32 × 1024 reads 2.46 B tokens, so the text is read about once per run (U1 counts tokens in the toys' tokenizer before training) |
| `timaeus/L2` `training.yaml` | AdamW 1e-3, wd 0.05, β (0.9, 0.999), grad clip 1.0, constant, no warmup, batch 32, fp32 (no bf16 / fp16), seed 42, 75,000 steps | the recipe S4′'s known-answer run copies |

## 2. Papers (new to S4's scan)

| source | what it is | grade | bears on |
|---|---|---|---|
| Xu, 2606.02378, "When Do Attention Circuits Form?" (already in `p5_single_mstate_analysis/lit-5.md`, `p8_scale_ladder/lit-8.md`) | 3 1B-class models, 10 log-spaced checkpoints each: induction, previous-token and self milestones, and the sink ("BOS attractor"); on DCLM induction comes well before the sink; in Pythia-1b the three milestones co-emerge near 6 B tokens, attributed to checkpoint resolution; previous-token and self order differs by model | summary | S4′'s toys save every step early and a log grid later, so the order of previous-token, self and induction on a toy can be read at a resolution Pythia lacks; the sink check before B7's read (S4 design) stays |
| 2606.09607 (co-activation proposes, ablation disposes) | previous-token and self heads cross a selectivity threshold first, sink heads last; at Pythia-1b step 512 ablating the previous-token heads does not hurt prediction | listing | a head's pattern and its function date apart: S4′ names roles by pattern scores and reads no ablation, so "role" means pattern here |
| 2607.06621 ("Fingerprint, Not Blueprint": positional schemes set attention's spectral algebra) | Pythia-410m and 160m: previous-token behaviour jumps between 512 and 1000, induction just after | listing | the positional scheme shapes which offsets heads prefer; Shortformer's additive split (math check) is what lets a toy separate them |
| 2510.10089 (looped vs non-recursive attention, provable; SHIFT staged training) | looped and non-looped attention train differently; a staged schedule for looped models | listing | the tied arm may need its own schedule; S4′ keeps the untied recipe and records a failure to form induction as a reading (as S4's D3) |
| 2602.10097 (step-decomposed influence for looped models) | training-data attribution per recurrent step in weight-tied models | listing | beside; not used |
| Fedorov, Sander, Elie, Marion, Laurière, 2601.21942 (already in `p1_mstate_tracking/lit-1.md`) | attention-only, random values at init, diffusion scaling: one cluster below a threshold, antipodal pairs above | summary | a fresh-init toy's E₁ through depth has a known shape in that limit; S4 found layer 0 raises E₁ steeply at init on R2's config (`status-S.md` "S4 unit 2"), which the per-transition gate sets aside |
| Isobe, Inoue, Imaizumi, 2605.07772 (already in `FUTURE_IDEAS.md`, `MATH_TRAINING_SYMMETRY.md`) | noisy mean-field transformer, only a linear FFN trained: one gradient step can take tokens out of the clustered regime; clustering can persist through interior layers at the minimiser | summary | a per-transition reading on a deeper toy asks the layer-resolved version of this on a trained attention-only model; no FFN in S4′'s toys |

## 3. What the scan changes

- **Nothing released replaces training.** No new toy series, no HAPAX seeds. S4′ trains its arms
  on the L-series recipe, and the known-answer check is against R2 (the one healthy released toy).
- **The data is large enough to read about once.** 16.6 GB of text against 2.46 B tokens a run, so
  the trained arms do not repeat their data the way a 10M-token set would. Whether R3–R6's held-out
  loss rises because of the LR or something else is still not known (S4 U1 Parked 3).
- **Position and content split exactly on a Shortformer toy** (`tools/math_checks/s4p_shortformer_split.py`),
  and nowhere found in the literature is this used to type kept partners across depth. That is
  the toy-side test for B7′ (c′)'s open question.

**Not found:** any per-layer energy or monotonicity count on a toy across training (as in
`lit-S4.md`); any trained weight-tied attention-only LM on text with released checkpoints.
**Not read:** the primary text of any paper in §2.

## Parked (why / cost / which decision it could change)

1. 2606.02378's toy-resolution point (Pythia's milestones co-emerge only at its checkpoint
   resolution). S4′'s dense early grid can order previous-token, self and induction on a toy.
   Cost: one probe per checkpoint (already in U2's reading). It could change whether C2's
   "break, then induction" order is told on a toy. **Carried into U2's reading** as description.
