# Track C — literature scan for C10 (what turns the heads' operator repulsive)

**2026-12-10, at C10's opening** (before any C10 output; the design was frozen by the user, Blocked 230,
from ROADMAP §8 C10's text). Three standard web searches; nothing found tracks the sign of each head's
OV spectrum across training checkpoints of a language model. Earlier scans that bear on it: `lit-C9.md`
(E2's producer), `lit-C8s.md`.

| source | what it says | bearing on C10 |
|---|---|---|
| Geshkovski, Letrouit, Polyanskiy, Rigollet, 2305.05465 | in the particle picture the limiting clusters depend on V's spectrum; a negative eigenvalue repels along its direction; V = −Id collapses tokens to 0 | why the sign split of each head's OV is the object: the repo's E2 is its energy-weighted per-head form |
| Pham, Nguyen, 2512.03058 | conditions on the definiteness of V's symmetric part for tokens converging to 0 or diverging | theory only; uses definiteness, not the energy split |
| 2503.12734 (in-context linear regression, multi-head softmax attention) | positive and negative heads with opposite-sign OV patterns; the sign structure **forms early in training and then persists** | the only training-dynamics statement on OV sign found; a toy task; a lean for a single early date rather than a schedule-driven one |
| Copy suppression, 2310.04625; list-sorting transformers, 2501.18666 | suppression heads have negative-diagonal OV; in the toy they appear during training beside copying heads | a function for a repulsive head (anti-copying); not a per-step series |
| Elhage et al. 2021 (via the primer 2405.00208) | the count of positive real eigenvalues of the full OV circuit as a copying statistic | the token-space analogue of E2's sign; E2 is the residual-space core and energy-weighted |
| 2601.21942 (clustering in deep stochastic transformers) | random value matrices: a phase transition between clustering and noise-driven spreading | at init each head's E2 sits near 0.5 (random sign), the reference 0.5 in d |

**What it changes:** nothing in the frozen statistic. It names one prior lean (sign structure set early
and kept) that L3 would contradict if the date moves with the schedule. No paper found reads the turn's
depth across model sizes or seeds, so L1 and L2 are not anticipated by anything found.

## U3 (the turn's function), 2026-12-10, before its design freezes

Three standard web searches (OV patching across checkpoints and induction; flipping an OV eigenvalue's
sign and in-context learning; weight transplants between checkpoints). Listing level: abstracts and
search summaries, not full texts.

| source | what it says | bearing on U3 |
|---|---|---|
| ACL / EMNLP 2026 Findings (`aclanthology.org/2026.findings-emnlp.2052`), listing | heads selected at the final checkpoint have their mature parameters transplanted into an early checkpoint of Pythia 160M / 410M / 1B; this recovers 35–68 % of a forced-choice gain (name-suppression heads, not induction) | the nearest design: a whole-head transplant across time. U3's flip changes only the sign of each head's real spectrum, which a transplant cannot isolate (it moves norm and directions too; c10_u3 `sizes`: a whole-OV swap F → A0 is 1.5–1.7 ‖K‖) |
| Singh et al. 2404.07129 | clamping activations through training separates three subcircuits behind induction's phase change | causal reads during training; U3 edits a trained checkpoint, not training |
| 2601.21996 (mechanistic data attribution), listing | removing ≤ 10 % of high-influence samples hinders induction heads' emergence in Pythia | data, not weights; not U3's lever |
| 2503.12734 (again) | OV and KQ signs match within each head in a multi-head ICL toy | the only sign-structure statement; no intervention |
| 2410.17438, listing | an eigenvalue score flags negative-copying heads in an affine-recurrence toy | a diagnostic, no edit |

**What it changes:** nothing found flips the real part of a head's OV spectrum and reads copying or the
energy break; the arm is new as far as these searches go. The transplant paper is the alternative design
(swap whole heads across time), and U3's D1 lists it.

## U4 (a partial flip with a mirror and damage-matched controls), 2026-12-15, before its design freezes

Three standard web searches (partial ablation with loss-matched controls; OV eigenvalue sign and copying or
suppression; layer-wise weight edits with damage-matched controls). Snippets only; the full papers are unread.

| source | what it says | bearing on U4 |
|---|---|---|
| arXiv 2610.00373 (Huang, "When Do Attention-Head Ablations Support Causal Claims?"), abstract read 2026-12-16 | on GPT-2 small the **top-5 selected set** of heads exceeds 1,000 matched random-head and layer-matched control draws on held-out data (a set-level result, not each head; task specificity "not robust"); a **post-projection** "zero a head" is nearly uncorrelated with a corrected pre-projection ablation (r = 0.057) | U3's members' null was layer-matched; U4's matched controls are the further match it asks for. Its placement warning does not apply: U4 edits each head's own core V_h O_h before the heads are summed, i.e. pre-projection (corrected 2026-12-16 after CodeRabbit on #484: this row had said "five heads beat" and "zeroing a whole module") |
| ACL 2026 short paper (`aclanthology.org/2026.aacl-short.21`), listing | an edit is compared with control edits matched for validation-side damage, to test whether its benefit depends on the targeted concept | the design U4 needs: copying loss read against controls matched on v1 NLL (one damage measure, not all general damage), and, below the 0.005-nat floor, on edit size instead |
| Copy Suppression 2310.04625; antonym-heads write-up (LessWrong); 2410.17438 | positive real OV eigenvalues mark copying heads; negative ones suppression (L10H7) or semantic inversion | the turn U3 undid is the *negative* part. The mirror (the same heads' positive eigenvalues made negative) removes the part the copying literature names; comparing the two at matched damage asks which sign copying uses here |
| arXiv 2409.09951 (optimal ablation) | the baseline ablation chosen shapes effect sizes strongly | a reason to quote U4's effects against its own damage-matched controls only, never against zero-ablation numbers elsewhere |

**What it changes:** no paper found flips part of an OV spectrum by layer at matched damage; U4's arm stays new.
The damage-matched control has precedent (the ACL 2026 short paper), and the mirror has a prediction from the
copying literature: removing positive eigenvalues should cost copying more than removing negative ones.
