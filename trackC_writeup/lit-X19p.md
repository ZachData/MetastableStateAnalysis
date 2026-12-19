# X19′ literature scan (2026-12-17, before `design-X19p.md` froze)

Three web searches (standard mode) plus the two closest abstracts fetched. Marks: [A] abstract read (two), [S] search summary only; no full text read.
Queries: OV / value-output non-normality and transient growth; heads removing the residual stream's dominant
principal component; negative OV eigenvalues and suppression heads.

| source | what it does | bears on |
|---|---|---|
| Li, arXiv 2607.09279 [A] (Jul 2026), "Transient reserves, sink dampers, and the failure of eigenvalue reasoning in the attention propagator" | the **token-to-token attention matrix** is non-normal (the causal mask pins its Kreiss constant at √n); eigenvalues describe only the asymptote; on GPT-2, Pythia-410m, Llama-3-8B a routing minority (previous-token, induction) carries transient reserve, dated by checkpoint census to after circuit formation | X19a″'s premise (eigenvalues can mislead for a non-normal map), on a **different operator**: not the OV map. Nothing on W_O W_V's non-normality found |
| Do and Thai, arXiv 2610.23242 [A] (Oct 2026), "A mixture-gated theory of anisotropic representation dynamics" | splits attention's Jacobian into value transport and query/key gating; a spectral criterion for when a difference that contracts under fixed routing expands under full attention | X19b's sign (the write against the context's difference); models unnamed in the abstract, no checkpoints |
| McDougall et al., arXiv 2310.04625 [S] (copy suppression, GPT-2 L10H7) | negative heads mostly suppress copying; weights-based evidence for 77 % of the head's effect | the "negative OV eigenvalue = suppression" reading C10 inherits; one head, one trained model |
| arXiv 2410.17438 [S] (affine recurrence) | layer-2 heads with OV ≈ −I ("negative similarity heads") | a normal, projector-shaped repulsion: X19a's (1) found Pythia's is not that (ρ −0.30) |
| arXiv 2510.25013 [S] (Adhikari, minimal IOI circuits) | eigenvalue signs read per circuit: the ≈ −17.5 "suppression" is the second head's **QK** eigenvalue (§4.2.3); its **OV** has half its eigenvalues real positive and half complex with negative real part, read as copying plus "rotate with inversion", i.e. subtracting from the other name's logits (corrected 2026-12-17 after CodeRabbit on #486: the first row put the −17.5 on OV) | an OV spectrum with negative-real-part eigenvalues read functionally, as X19a″'s repulsive share is; no prior for a dominant negative OV eigenvalue |
| Primer, arXiv 2405.00208 [S] | "memory management" heads erasing earlier writes; anisotropy of the residual stream | H1′ (writing against the top PC) is close to "erasing the dominant direction"; no training-time test found |

**Not found:** a measurement of the OV map's departure from normality, or of its symmetric part's sign, over
training; a test of whether repulsive heads target the top principal direction beyond other data directions. So
X19a′ and X19a″ do not repeat a known result as far as these abstracts show. Ledger line: `docs/lit_ledger.md`.

## X19g″ addendum (2026-12-19, before `design-X19g2.md` froze)

Two web searches (standard mode: copy suppression / anti-induction in Pythia; anti-induction heads), and one paper's
HTML read through a fetch agent, which quoted the head labels and step numbers below verbatim on a second pass. Mark [H].

| source | what it does | bears on |
|---|---|---|
| Dahiya and Blondin, arXiv 2610.04119 [H] (Oct 2026, EMNLP Findings), "Copying Before Suppression: What Drives a Below-Chance Dip During Language Model Training?" | on IOI, Pythia 160M/410M/1B prefer the repeated name below chance at a floor ("step 2000 for the released 160M and 410M models", 1000 at 1B) while a frozen set of copying heads (17 of 384 at 410M, App. D.1) leads; recovery comes as a suppressing head engages: "L12H12 at 410M" (attention to S2 0.336, direct projection −2.105 at maturity; "at step 3000 they are 0.722 and −0.246"). No OV spectra | X19g″'s **positive control** (`L12H12`); the floor sits in the OV turn's window (1000–2000): a co-location worth one row (`EXTENDED_STATE.md` §6), not tested. Of the 7d members only `L11H14` is in their copying set |
| McDougall et al., arXiv 2310.04625 [S] (again) | its appendix links copy suppression to Olsson et al.'s anti-induction ("anti-copying prefix search") heads; L10H7 scores highest on both | X19g″'s rule orders "copy suppression" before "anti-induction" for this reason |

**Not found:** a training-time census of anti-induction or copy-suppression heads in Pythia-410m that names `L7H8`.
