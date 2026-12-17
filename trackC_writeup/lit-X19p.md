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
