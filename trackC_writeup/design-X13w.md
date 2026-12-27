# X13 (g): what writes B_P's shared vector, and does the break need it (design, 2026-12-27, before any output)

The remainder of X13 (f) (`status-C.md` "C8′ (f) on one page, what fixes…"; the queue row: "what writes the shared
vector at B_P 264 and whether it is what makes that run transient"). The user's pick on 2026-12-27
(`docs/state_log.md` "Decided 2026-12-27 05:12"); frozen by Claude, delegated. Tier 1, description, no registry row.
CPU (the GPU holds X19d's run). **Budget:** 1 unit. **Exit:** the two tables, or a failed check.

*Naming note, 2026-12-27:* "X13 (g)" here is this unit (called X13w elsewhere, after this file). It is not C8′'s carried
candidate (g), "(iv)'s other arms" (ROADMAP §8), which has not run.

## The question

At 264, eight updates after B_P's fresh optimiser, the MLP input of blocks 3–5 is nearly one vector at every
position, grown before LayerNorm. (a) Which components wrote it? (b) Is it what the energy break at that state needs?

## Input

`pythia-70m` states of B_P at 256, 257, 258, 260, 264, 272, and of B_K and B_O at 264 and B_K at 272 (controls).
Held rows: C4's 64 rows of 2048 tokens. Prompts: the 7 of `trackA_force.a1a.V1`, on which B_P's window (264, 280] was
read (`design-C4pdf.md`, rule T).

## (a) Attribution (exact, no intervention)

The residual stream at block l's input is x_l = e + Σ_{j<l} (a_j + m_j): the embedding, the attention outputs and
the MLP outputs before it (parallel residual). With μ = the mean of x_l over all positions ≥ 1 of the held rows and
c_k = ⟨mean of component k, μ⟩ / ‖μ‖², the c_k sum to 1. **Read:** c_k for blocks 3, 4 and 5 at every state.
**Writers** (placed): the fewest components, taken in order of c_k at block 3 of B_P 264, whose shares reach 0.8.

## (b) Knock-out at source (B_P 264 and 272; B_K 264 and 272 as controls)

Every writer's output is replaced, at its source, by itself minus its mean over the sequence's positions ≥ 1 (position
0 untouched; later components then see the changed stream). Read, unablated and ablated:

| read | on |
|---|---|
| the transitions a majority (≥ 4 of 7) of prompts violate outside C4's end set {T1, T2}, at τ 9.61e-05, 1e-04, 3e-04 (rule T's per-state quantity, on the centred-energy record `e1c`) | the 7 prompts |
| mean next-token loss | held rows |
| the MLP input's variance across positions, blocks 3–5 | held rows |

**Label, per τ and state:** "**the break needs it**": B_P has such a transition, B_P ablated has none, and B_K ablated
has none; "**the break stays**": B_P ablated has every transition B_P has; "**partly**": otherwise. "**Uninterpretable**"
if B_K ablated gains a transition (centring alone makes breaks). Each writer knocked out alone is printed beside.

## Checks (each refuses)

- **Known answer:** unablated B_P and B_K `e1c` on the 7 prompts equals C4pdf's GPU records within 2e-3 relative.
- **Decomposition:** e + Σ (a_j + m_j) equals each block's MLP-LayerNorm input within 1e-4 relative.
- **Planted effect:** a constant vector of norm 100 added to block 1's attention output at positions ≥ 1, on B_K 264: the writers'
  rule names that component, and knocking it out returns every block 3–5 MLP input to the unplanted one within 1e-3
  relative.
- **Planted null:** the knock-out on an arm with no shared vector. **Planted null fails if** centring the writers'
  outputs on B_K changes which transitions are majority-violated, which would make the label about the centring.
  (This is the "uninterpretable" label; it is read per τ and state, not only once.)

No `tools.design_preflight` report: the label compares which transitions are violated on seven fixed prompts before
and after one deterministic edit; there is no sampled null or threshold to calibrate beyond the planted checks above.

## Amendment, 2026-12-27, after the knock-out cells at 264 were seen

B_P's window "(264, 280]" means the onset is 280; I read it as holding 264. C4pdf's stored records give the first
majority-violated transition outside {T1, T2} at **280** (τ 9.61e-05 and 1e-04) and **288** (3e-04), none at 264 or
272. So the frozen states carry no break and their labels can only be "no break to read". Seen before this
amendment: the first code's attribution table and its cells B_P 264 and 272 (no break either way, as the records
say). **Added:** the knock-out and attribution at B_P 280 and 288, B_K 280 and 288 as controls, under the same rule;
the writers stay the ones B_P 264's attribution names. Records of the first code are kept in `data/trackC/x13w_v1/`.

## Literature (2026-12-27; one search)

No study found that attributes an early unigram-stage shared vector to attention or MLP. Summaries only, not read:
the unigram stage as a phase of early training (2025.emnlp-main.1675, 2510.24963), bigram parameters concentrated in
the first MLP (2410.11451).

## Leans (before any output)

The writers are all MLPs of blocks 0–2 (0.5); one component alone holds ≥ 0.5 (0.4); at 264 the label is "the break
needs it" (0.3), "partly" (0.4).

## Not established by design

One run, one state pair. The knock-out acts on a forward pass at a saved state: it says whether the break at that
state needs the writers' shared output, not whether the shared vector drives the run's training dynamics.

Producer: `trackC_writeup/x13w.py` (records `data/trackC/x13w/`), tests `tests/test_x13w.py`.
